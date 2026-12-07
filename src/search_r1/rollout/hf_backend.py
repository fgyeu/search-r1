"""HF dynamic active-set batched RolloutBackend with per-row BoolTensor stop & raw logits.

Critical RL & Eval correctness invariants enforced here:
  1. Never inherits Qwen2.5's default `top_k=20` / `repetition_penalty=1.05` from
     `generation_config.json`: explicitly sets `top_k=None, repetition_penalty=1.0`
     on BOTH greedy (true argmax) and sampling paths.
  2. VRAM safety invariant:
     - M1 evaluation passes `return_logprobs=False`, so `output_logits=False` (0 extra logit VRAM).
     - M2/M3 RL HF-fallback memo: keep `return_logprobs=False` during `generate()` as well!
       NEVER materialize full `[B, T, 151936]` logits inside `generate()` (~2-4 GB/turn).
       Instead, because HF rollout and PyTorch training share the identical engine/weights,
       compute `old_logprobs` via `torch.no_grad()` + Chunked Forward (`chunk_size=256`)
       immediately before the PPO epoch loop (`rollout_logprobs == old_logprobs`, TIS = 1.0).
     - `return_logprobs=True` is kept only for small-batch unit/diagnostic verification, where
       it uses raw unwarped `out.logits` (`log_softmax(raw_logits / eff_temp)`), never `out.scores`.
  3. StoppingCriteria returns a per-row `torch.BoolTensor` of shape `(batch_size,)` so
     finished rows freeze immediately, with an O(1) trigger-token prefilter skipping
     ~99% of per-step `tokenizer.decode` calls.
"""

from __future__ import annotations

from typing import Any, Sequence

from search_r1.rollout.base import TurnGeneration


def build_trigger_token_ids(tokenizer: Any, stop_strings: Sequence[str]) -> set[int] | None:
    """Precompute token IDs containing the final character of every stop string.

    Returns None if tokenizer has no `get_vocab` or stop strings are empty, in which
    case the stopping criteria falls back to decoding on every step.
    """
    if not stop_strings or not hasattr(tokenizer, "get_vocab"):
        return None
    end_chars = {s[-1] for s in stop_strings if s}
    if not end_chars:
        return None
    try:
        vocab = tokenizer.get_vocab()
    except Exception:
        return None

    triggers: set[int] = set()
    for _, tid in vocab.items():
        # Fast decode of single token; handles byte-level BPE such as `>` and `>\n`
        piece = tokenizer.decode([tid], skip_special_tokens=False)
        if any(ch in piece for ch in end_chars):
            triggers.add(int(tid))
    return triggers


class _BatchStopOnSubstrCriteria:
    """Per-row stopping criteria for HF `model.generate` returning `BoolTensor[batch_size]`.

    Monitors only newly generated tokens per row (`input_ids[:, prompt_padded_len:]`),
    records each row's exact first stop length, and signals HF `generate` per row.
    """

    def __init__(
        self,
        tokenizer: Any,
        prompt_padded_len: int,
        batch_size: int,
        stop_strings: Sequence[str],
        eos_token_ids: set[int],
        trigger_token_ids: set[int] | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.prompt_padded_len = prompt_padded_len
        self.stop_strings = [s for s in stop_strings if s]
        self.eos_token_ids = eos_token_ids
        self.trigger_token_ids = trigger_token_ids
        self.stopped: list[bool] = [False] * batch_size
        self.stop_lengths: list[int | None] = [None] * batch_size
        self.stop_reasons: list[str] = [""] * batch_size

    def step_check(self, input_ids: Any) -> list[bool]:
        """Update per-row stopped flags and return Python list[bool] of length batch_size."""
        cur_gen_len = int(input_ids.shape[1]) - self.prompt_padded_len
        if cur_gen_len <= 0:
            return list(self.stopped)

        for row_idx in range(len(self.stopped)):
            if self.stopped[row_idx]:
                continue
            last_tok = int(input_ids[row_idx, -1])
            if last_tok in self.eos_token_ids:
                self.stopped[row_idx] = True
                self.stop_lengths[row_idx] = cur_gen_len
                self.stop_reasons[row_idx] = "eos"
                continue

            if self.trigger_token_ids is not None and last_tok not in self.trigger_token_ids:
                continue

            start_col = max(self.prompt_padded_len, int(input_ids.shape[1]) - 24)
            window_ids = input_ids[row_idx, start_col:].tolist()
            tail_text = self.tokenizer.decode(window_ids, skip_special_tokens=False)
            for s in self.stop_strings:
                if s in tail_text:
                    self.stopped[row_idx] = True
                    self.stop_lengths[row_idx] = cur_gen_len
                    self.stop_reasons[row_idx] = f"stop:{s}"
                    break

        return list(self.stopped)


def compute_raw_token_logprobs(
    step_logits_seq: Sequence[Any],
    generated_token_ids: Any,
    temperature: float = 1.0,
) -> list[list[float]]:
    """Compute exact per-token logprobs from RAW unwarped model logits.

    Uses `log_softmax(raw_logits.float() / eff_temp, dim=-1)` so rollout logprobs
    match training forward-pass logprobs without `top_p` / `top_k` renormalization skew.
    """
    import torch.nn.functional as F

    eff_temp = float(temperature) if temperature > 0.0 else 1.0
    bsz = int(generated_token_ids.shape[0])
    per_row: list[list[float]] = [[] for _ in range(bsz)]
    for t, raw_logits in enumerate(step_logits_seq):
        scaled = raw_logits.float() / eff_temp
        log_probs = F.log_softmax(scaled, dim=-1)
        chosen = generated_token_ids[:, t].unsqueeze(-1)
        gathered = log_probs.gather(-1, chosen).squeeze(-1).tolist()
        for i in range(bsz):
            per_row[i].append(float(gathered[i]))
    return per_row


class HFRolloutBackend:
    """HuggingFace batched generator (true greedy for eval; raw-logit sampling for RL fallback)."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        max_batch_size: int = 16,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_batch_size = max(1, int(max_batch_size))
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self._trigger_cache: dict[tuple[str, ...], set[int] | None] = {}

    @property
    def device(self) -> Any:
        return next(self.model.parameters()).device

    def _get_triggers(self, stop_strings: Sequence[str]) -> set[int] | None:
        key = tuple(stop_strings)
        if key not in self._trigger_cache:
            self._trigger_cache[key] = build_trigger_token_ids(self.tokenizer, stop_strings)
        return self._trigger_cache[key]

    def _eos_id_set(self) -> set[int]:
        eos = getattr(self.tokenizer, "eos_token_id", None)
        if eos is None:
            return set()
        if isinstance(eos, (list, tuple, set)):
            return {int(x) for x in eos}
        return {int(eos)}

    def generate_turn(
        self,
        prompt_token_ids_batch: Sequence[Sequence[int]],
        *,
        max_new_tokens: int,
        stop_strings: Sequence[str],
        temperature: float = 0.0,
        top_p: float = 1.0,
        return_logprobs: bool = False,
    ) -> list[TurnGeneration]:
        if not prompt_token_ids_batch:
            return []

        all_outputs: list[TurnGeneration] = []
        for start in range(0, len(prompt_token_ids_batch), self.max_batch_size):
            chunk = prompt_token_ids_batch[start : start + self.max_batch_size]
            all_outputs.extend(
                self._generate_chunk(
                    chunk,
                    max_new_tokens=max_new_tokens,
                    stop_strings=stop_strings,
                    temperature=temperature,
                    top_p=top_p,
                    return_logprobs=return_logprobs,
                )
            )
        return all_outputs

    def _generate_chunk(
        self,
        chunk: Sequence[Sequence[int]],
        *,
        max_new_tokens: int,
        stop_strings: Sequence[str],
        temperature: float,
        top_p: float,
        return_logprobs: bool,
    ) -> list[TurnGeneration]:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        pad_id = int(self.tokenizer.pad_token_id)
        max_len = max(len(seq) for seq in chunk)
        bsz = len(chunk)

        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=self.device)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=self.device)
        for i, seq in enumerate(chunk):
            L = len(seq)
            input_ids[i, max_len - L :] = torch.tensor(seq, dtype=torch.long, device=self.device)
            attention_mask[i, max_len - L :] = 1

        inner_criteria = _BatchStopOnSubstrCriteria(
            tokenizer=self.tokenizer,
            prompt_padded_len=max_len,
            batch_size=bsz,
            stop_strings=stop_strings,
            eos_token_ids=self._eos_id_set(),
            trigger_token_ids=self._get_triggers(stop_strings),
        )

        class _PerRowCriteriaWrapper(StoppingCriteria):
            def __call__(self, cur_ids: torch.LongTensor, cur_scores: torch.FloatTensor, **kwargs: Any) -> torch.BoolTensor:
                done_flags = inner_criteria.step_check(cur_ids)
                return torch.tensor(done_flags, dtype=torch.bool, device=cur_ids.device)

        do_sample = temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": do_sample,
            "pad_token_id": pad_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
            # Explicitly neutralize Qwen2.5 generation_config defaults on BOTH branches!
            "top_k": None,
            "repetition_penalty": 1.0,
            "stopping_criteria": StoppingCriteriaList([_PerRowCriteriaWrapper()]),
            "return_dict_in_generate": True,
            "output_logits": bool(return_logprobs),
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)
        else:
            gen_kwargs["temperature"] = None
            gen_kwargs["top_p"] = None

        was_training = self.model.training
        self.model.eval()
        with torch.inference_mode():
            out = self.model.generate(**gen_kwargs)
        if was_training:
            self.model.train()

        seqs = out.sequences[:, max_len:]  # [B, gen_len]
        step_token_lps: list[list[float]] | None = None
        if return_logprobs and out.logits is not None:
            step_token_lps = compute_raw_token_logprobs(
                out.logits,
                seqs,
                temperature=(float(temperature) if do_sample else 1.0),
            )

        results: list[TurnGeneration] = []
        for i in range(bsz):
            row_ids = seqs[i].tolist()
            stop_len = inner_criteria.stop_lengths[i]
            if stop_len is not None:
                row_ids = row_ids[:stop_len]
                reason = inner_criteria.stop_reasons[i]
            else:
                reason = "length"

            row_lps = step_token_lps[i][: len(row_ids)] if step_token_lps is not None else None
            results.append(TurnGeneration(token_ids=row_ids, logprobs=row_lps, finish_reason=reason))

        return results
