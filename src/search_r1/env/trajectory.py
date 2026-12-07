"""Zero-drift Token-ID incremental trajectory builder shared across SFT, RL, and Eval.

Never concatenates strings and re-tokenizes the full conversation. Every model turn
is physically truncated at `</search>` or `</answer>` (or immediately upon hallucinated
`<information>`) in token space, preserving exact BPE boundaries (including Qwen2.5's
merged `>\n` token) and guaranteeing exact alignment across:
  - `token_ids`
  - `loss_mask` (0 for prompt & `<information>`, 1 for model-generated turns)
  - `turn_ids` (-1 for prompt/observation, 0..T-1 for model turns)
  - `search_span_mask` (1 precisely on `<search>...</search>` tokens, 0 elsewhere)
  - `rollout_logprobs` (0.0 for masked tokens, exact rollout logprob for generated tokens)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

from search_r1.metrics import normalize_title


class TokenizerLike(Protocol):
    """Minimal tokenizer protocol satisfied by HF AutoTokenizer and test mocks."""

    eos_token_id: int | None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str: ...


@dataclass
class TurnRecord:
    """Metadata for a single completed model turn."""

    turn_idx: int
    action_type: str  # "search" | "answer" | "hallucinated_info" | "truncated_no_tag" | "budget_exceeded"
    text: str
    token_start: int
    token_end: int
    think_valid: bool = True
    search_query: str | None = None
    is_duplicate_query: bool = False
    retrieved_titles: list[str] = field(default_factory=list)
    new_doc_count: int = 0


@dataclass
class TrajectoryState:
    """Mutable per-sample token-ID trajectory state."""

    sample_id: str
    question: str
    ground_truth: str
    supporting_titles: list[str]
    prompt_len: int
    max_search_calls: int
    max_seq_len: int

    token_ids: list[int] = field(default_factory=list)
    loss_mask: list[int] = field(default_factory=list)
    turn_ids: list[int] = field(default_factory=list)
    search_span_mask: list[int] = field(default_factory=list)
    rollout_logprobs: list[float] = field(default_factory=list)

    obs_spans: list[tuple[int, int]] = field(default_factory=list)
    turns: list[TurnRecord] = field(default_factory=list)
    search_queries: list[str] = field(default_factory=list)
    seen_titles: set[str] = field(default_factory=set)
    all_retrieved_titles: list[str] = field(default_factory=list)

    searches_used: int = 0
    done: bool = False
    finish_reason: str = ""
    format_valid: bool = True
    hallucinated_info: bool = False
    final_answer: str | None = None
    last_turn_ended_with_newline: bool = False

    def assert_aligned(self) -> None:
        """Verify strict token-level invariants across all parallel arrays."""
        n = len(self.token_ids)
        assert len(self.loss_mask) == n, f"loss_mask len {len(self.loss_mask)} != {n}"
        assert len(self.turn_ids) == n, f"turn_ids len {len(self.turn_ids)} != {n}"
        assert len(self.search_span_mask) == n, f"search_span_mask len {len(self.search_span_mask)} != {n}"
        assert len(self.rollout_logprobs) == n, f"rollout_logprobs len {len(self.rollout_logprobs)} != {n}"
        assert all(m == 0 for m in self.loss_mask[: self.prompt_len]), "Prompt tokens must have loss_mask=0"
        for s, e in self.obs_spans:
            assert all(m == 0 for m in self.loss_mask[s:e]), f"Observation span [{s}:{e}] must have loss_mask=0"
            assert all(t == -1 for t in self.turn_ids[s:e]), f"Observation span [{s}:{e}] must have turn_ids=-1"
        for idx in range(n):
            if self.loss_mask[idx] == 0:
                assert self.search_span_mask[idx] == 0, f"Masked token at {idx} cannot have search_span_mask=1"

    def to_record_dict(self, tokenizer: TokenizerLike | None = None) -> dict[str, Any]:
        """Serialize trajectory (including full token/mask stats & readable completion) for logging."""
        completion_ids = self.token_ids[self.prompt_len :]
        completion_text = (
            tokenizer.decode(completion_ids, skip_special_tokens=False)
            if tokenizer is not None
            else ""
        )
        return {
            "id": self.sample_id,
            "question": self.question,
            "ground_truth": self.ground_truth,
            "supporting_titles": self.supporting_titles,
            "final_answer": self.final_answer,
            "searches_used": self.searches_used,
            "search_queries": self.search_queries,
            "all_retrieved_titles": self.all_retrieved_titles,
            "done": self.done,
            "finish_reason": self.finish_reason,
            "format_valid": self.format_valid,
            "hallucinated_info": self.hallucinated_info,
            "prompt_len": self.prompt_len,
            "total_tokens": len(self.token_ids),
            "trainable_tokens": sum(self.loss_mask),
            "search_span_tokens": sum(self.search_span_mask),
            "completion_text": completion_text,
            "turns": [
                {
                    "turn_idx": t.turn_idx,
                    "action_type": t.action_type,
                    "think_valid": t.think_valid,
                    "search_query": t.search_query,
                    "is_duplicate_query": t.is_duplicate_query,
                    "retrieved_titles": t.retrieved_titles,
                    "new_doc_count": t.new_doc_count,
                    "token_span": [t.token_start, t.token_end],
                }
                for t in self.turns
            ],
        }


def _find_token_end_for_char_pos(
    tokenizer: TokenizerLike,
    token_ids: Sequence[int],
    char_end: int,
    required_substr: str | None = None,
) -> int:
    """Return smallest `k` (1..len) where `decode(token_ids[:k])` covers `char_end`.

    Handles BPE merges such as Qwen2.5's `>\n` cleanly without ever splitting or
    re-tokenizing tokens.
    """
    n = len(token_ids)
    if n == 0 or char_end <= 0:
        return 0

    lo, hi = 1, n
    ans = n
    while lo <= hi:
        mid = (lo + hi) // 2
        dec = tokenizer.decode(token_ids[:mid], skip_special_tokens=False)
        ok = len(dec) >= char_end and (required_substr is None or required_substr in dec)
        if ok:
            ans = mid
            hi = mid - 1
        else:
            lo = mid + 1
    return ans


def _find_token_start_for_char_pos(
    tokenizer: TokenizerLike,
    token_ids: Sequence[int],
    char_start: int,
) -> int:
    """Return smallest token index `i` (0..len-1) whose decoded span reaches past `char_start`."""
    n = len(token_ids)
    if n == 0 or char_start <= 0:
        return 0

    lo, hi = 0, n - 1
    ans = n - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        dec = tokenizer.decode(token_ids[: mid + 1], skip_special_tokens=False)
        if len(dec) > char_start:
            ans = mid
            hi = mid - 1
        else:
            lo = mid + 1
    return ans


class TrajectoryBuilder:
    """Stateless helper managing token-ID incremental updates on `TrajectoryState`."""

    SEARCH_OPEN = "<search>"
    SEARCH_CLOSE = "</search>"
    ANSWER_OPEN = "<answer>"
    ANSWER_CLOSE = "</answer>"
    INFO_OPEN = "<information>"

    def __init__(
        self,
        tokenizer: TokenizerLike,
        *,
        max_search_calls: int = 4,
        max_seq_len: int = 3584,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_search_calls = max_search_calls
        self.max_seq_len = max_seq_len

    def init_trajectory(
        self,
        *,
        sample_id: str,
        question: str,
        ground_truth: str,
        supporting_titles: Sequence[str],
        prompt_token_ids: Sequence[int],
    ) -> TrajectoryState:
        """Create a fresh TrajectoryState initialized with prompt token IDs (`loss_mask=0`)."""
        p_ids = list(prompt_token_ids)
        if len(p_ids) > self.max_seq_len:
            p_ids = p_ids[: self.max_seq_len]
        p_len = len(p_ids)
        state = TrajectoryState(
            sample_id=sample_id,
            question=question,
            ground_truth=ground_truth,
            supporting_titles=list(supporting_titles),
            prompt_len=p_len,
            max_search_calls=self.max_search_calls,
            max_seq_len=self.max_seq_len,
            token_ids=p_ids,
            loss_mask=[0] * p_len,
            turn_ids=[-1] * p_len,
            search_span_mask=[0] * p_len,
            rollout_logprobs=[0.0] * p_len,
            done=(p_len >= self.max_seq_len),
            finish_reason=("max_seq_len" if p_len >= self.max_seq_len else ""),
            format_valid=(p_len < self.max_seq_len),
        )
        state.assert_aligned()
        return state

    def append_model_turn(
        self,
        state: TrajectoryState,
        gen_token_ids: Sequence[int],
        gen_logprobs: Sequence[float] | None = None,
    ) -> TurnRecord:
        """Physically truncate a model generation turn in token space and append with `loss_mask=1`.

        Returns the resulting `TurnRecord`. If `action_type == "search"`, the caller
        should run retrieval and pass results to `append_observation(...)`.
        """
        if state.done:
            raise RuntimeError(f"Cannot append model turn to finished trajectory {state.sample_id}")

        raw_ids = list(gen_token_ids)
        raw_lps = list(gen_logprobs) if gen_logprobs is not None else [0.0] * len(raw_ids)
        if len(raw_lps) != len(raw_ids):
            raise ValueError(
                f"gen_logprobs length ({len(raw_lps)}) != gen_token_ids length ({len(raw_ids)})"
            )

        # Trim trailing tokens strictly after first EOS if present
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if eos_id is not None and eos_id in raw_ids:
            eos_pos = raw_ids.index(eos_id)
            raw_ids = raw_ids[: eos_pos + 1]
            raw_lps = raw_lps[: eos_pos + 1]

        # Enforce remaining sequence budget BEFORE parsing
        remaining_budget = state.max_seq_len - len(state.token_ids)
        hit_seq_limit = False
        if len(raw_ids) > remaining_budget:
            raw_ids = raw_ids[: max(0, remaining_budget)]
            raw_lps = raw_lps[: max(0, remaining_budget)]
            hit_seq_limit = True

        full_text = self.tokenizer.decode(raw_ids, skip_special_tokens=False)

        # Locate earliest control event in decoded turn text
        info_pos = full_text.find(self.INFO_OPEN)
        search_close_pos = full_text.find(self.SEARCH_CLOSE)
        answer_close_pos = full_text.find(self.ANSWER_CLOSE)

        candidates: list[tuple[int, str]] = []
        if info_pos != -1:
            candidates.append((info_pos, "info"))
        if search_close_pos != -1:
            candidates.append((search_close_pos, "search"))
        if answer_close_pos != -1:
            candidates.append((answer_close_pos, "answer"))
        candidates.sort(key=lambda x: x[0])

        turn_idx = len(state.turns)
        tok_start = len(state.token_ids)
        search_span_local: tuple[int, int] | None = None
        action_type = "truncated_no_tag"
        search_query: str | None = None

        if candidates:
            event_pos, event_kind = candidates[0]
            if event_kind == "info":
                # Keep generated tokens up through hallucinated `<information>` with loss_mask=1
                # so RL directly penalizes hallucinating observations, and terminate immediately.
                char_end = event_pos + len(self.INFO_OPEN)
                cut_k = _find_token_end_for_char_pos(
                    self.tokenizer, raw_ids, char_end, required_substr=self.INFO_OPEN
                )
                kept_ids = raw_ids[:cut_k]
                kept_lps = raw_lps[:cut_k]
                kept_text = self.tokenizer.decode(kept_ids, skip_special_tokens=False)
                action_type = "hallucinated_info"
                state.hallucinated_info = True
                state.format_valid = False
                state.done = True
                state.finish_reason = "hallucinated_info"

            elif event_kind == "search":
                char_end = event_pos + len(self.SEARCH_CLOSE)
                cut_k = _find_token_end_for_char_pos(
                    self.tokenizer, raw_ids, char_end, required_substr=self.SEARCH_CLOSE
                )
                kept_ids = raw_ids[:cut_k]
                kept_lps = raw_lps[:cut_k]
                kept_text = self.tokenizer.decode(kept_ids, skip_special_tokens=False)
                open_pos = kept_text.rfind(self.SEARCH_OPEN, 0, event_pos)

                if open_pos == -1 or kept_text.count(self.SEARCH_OPEN) != 1:
                    # Malformed stray or nested `<search>` tag
                    action_type = "truncated_no_tag"
                    state.format_valid = False
                    state.done = True
                    state.finish_reason = "malformed_search_tag"
                elif state.searches_used >= state.max_search_calls:
                    # Model tried to search after exhausting budget (0 remaining)
                    action_type = "budget_exceeded"
                    state.format_valid = False
                    state.done = True
                    state.finish_reason = "max_search_calls_exceeded"
                else:
                    query = kept_text[open_pos + len(self.SEARCH_OPEN) : event_pos].strip()
                    s_start = _find_token_start_for_char_pos(self.tokenizer, kept_ids, open_pos)
                    search_span_local = (s_start, len(kept_ids))
                    if not query:
                        action_type = "truncated_no_tag"
                        state.format_valid = False
                        state.done = True
                        state.finish_reason = "empty_search_query"
                    else:
                        action_type = "search"
                        search_query = query
                        state.searches_used += 1
                        state.search_queries.append(query)

            else:  # event_kind == "answer"
                char_end = event_pos + len(self.ANSWER_CLOSE)
                cut_k = _find_token_end_for_char_pos(
                    self.tokenizer, raw_ids, char_end, required_substr=self.ANSWER_CLOSE
                )
                kept_ids = raw_ids[:cut_k]
                kept_lps = raw_lps[:cut_k]
                kept_text = self.tokenizer.decode(kept_ids, skip_special_tokens=False)
                open_pos = kept_text.rfind(self.ANSWER_OPEN, 0, event_pos)
                if open_pos == -1:
                    action_type = "truncated_no_tag"
                    state.format_valid = False
                    state.done = True
                    state.finish_reason = "malformed_answer_tag"
                else:
                    ans = kept_text[open_pos + len(self.ANSWER_OPEN) : event_pos].strip()
                    action_type = "answer"
                    state.final_answer = ans
                    state.format_valid = bool(ans)
                    state.done = True
                    state.finish_reason = "answer" if ans else "empty_answer"
        else:
            kept_ids = raw_ids
            kept_lps = raw_lps
            kept_text = full_text
            action_type = "truncated_no_tag"
            state.format_valid = False
            state.done = True
            state.finish_reason = "max_seq_len" if hit_seq_limit else "no_stop_tag"

        # Append exact kept tokens with loss_mask=1
        n_kept = len(kept_ids)
        state.token_ids.extend(kept_ids)
        state.loss_mask.extend([1] * n_kept)
        state.turn_ids.extend([turn_idx] * n_kept)
        local_search_mask = [0] * n_kept
        if search_span_local is not None:
            s0, s1 = search_span_local
            for idx in range(max(0, s0), min(n_kept, s1)):
                local_search_mask[idx] = 1
        state.search_span_mask.extend(local_search_mask)
        state.rollout_logprobs.extend(kept_lps)
        state.last_turn_ended_with_newline = kept_text.endswith("\n")

        if len(state.token_ids) >= state.max_seq_len and not state.done:
            state.done = True
            state.format_valid = False
            state.finish_reason = "max_seq_len"

        # Check balanced `<think>...</think>` prefix on this turn (diagnostic + M2 RL reward)
        t_open = kept_text.find("<think>")
        t_close = kept_text.find("</think>")
        think_valid = (
            t_open != -1
            and t_close > t_open
            and kept_text.count("<think>") == 1
            and kept_text.count("</think>") == 1
        )

        rec = TurnRecord(
            turn_idx=turn_idx,
            action_type=action_type,
            text=kept_text,
            token_start=tok_start,
            token_end=len(state.token_ids),
            think_valid=think_valid,
            search_query=search_query,
        )
        state.turns.append(rec)
        state.assert_aligned()
        return rec

    def append_observation(
        self,
        state: TrajectoryState,
        observation_block: str,
        *,
        retrieved_titles: Sequence[str] = (),
        is_duplicate_query: bool = False,
    ) -> int:
        """Encode `<information>...</information>` strictly in token space with `loss_mask=0`.

        Respects whether the preceding model turn's last token already included `\n`
        (e.g. Qwen2.5 merged `>\n` token) to keep formatting clean without re-tokenizing.
        Returns number of observation tokens appended.
        """
        if state.done:
            return 0

        prefix = "" if state.last_turn_ended_with_newline else "\n"
        obs_str = f"{prefix}{observation_block.strip()}\n"
        obs_ids = self.tokenizer.encode(obs_str, add_special_tokens=False)

        remaining_budget = state.max_seq_len - len(state.token_ids)
        if remaining_budget <= 0:
            state.done = True
            state.format_valid = False
            state.finish_reason = "max_seq_len"
            return 0

        truncated = False
        if len(obs_ids) > remaining_budget:
            obs_ids = obs_ids[:remaining_budget]
            truncated = True

        obs_start = len(state.token_ids)
        n_obs = len(obs_ids)
        state.token_ids.extend(obs_ids)
        state.loss_mask.extend([0] * n_obs)
        state.turn_ids.extend([-1] * n_obs)
        state.search_span_mask.extend([0] * n_obs)
        state.rollout_logprobs.extend([0.0] * n_obs)
        state.obs_spans.append((obs_start, len(state.token_ids)))

        # Track newly seen titles for evidence recall & M2 credit assignment
        new_count = 0
        for title in retrieved_titles:
            nt = normalize_title(title)
            if nt:
                state.all_retrieved_titles.append(title)
                if nt not in state.seen_titles:
                    state.seen_titles.add(nt)
                    new_count += 1

        if state.turns:
            state.turns[-1].retrieved_titles = list(retrieved_titles)
            state.turns[-1].is_duplicate_query = is_duplicate_query
            state.turns[-1].new_doc_count = new_count

        if truncated or len(state.token_ids) >= state.max_seq_len:
            state.done = True
            state.format_valid = False
            state.finish_reason = "max_seq_len"

        state.assert_aligned()
        return n_obs
