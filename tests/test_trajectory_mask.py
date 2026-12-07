"""Unit tests for Token-ID TrajectoryBuilder, Qwen2.5 BPE boundary safety, and BatchSearchEnv."""

from __future__ import annotations

from typing import Sequence

from search_r1.env.search_env import BatchSearchEnv, SearchEnvConfig
from search_r1.env.trajectory import TrajectoryBuilder
from search_r1.retrieval.base import BaseRetriever, RetrievedDoc
from search_r1.rollout.base import TurnGeneration


class QwenLikeBPEMockTokenizer:
    """Mock tokenizer that mimics Qwen2.5's merged `>\n` BPE token and multi-char subwords.

    Crucially, encoding `"</search>\n"` produces `["</search", ">\n"]` (2 tokens),
    whereas encoding `"</search>"` followed by separately encoding `"\n<information>"`
    produces `["</search", ">"] + ["\n", "<information", ">"]` (5 tokens).
    This explicitly tests that TrajectoryBuilder NEVER re-tokenizes concatenated strings!
    """

    MERGED_TOKENS = [
        "</search",
        "<search",
        "</answer",
        "<answer",
        "</information",
        "<information",
        "</think",
        "<think",
        ">\n",
        "\n",
        ">",
    ]

    def __init__(self) -> None:
        self.eos_token_id = 0
        self._str_to_id: dict[str, int] = {"<|im_end|>": 0}
        self._id_to_str: dict[int, str] = {0: "<|im_end|>"}
        for tok in self.MERGED_TOKENS:
            self._intern(tok)

    def _intern(self, piece: str) -> int:
        if piece not in self._str_to_id:
            idx = len(self._str_to_id)
            self._str_to_id[piece] = idx
            self._id_to_str[idx] = piece
        return self._str_to_id[piece]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = None
            for tok in self.MERGED_TOKENS:
                if text.startswith(tok, i):
                    matched = tok
                    break
            if matched is not None:
                ids.append(self._intern(matched))
                i += len(matched)
            else:
                # Consume word or single char
                j = i + 1
                if text[i].isalnum():
                    while j < n and text[j].isalnum():
                        j += 1
                ids.append(self._intern(text[i:j]))
                i = j
        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        pieces: list[str] = []
        for tid in token_ids:
            if skip_special_tokens and tid == self.eos_token_id:
                continue
            pieces.append(self._id_to_str[tid])
        return "".join(pieces)


class FakeRetriever(BaseRetriever):
    def __init__(self) -> None:
        super().__init__(lru_cache_size=100)
        self.calls: list[list[str]] = []

    def _batch_search_uncached(self, queries: list[str], top_k: int) -> list[list[RetrievedDoc]]:
        self.calls.append(list(queries))
        out: list[list[RetrievedDoc]] = []
        for q in queries:
            ql = q.lower()
            if "inception" in ql:
                out.append(
                    [
                        RetrievedDoc(
                            doc_id=1,
                            title="Inception",
                            text="Inception is a 2010 film directed by Christopher Nolan. It stars Leonardo DiCaprio.",
                            score=10.0,
                        )
                    ]
                )
            elif "nolan" in ql:
                out.append(
                    [
                        RetrievedDoc(
                            doc_id=2,
                            title="Christopher Nolan",
                            text="Sir Christopher Edward Nolan is a British and American filmmaker.",
                            score=9.5,
                        )
                    ]
                )
            else:
                out.append(
                    [
                        RetrievedDoc(
                            doc_id=99,
                            title="Misc",
                            text="Unrelated Wikipedia paragraph.",
                            score=1.0,
                        )
                    ]
                )
        return out


class ScriptedBackend:
    """Deterministic backend returning scripted turns per active prompt."""

    def __init__(self, tokenizer: QwenLikeBPEMockTokenizer, scripts_by_key: dict[str, list[str]]) -> None:
        self.tok = tokenizer
        self.scripts_by_key = scripts_by_key
        self.cursors: dict[str, int] = {k: 0 for k in scripts_by_key}
        self.seen_batch_sizes: list[int] = []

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
        self.seen_batch_sizes.append(len(prompt_token_ids_batch))
        outs: list[TurnGeneration] = []
        for p_ids in prompt_token_ids_batch:
            text = self.tok.decode(p_ids)
            key = next(k for k in self.scripts_by_key if k in text)
            idx = self.cursors[key]
            self.cursors[key] += 1
            script_text = self.scripts_by_key[key][idx]
            gen_ids = self.tok.encode(script_text, add_special_tokens=False)[:max_new_tokens]
            lps = [-0.25 * (j + 1) for j in range(len(gen_ids))] if return_logprobs else None
            outs.append(TurnGeneration(token_ids=gen_ids, logprobs=lps, finish_reason="stop"))
        return outs


def test_qwen_merged_newline_bpe_boundary_and_physical_truncation() -> None:
    tok = QwenLikeBPEMockTokenizer()
    builder = TrajectoryBuilder(tok, max_search_calls=4, max_seq_len=512)
    prompt_ids = tok.encode("Question: Who directed Inception?\n")
    st = builder.init_trajectory(
        sample_id="q1",
        question="Who directed Inception?",
        ground_truth="Christopher Nolan",
        supporting_titles=["Inception"],
        prompt_token_ids=prompt_ids,
    )

    # Simulate model emitting `</search>\n` (merged `>\n` token) PLUS post-stop overshoot junk
    raw_turn = "<think>Check director.</think><search>Inception director</search>\n<information>HALLUCINATED"
    gen_ids = tok.encode(raw_turn)
    gen_lps = [-0.1 * (i + 1) for i in range(len(gen_ids))]
    rec = builder.append_model_turn(st, gen_ids, gen_lps)

    assert rec.action_type == "search"
    assert rec.search_query == "Inception director"
    assert st.searches_used == 1
    assert st.last_turn_ended_with_newline is True
    # Overshoot `<information>HALLUCINATED` must be physically sliced off
    assert "HALLUCINATED" not in tok.decode(st.token_ids)
    # Search span mask must cover `<search>Inception director</search>\n` and NOT `<think>`
    search_tokens = [tid for tid, m in zip(st.token_ids, st.search_span_mask) if m == 1]
    search_decoded = tok.decode(search_tokens)
    assert search_decoded.startswith("<search>")
    assert "</search>" in search_decoded
    assert "<think>" not in search_decoded

    # Append observation: must NOT re-tokenize previous turn and must set loss_mask=0
    pre_obs_ids = list(st.token_ids)
    n_obs = builder.append_observation(
        st,
        "<information>\n[Doc 1] Title: Inception\nDirected by Christopher Nolan.\n</information>",
        retrieved_titles=["Inception"],
    )
    assert n_obs > 0
    assert st.token_ids[: len(pre_obs_ids)] == pre_obs_ids
    assert all(m == 0 for m in st.loss_mask[len(pre_obs_ids) :])
    assert all(m == 0 for m in st.search_span_mask[len(pre_obs_ids) :])
    # No double newline after merged `>\n`
    assert ">\n\n<information>" not in tok.decode(st.token_ids)

    # Turn 2: answer without trailing newline
    ans_ids = tok.encode("<think>Got it.</think><answer>Christopher Nolan</answer> extra junk")
    ans_lps = [-0.2] * len(ans_ids)
    rec2 = builder.append_model_turn(st, ans_ids, ans_lps)
    assert rec2.action_type == "answer"
    assert st.done is True
    assert st.format_valid is True
    assert st.final_answer == "Christopher Nolan"
    assert "extra junk" not in tok.decode(st.token_ids)
    st.assert_aligned()


def test_no_trailing_newline_bpe_boundary_never_merges_across_mask() -> None:
    tok = QwenLikeBPEMockTokenizer()
    builder = TrajectoryBuilder(tok, max_search_calls=4, max_seq_len=512)
    st = builder.init_trajectory(
        sample_id="q2",
        question="Test",
        ground_truth="X",
        supporting_titles=[],
        prompt_token_ids=tok.encode("Q: Test\n"),
    )

    # Model stops cleanly at `>` WITHOUT `\n`
    gen_ids = tok.encode("<think>Search.</think><search>foo</search>")
    assert tok.decode([gen_ids[-1]]) == ">"
    rec = builder.append_model_turn(st, gen_ids)
    assert rec.action_type == "search"
    assert st.last_turn_ended_with_newline is False
    split_pos = len(st.token_ids)

    builder.append_observation(st, "<information>\n[Doc 1] Title: Foo\nBar.\n</information>")
    # Token-ID concatenation keeps `>` (loss_mask=1) and `\n` (loss_mask=0) strictly separate,
    # whereas string re-tokenization would have merged `>\n` into one token and shifted masks!
    assert tok.decode([st.token_ids[split_pos - 1]]) == ">"
    assert st.loss_mask[split_pos - 1] == 1
    assert tok.decode([st.token_ids[split_pos]]) == "\n"
    assert st.loss_mask[split_pos] == 0

    full_decoded = tok.decode(st.token_ids)
    retokenized = tok.encode(full_decoded)
    assert len(retokenized) < len(st.token_ids), "Mock tokenizer must merge `>`+`\\n` on re-tokenize"
    st.assert_aligned()


def test_hallucinated_information_terminates_and_penalizes() -> None:
    tok = QwenLikeBPEMockTokenizer()
    builder = TrajectoryBuilder(tok, max_search_calls=4, max_seq_len=512)
    st = builder.init_trajectory(
        sample_id="q_hal",
        question="Test",
        ground_truth="X",
        supporting_titles=[],
        prompt_token_ids=tok.encode("Q: Test\n"),
    )

    gen_ids = tok.encode("<think>Fake it.</think><information>Fake doc</information><answer>X</answer>")
    rec = builder.append_model_turn(st, gen_ids)
    assert rec.action_type == "hallucinated_info"
    assert st.hallucinated_info is True
    assert st.format_valid is False
    assert st.done is True
    assert st.final_answer is None
    # Hallucinated `<information>` tokens keep loss_mask=1 so RL penalizes them
    assert sum(st.loss_mask) > 0
    assert "<answer>" not in tok.decode(st.token_ids)
    st.assert_aligned()


def test_budget_and_max_seq_len_enforcement() -> None:
    tok = QwenLikeBPEMockTokenizer()
    builder = TrajectoryBuilder(tok, max_search_calls=1, max_seq_len=40)
    st = builder.init_trajectory(
        sample_id="q_lim",
        question="Test",
        ground_truth="X",
        supporting_titles=[],
        prompt_token_ids=tok.encode("Q: Test\n"),
    )
    rec1 = builder.append_model_turn(st, tok.encode("<search>a</search>"))
    assert rec1.action_type == "search"
    builder.append_observation(st, "<information>\nDoc\n</information>")
    # 2nd search exceeds max_search_calls=1
    rec2 = builder.append_model_turn(st, tok.encode("<search>b</search>"))
    assert rec2.action_type == "budget_exceeded"
    assert st.done is True
    assert st.format_valid is False
    assert st.finish_reason == "max_search_calls_exceeded"
    st.assert_aligned()

    # Test strict max_seq_len cap on oversized prompt
    st_prompt_cap = builder.init_trajectory(
        sample_id="q_prompt_cap",
        question="LongPrompt",
        ground_truth="Y",
        supporting_titles=[],
        prompt_token_ids=tok.encode("Q: " + "word " * 25),
    )
    assert len(st_prompt_cap.token_ids) == 40
    assert st_prompt_cap.done is True
    assert st_prompt_cap.finish_reason == "max_seq_len"
    st_prompt_cap.assert_aligned()

    # Test strict max_seq_len cap during model generation
    st2 = builder.init_trajectory(
        sample_id="q_seq",
        question="LongGen",
        ground_truth="Y",
        supporting_titles=[],
        prompt_token_ids=tok.encode("Q: short\n"),
    )
    assert st2.done is False
    builder.append_model_turn(st2, tok.encode("<think>" + "tok " * 50 + "</think><answer>Y</answer>"))
    assert len(st2.token_ids) <= 40
    assert st2.done is True
    assert st2.finish_reason == "max_seq_len"
    st2.assert_aligned()


def test_batch_search_env_active_shrinking_and_dup_detection() -> None:
    tok = QwenLikeBPEMockTokenizer()
    retriever = FakeRetriever()
    env = BatchSearchEnv(
        retriever=retriever,
        tokenizer=tok,
        config=SearchEnvConfig(top_k=1, max_doc_words=50, max_search_calls=4, max_seq_len=1024),
    )

    items = [
        {"id": "s0", "question": "DirectQA: capital of France?", "answer": "Paris", "supporting_titles": []},
        {"id": "s1", "question": "DupQA: director of Inception?", "answer": "Christopher Nolan", "supporting_titles": ["Inception"]},
        {"id": "s2", "question": "TwoHopQA: nationality of Inception director?", "answer": "British and American", "supporting_titles": ["Inception", "Christopher Nolan"]},
    ]
    backend = ScriptedBackend(
        tok,
        {
            "DirectQA": ["<think>Easy.</think><answer>Paris</answer>"],
            "DupQA": [
                "<think>Search Inception.</think><search>Inception film director</search>",
                "<think>Search again.</think><search>Inception film director</search>",
                "<think>Answer now.</think><answer>Christopher Nolan</answer>",
            ],
            "TwoHopQA": [
                "<think>Hop 1.</think><search>Inception director</search>\n",
                "<think>Hop 2.</think><search>Christopher Nolan nationality</search>\n",
                "<think>Combine.</think><answer>British and American</answer>",
            ],
        },
    )

    states = env.run_batch(items, backend, temperature=0.0, return_logprobs=True)
    # Active batch shrinks from 3 -> 2 -> 2 (s0 finished on Turn 1 and never re-entered!)
    assert backend.seen_batch_sizes == [3, 2, 2]
    assert [s.final_answer for s in states] == ["Paris", "Christopher Nolan", "British and American"]
    assert [s.searches_used for s in states] == [0, 2, 2]
    assert all(s.format_valid for s in states)

    # s1's 2nd search should be flagged as duplicate query and get notice in observation
    assert states[1].turns[1].is_duplicate_query is True
    assert "duplicates Turn 1" in tok.decode(states[1].token_ids)

    # Every search turn aligns with retriever call count & search_span_mask
    for s in states:
        s.assert_aligned()
        search_turns = [t for t in s.turns if t.action_type == "search"]
        assert len(search_turns) == s.searches_used
        if s.searches_used > 0:
            assert sum(s.search_span_mask) > 0
        else:
            assert sum(s.search_span_mask) == 0


def test_nested_search_tag_think_valid_and_per_row_stopping_criteria() -> None:
    import numpy as np

    from search_r1.rollout.hf_backend import _BatchStopOnSubstrCriteria, build_trigger_token_ids

    tok = QwenLikeBPEMockTokenizer()
    # Add get_vocab compatibility for trigger prefilter test
    tok.get_vocab = lambda: dict(tok._str_to_id)  # type: ignore[attr-defined]

    # 1. Nested `<search>` tag must be rejected, and think_valid tracked cleanly
    builder = TrajectoryBuilder(tok, max_search_calls=4, max_seq_len=512)
    st = builder.init_trajectory(
        sample_id="nested",
        question="Q",
        ground_truth="A",
        supporting_titles=[],
        prompt_token_ids=tok.encode("Q\n"),
    )
    rec = builder.append_model_turn(st, tok.encode("<search>a<search>b</search>"))
    assert rec.action_type == "truncated_no_tag"
    assert rec.think_valid is False
    assert st.finish_reason == "malformed_search_tag"
    assert st.format_valid is False

    # 2. Per-row stopping criteria with fast trigger prefilter
    stop_strings = ["</search>", "</answer>", "<information>"]
    triggers = build_trigger_token_ids(tok, stop_strings)
    assert triggers is not None
    assert tok._str_to_id[">"] in triggers
    assert tok._str_to_id[">\n"] in triggers

    criteria = _BatchStopOnSubstrCriteria(
        tokenizer=tok,
        prompt_padded_len=2,
        batch_size=2,
        stop_strings=stop_strings,
        eos_token_ids={0},
        trigger_token_ids=triggers,
    )

    p = tok.encode("Q:")[:2]
    row0_full = p + tok.encode("<search>x</search>")
    row1_full = p + tok.encode("<think>ok</think><answer>y</answer>")
    max_t = max(len(row0_full), len(row1_full))

    for step_end in range(3, max_t + 1):
        r0 = row0_full[:step_end] if step_end <= len(row0_full) else row0_full + [0] * (step_end - len(row0_full))
        r1 = row1_full[:step_end] if step_end <= len(row1_full) else row1_full + [0] * (step_end - len(row1_full))
        arr = np.asarray([r0, r1], dtype=np.int64)
        flags = criteria.step_check(arr)
        if step_end == len(row0_full):
            assert flags == [True, False]

    assert criteria.stopped == [True, True]
    assert criteria.stop_lengths[0] == len(row0_full) - 2
    assert criteria.stop_lengths[1] == len(row1_full) - 2
    assert criteria.stop_reasons[0] == "stop:</search>"
    assert criteria.stop_reasons[1] == "stop:</answer>"

