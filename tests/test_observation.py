"""Unit tests for sentence-aligned observation truncation, status lines, and duplicate queries."""

from __future__ import annotations

from search_r1.env.observation import (
    find_duplicate_query_turn,
    format_observation_block,
    query_jaccard,
    split_sentences,
    truncate_to_complete_sentences,
)
from search_r1.retrieval.base import RetrievedDoc


def test_split_sentences_preserves_abbreviations_and_initials() -> None:
    text = (
        "Dr. J. K. Rowling is a British author from the U.K. who wrote Harry Potter. "
        "It was published by Bloomsbury Inc. in 1997. The series sold millions."
    )
    sents = split_sentences(text)
    assert len(sents) == 3
    assert sents[0].startswith("Dr. J. K. Rowling")
    assert "U.K." in sents[0]
    assert "Bloomsbury Inc. in 1997." in sents[1]


def test_truncate_to_complete_sentences_never_chops_mid_sentence() -> None:
    text = (
        "Christopher Nolan was born on 30 July 1970 in Westminster, London. "
        "He directed Inception in 2010 and Interstellar in 2014. "
        "In 2023 he directed Oppenheimer which won Best Picture at the Academy Awards."
    )
    # Budget of 24 words fits sentences 1 + 2 (22 words), drops sentence 3 completely
    out = truncate_to_complete_sentences(text, max_words=24)
    assert out.endswith("2014.")
    assert "Oppenheimer" not in out

    # Oversized single sentence falls back gracefully with ellipsis
    long_single = " ".join(f"word{i}" for i in range(40)) + "."
    out2 = truncate_to_complete_sentences(long_single, max_words=12)
    assert out2.endswith("...")
    assert len(out2.split()) == 12


def test_format_observation_block_multiturn_vs_rag() -> None:
    docs = [
        RetrievedDoc(doc_id=1, title="Inception", text="Inception is a 2010 film directed by Nolan.", score=5.0),
        RetrievedDoc(doc_id=2, title="Interstellar", text="Interstellar is a 2014 film.", score=4.0),
    ]

    # Multi-turn with remaining budget & seen title marker
    obs_mt = format_observation_block(
        docs,
        max_doc_words=100,
        searches_used=2,
        max_search_calls=4,
        duplicate_of_turn=None,
        seen_titles=["inception"],
    )
    assert "<information>" in obs_mt and obs_mt.endswith("</information>")
    assert "Title: Inception (already seen)" in obs_mt
    assert "[Status: Search 2/4 used | 2 remaining]" in obs_mt

    # Final search forces answer instruction
    obs_last = format_observation_block(docs, max_doc_words=100, searches_used=4, max_search_calls=4)
    assert "0 remaining. Output your final <answer> now." in obs_last

    # Single-Turn RAG mode omits multi-turn status line
    obs_rag = format_observation_block(docs, max_doc_words=100, searches_used=None, max_search_calls=None)
    assert "[Status:" not in obs_rag
    assert "[Doc 1] Title: Inception" in obs_rag


def test_query_jaccard_and_duplicate_detection() -> None:
    assert query_jaccard("Christopher Nolan nationality", "nationality christopher nolan?") == 1.0
    assert query_jaccard("Inception director", "Christopher Nolan nationality") == 0.0
    prev = ["Inception film director", "Christopher Nolan nationality"]
    assert find_duplicate_query_turn("inception director film", prev, threshold=0.85) == 1
    assert find_duplicate_query_turn("Oppenheimer release year", prev, threshold=0.85) is None


def test_prompts_aligned_1shot_and_parameterized() -> None:
    from search_r1.prompts import (
        DIRECT_SYSTEM_PROMPT,
        RAG_SYSTEM_PROMPT,
        build_search_system_prompt,
    )

    p3 = build_search_system_prompt(max_search_calls=3)
    assert "up to 3 times" in p3
    assert "Search 1/3 used | 2 remaining" in p3
    assert "Search 2/3 used | 1 remaining" in p3

    # All three paradigms share the exact same 1-shot Eiffel Tower -> French conciseness anchor
    for prompt in (DIRECT_SYSTEM_PROMPT, RAG_SYSTEM_PROMPT, p3):
        assert "Eiffel Tower" in prompt
        assert "<answer>French</answer>" in prompt

