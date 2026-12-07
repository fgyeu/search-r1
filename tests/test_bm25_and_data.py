"""Unit tests for BM25S retriever, LRU/dedup cache, leakage audit, oracle gate, and metrics."""

from __future__ import annotations

from pathlib import Path

from search_r1.data.build_corpus import (
    _normalize_qa_row,
    audit_question_leakage,
    deduplicate_corpus_paragraphs,
    partition_disjoint_splits,
    stratified_sample,
)
from search_r1.eval.run_eval import (
    aggregate_eval_dir,
    evaluate_direct_or_rag,
    render_comparison_markdown,
    summarize_eval_records,
)
from search_r1.metrics import (
    evidence_recall_metrics,
    exact_match_score,
    extract_answer_text,
    f1_score,
    length_capped_f1,
)
from search_r1.retrieval.bm25_retriever import BM25Retriever
from search_r1.retrieval.oracle_check import evaluate_oracle_split


def _mini_corpus() -> list[dict]:
    return [
        {
            "doc_id": 0,
            "title": "Inception",
            "lead_sentence": "Inception is a 2010 science fiction action film written and directed by Christopher Nolan.",
            "text": "Inception is a 2010 science fiction action film written and directed by Christopher Nolan. Leonardo DiCaprio stars as a thief.",
        },
        {
            "doc_id": 1,
            "title": "Christopher Nolan",
            "lead_sentence": "Sir Christopher Edward Nolan is a British and American filmmaker.",
            "text": "Sir Christopher Edward Nolan is a British and American filmmaker. He is known for Hollywood blockbusters.",
        },
        {
            "doc_id": 2,
            "title": "The Matrix",
            "lead_sentence": "The Matrix is a 1999 science fiction action film written and directed by the Wachowskis.",
            "text": "The Matrix is a 1999 science fiction action film written and directed by the Wachowskis. It stars Keanu Reeves.",
        },
        {
            "doc_id": 3,
            "title": "Keanu Reeves",
            "lead_sentence": "Keanu Charles Reeves is a Canadian actor.",
            "text": "Keanu Charles Reeves is a Canadian actor. Born in Beirut and raised in Toronto.",
        },
        {
            "doc_id": 4,
            "title": "Paris",
            "lead_sentence": "Paris is the capital and largest city of France.",
            "text": "Paris is the capital and largest city of France. The Seine runs through Paris.",
        },
    ]


def test_bm25_build_save_load_dedup_and_lru_cache(tmp_path: Path) -> None:
    docs = _mini_corpus()
    bm25 = BM25Retriever.build_from_docs(docs, show_progress=False, lru_cache_size=100)
    idx_dir = tmp_path / "bm25_idx"
    bm25.save(idx_dir, save_corpus=True)

    loaded = BM25Retriever.load(idx_dir, mmap=True, lru_cache_size=100)
    assert loaded.corpus_size == len(docs)

    # Batch with intra-batch duplicates ("Inception" twice with differing case/spaces)
    res = loaded.batch_search(["Inception", "  inception  ", "Keanu Reeves"], top_k=2)
    assert res[0][0].title == "Inception"
    assert res[1][0].title == "Inception"
    assert res[2][0].title == "Keanu Reeves"
    assert loaded.stats.total_queries == 3
    assert loaded.stats.intra_batch_dedup_hits == 1
    assert loaded.stats.backend_queries == 2
    assert loaded.stats.cache_hits == 0

    # Second call hits cross-step LRU cache with 0 backend queries
    res2 = loaded.batch_search(["inception", "Keanu Reeves"], top_k=2)
    assert res2[0][0].title == "Inception"
    assert loaded.stats.cache_hits == 2
    assert loaded.stats.backend_queries == 2


def test_oracle_split_metrics() -> None:
    bm25 = BM25Retriever.build_from_docs(_mini_corpus(), show_progress=False)
    items = [
        {
            "id": "1",
            "question": "What nationality is the director of Inception?",
            "answer": "British and American",
            "supporting_titles": ["Inception", "Christopher Nolan"],
        },
        {
            "id": "2",
            "question": "What nationality is the lead actor of The Matrix?",
            "answer": "Canadian",
            "supporting_titles": ["The Matrix", "Keanu Reeves"],
        },
    ]
    rep = evaluate_oracle_split(bm25, items, ks=[3, 5], bootstrap_resamples=50, seed=42)
    assert rep["gold_title"]["@3"]["title_recall"] == 1.0
    assert rep["gold_title"]["@3"]["all_gold_coverage"] == 1.0
    assert rep["entity_noisy"]["@3"]["title_recall"] == 1.0
    assert 0.0 <= rep["raw_question"]["@3"]["hit"] <= 1.0


def test_corpus_dedup_leakage_audit_and_stratified_sample() -> None:
    # Supports both HF struct-of-lists and list-of-pairs formats
    rows_a = [
        {
            "context": {
                "title": ["Inception", "Paris"],
                "sentences": [["Inception is a film.", "Directed by Nolan."], ["Paris is in France."]],
            }
        }
    ]
    rows_b = [
        {
            "context": [
                ["inception", ["Inception is a film.", "Directed by Nolan."]],  # duplicate
                ["Berlin", ["Berlin is the capital of Germany."]],
            ]
        }
    ]
    corpus = deduplicate_corpus_paragraphs([("hotpot_train", rows_a), ("2wiki_dev", rows_b)])
    assert len(corpus) == 3
    inc = [d for d in corpus if d["title"].lower() == "inception"][0]
    assert set(inc["sources"]) == {"hotpot_train", "2wiki_dev"}

    train = [
        {"id": "t1", "question": "Who directed the 2010 film Inception?"},
        {"id": "t2", "question": "Who directed the 2010 science fiction film Inception today?"},  # near-dup
        {"id": "t3", "question": "What is the capital city of Germany in Europe?"},
    ]
    dev = [
        {"id": "d1", "question": "Who directed the 2010 film Inception?"},
        {"id": "d2", "question": "Who directed the 2010 science fiction film Inception?"},
    ]
    cleaned, report = audit_question_leakage(train, dev, ngram_size=4, ngram_jaccard_threshold=0.70)
    assert [x["id"] for x in cleaned] == ["t3"]
    assert report["exact_duplicates_removed"] == 1
    assert report["ngram_near_duplicates_removed"] == 1

    # Stratified sampling preserves class ratios deterministically
    pool = [{"id": f"a{i}", "type": "bridge"} for i in range(60)] + [
        {"id": f"b{i}", "type": "comparison"} for i in range(40)
    ]
    s1 = stratified_sample(pool, 20, key_fn=lambda x: x["type"], seed=42)
    s2 = stratified_sample(pool, 20, key_fn=lambda x: x["type"], seed=42)
    assert s1 == s2
    assert sum(1 for x in s1 if x["type"] == "bridge") == 12
    assert sum(1 for x in s1 if x["type"] == "comparison") == 8


def test_metrics_and_markdown_table() -> None:
    assert exact_match_score("The Matrix!", "matrix") == 1.0
    assert f1_score("yes", "no") == 0.0
    assert f1_score("Christopher Nolan", "Sir Christopher Nolan") > 0.75

    # Anti-F1 verbosity hacking check
    short_f1 = length_capped_f1("Christopher Nolan", "Christopher Nolan", max_words=15)
    verbose_ans = "Christopher Nolan " + " ".join(f"filler{i}" for i in range(35))
    assert short_f1 == 1.0
    assert length_capped_f1(verbose_ans, "Christopher Nolan", max_words=15) == 0.0

    assert extract_answer_text("<think>ok</think><answer>  Paris </answer>") == "Paris"
    assert extract_answer_text("no tags here") is None

    ev = evidence_recall_metrics(["Inception", "Misc"], ["inception", "Christopher Nolan"])
    assert ev == {"hit": 1.0, "all_covered": 0.0, "recall": 0.5}

    s = summarize_eval_records(
        [
            {
                "em": 1.0,
                "f1": 1.0,
                "searches_used": 2,
                "evidence_hit": 1.0,
                "evidence_all_covered": 1.0,
                "evidence_recall": 1.0,
                "format_valid": True,
                "dup_query_count": 0,
            }
        ],
        method="react",
    )
    md = render_comparison_markdown({"react": {"hotpot": s, "twowiki": s}})
    assert "| `react` | 100.00% |" in md


def test_evaluate_direct_and_rag_end_to_end(tmp_path: Path) -> None:
    import json

    from test_trajectory_mask import QwenLikeBPEMockTokenizer
    from search_r1.rollout.base import TurnGeneration

    tok = QwenLikeBPEMockTokenizer()
    bm25 = BM25Retriever.build_from_docs(_mini_corpus(), show_progress=False)

    class _DummyBackend:
        def generate_turn(self, prompts, *, max_new_tokens, stop_strings, temperature=0.0, top_p=1.0, return_logprobs=False):
            assert temperature == 0.0
            outs = []
            for p in prompts:
                txt = tok.decode(p)
                ans = "British and American" if "Christopher Nolan" in txt else "Unknown"
                outs.append(TurnGeneration(token_ids=tok.encode(f"<think>ok</think><answer>{ans}</answer>")))
            return outs

    items = [
        {
            "id": "e1",
            "dataset": "hotpotqa",
            "question": "Who is Christopher Nolan and what is his nationality?",
            "answer": "British and American",
            "answer_aliases": ["British and American", "UK and US"],
            "supporting_titles": ["Christopher Nolan"],
        }
    ]
    rec_d, sum_d = evaluate_direct_or_rag("direct", items, _DummyBackend(), tok, batch_size=2)
    assert sum_d["em"] == 1.0 and sum_d["avg_search_turns"] == 0.0 and rec_d[0]["format_valid"] is True

    rec_r, sum_r = evaluate_direct_or_rag(
        "rag", items, _DummyBackend(), tok, retriever=bm25, rag_top_k=3, batch_size=2
    )
    assert sum_r["em"] == 1.0 and sum_r["avg_search_turns"] == 1.0
    assert sum_r["evidence_recall"] == 1.0 and rec_r[0]["format_valid"] is True

    # Verify aggregate_eval_dir isolates by size AND run_tag (no silent mix-up across 500 vs 1000)
    (tmp_path / "summary_direct_hotpot_500_bm25.json").write_text(
        json.dumps({"method": "direct", "benchmark": "hotpot", "num_samples": 500, "run_tag": "bm25", "summary": sum_d}),
        encoding="utf-8",
    )
    (tmp_path / "summary_rag_hotpot_500_bm25.json").write_text(
        json.dumps({"method": "rag", "benchmark": "hotpot", "num_samples": 500, "run_tag": "bm25", "summary": sum_r}),
        encoding="utf-8",
    )
    (tmp_path / "summary_rag_hotpot_1000_hybrid.json").write_text(
        json.dumps(
            {
                "method": "rag",
                "benchmark": "hotpot",
                "num_samples": 1000,
                "run_tag": "hybrid",
                "summary": {**sum_r, "em": 0.1234},
            }
        ),
        encoding="utf-8",
    )
    md = aggregate_eval_dir(tmp_path, hotpot_size=500, run_tag="bm25")
    assert "| `direct` |" in md and "| `rag` | 100.00% |" in md
    assert "12.34%" not in md


def test_partition_disjoint_splits_and_list_answer_aliases() -> None:
    # Verify list answers are preserved as aliases rather than stringified lists
    norm_row = _normalize_qa_row(
        {
            "_id": "tw_1",
            "question": "What is the capital of France?",
            "answer": ["Paris", "City of Light"],
            "type": "compositional",
            "supporting_facts": {"title": ["Paris"]},
        },
        dataset_name="2wiki",
        fallback_idx=0,
    )
    assert norm_row["id"] == "tw_1"
    assert norm_row["answer"] == "Paris"
    assert norm_row["answer_aliases"] == ["Paris", "City of Light"]
    assert exact_match_score("City of Light", norm_row["answer_aliases"]) == 1.0

    # Simulate realistic HotpotQA dev (100% hard) + train (easy/hard + leaked dup) + 2Wiki dev
    hp_dev = [
        {
            "id": f"hp_dev_{i}",
            "dataset": "hotpotqa",
            "question": f"Unique HotpotQA dev question number {i} about entity alpha{i}?",
            "answer": f"ans{i}",
            "answer_aliases": [f"ans{i}"],
            "type": "bridge" if i % 2 == 0 else "comparison",
            "level": "hard",
            "supporting_titles": [f"Title{i}"],
        }
        for i in range(60)
    ]
    tw_dev = [
        {
            "id": f"tw_dev_{i}",
            "dataset": "2wiki",
            "question": f"Unique 2Wiki dev question number {i} about entity beta{i}?",
            "answer": f"tans{i}",
            "answer_aliases": [f"tans{i}"],
            "type": "compositional" if i % 2 == 0 else "inference",
            "level": "unknown",
            "supporting_titles": [f"TwTitle{i}"],
        }
        for i in range(40)
    ]
    hp_train = [
        {
            "id": f"hp_tr_easy_{i}",
            "dataset": "hotpotqa",
            "question": f"Easy HotpotQA train question {i} about topic gamma{i}?",
            "answer": f"eans{i}",
            "answer_aliases": [f"eans{i}"],
            "type": "bridge",
            "level": "easy",
            "supporting_titles": [f"EasyTitle{i}"],
        }
        for i in range(25)
    ] + [
        {
            "id": "hp_tr_leaked_dev",
            "dataset": "hotpotqa",
            "question": hp_dev[0]["question"],  # exact leak with dev
            "answer": "ans0",
            "answer_aliases": ["ans0"],
            "type": "bridge",
            "level": "hard",
            "supporting_titles": ["Title0"],
        },
        {
            "id": "hp_tr_clean_hard",
            "dataset": "hotpotqa",
            "question": "Completely clean hard training question about delta999?",
            "answer": "dans",
            "answer_aliases": ["dans"],
            "type": "bridge",
            "level": "hard",
            "supporting_titles": ["Delta999"],
        },
    ]

    splits, report = partition_disjoint_splits(
        hp_train_raw=hp_train,
        hp_dev_all=hp_dev,
        tw_dev_all=tw_dev,
        hp_test_sizes=(10, 20),
        tw_test_sizes=(10, 20),
        mini_val_size=8,
        oracle_gate_size=12,
        easy_eval_size=10,
        seed=42,
    )
    assert report["disjointness_verified"] is True
    assert report["verified_twowiki_rows_in_train"] == 0
    assert report["exact_duplicates_removed"] == 1
    assert report["easy_eval_source"] == "hotpot_train_held_out"

    # Explicit pairwise disjointness double-check
    id_sets = {
        k: {r["id"] for r in splits[k]}
        for k in ("hotpot_dev_20", "hotpot_mini_val_8", "hotpot_oracle_gate_12", "hotpot_easy_eval_10", "hotpot_train_clean")
    }
    names = list(id_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert id_sets[names[i]].isdisjoint(id_sets[names[j]])
    assert {r["id"] for r in splits["2wiki_dev_20"]}.isdisjoint({r["id"] for r in splits["2wiki_oracle_gate_12"]})
    assert "hp_tr_leaked_dev" not in id_sets["hotpot_train_clean"]
    assert "hp_tr_clean_hard" in id_sets["hotpot_train_clean"]


def test_all_notebook_code_cells_are_valid_pure_python() -> None:
    import ast
    import json

    nb_dir = Path(__file__).resolve().parent.parent / "notebooks"
    nb_files = sorted(nb_dir.glob("*.ipynb"))
    assert nb_files, "Expected at least one notebook in notebooks/"
    for nb_path in nb_files:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb["cells"]):
            if cell.get("cell_type") != "code":
                continue
            src = "".join(cell.get("source", []))
            # Ensures zero IPython magic syntax traps (e.g. comment before %%bash)
            ast.parse(src, filename=f"{nb_path.name}#cell_{idx}")



