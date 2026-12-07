"""Build deduplicated Wikipedia corpus, run leakage audit, and emit strictly disjoint splits."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from search_r1.config import ensure_dir, load_yaml, resolve_work_subdirs
from search_r1.metrics import normalize_answer, normalize_title
from search_r1.retrieval.bm25_retriever import BM25Retriever

_WS_RE = re.compile(r"\s+")


def _clean_text(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def extract_context_paragraphs(row: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Extract `(title, lead_sentence, full_text)` triples from HotpotQA/2Wiki context field.

    Supports both HuggingFace Arrow struct format:
        {"title": [t1, ...], "sentences": [[s1, s2], ...]}
    and legacy JSON list-of-pairs format:
        [[t1, [s1, s2]], ...]
    """
    ctx = row.get("context")
    paragraphs: list[tuple[str, str, str]] = []
    if not ctx:
        return paragraphs

    if isinstance(ctx, dict):
        titles = ctx.get("title", [])
        sent_lists = ctx.get("sentences", [])
        pairs = zip(titles, sent_lists)
    elif isinstance(ctx, list):
        pairs = ((item[0], item[1]) for item in ctx if isinstance(item, (list, tuple)) and len(item) >= 2)
    else:
        return paragraphs

    for title, sents in pairs:
        clean_title = _clean_text(str(title))
        if isinstance(sents, str):
            sent_clean = [_clean_text(sents)]
        else:
            sent_clean = [_clean_text(str(s)) for s in sents if _clean_text(str(s))]
        if not clean_title or not sent_clean:
            continue
        lead = sent_clean[0]
        full = " ".join(sent_clean)
        paragraphs.append((clean_title, lead, full))
    return paragraphs


def extract_supporting_titles(row: dict[str, Any]) -> list[str]:
    """Extract deduplicated gold supporting article titles preserving order."""
    sf = row.get("supporting_facts")
    titles_raw: list[str] = []
    if isinstance(sf, dict):
        titles_raw = [str(t) for t in sf.get("title", [])]
    elif isinstance(sf, list):
        for item in sf:
            if isinstance(item, (list, tuple)) and item:
                titles_raw.append(str(item[0]))
            elif isinstance(item, str):
                titles_raw.append(item)

    seen: set[str] = set()
    ordered: list[str] = []
    for t in titles_raw:
        nt = normalize_title(t)
        if nt and nt not in seen:
            seen.add(nt)
            ordered.append(_clean_text(t))
    return ordered


def _extract_answers(raw_answer: Any) -> tuple[str, list[str]]:
    """Preserve scalar or multi-alias list answers without mangling into stringified lists."""
    if isinstance(raw_answer, (list, tuple)):
        aliases = [_clean_text(str(a)) for a in raw_answer if _clean_text(str(a))]
        primary = aliases[0] if aliases else ""
        return primary, aliases
    primary = _clean_text(str(raw_answer)) if raw_answer is not None else ""
    return primary, ([primary] if primary else [])


def _word_ngrams(norm_text: str, n: int) -> set[tuple[str, ...]]:
    toks = norm_text.split()
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def audit_question_leakage(
    train_items: list[dict[str, Any]],
    eval_items: list[dict[str, Any]],
    *,
    exact_match_filter: bool = True,
    ngram_size: int = 4,
    ngram_jaccard_threshold: float = 0.75,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Remove HotpotQA train items matching or near-duplicating any eval/val/gate question.

    Uses inverted n-gram postings for sub-second auditing across 90k x 20k questions.
    """
    eval_exact: set[str] = set()
    eval_ngrams: list[set[tuple[str, ...]]] = []
    eval_questions: list[str] = []
    eval_datasets: list[str] = []
    inverted: dict[tuple[str, ...], list[int]] = defaultdict(list)

    for idx, item in enumerate(eval_items):
        q_norm = normalize_answer(item["question"])
        eval_exact.add(q_norm)
        grams = _word_ngrams(q_norm, ngram_size)
        eval_ngrams.append(grams)
        eval_questions.append(item["question"])
        eval_datasets.append(str(item.get("dataset", "unknown")))
        for g in grams:
            inverted[g].append(idx)

    cleaned: list[dict[str, Any]] = []
    exact_flagged = 0
    ngram_flagged = 0
    flagged_by_eval_dataset: dict[str, int] = defaultdict(int)
    flagged_samples: list[dict[str, Any]] = []

    for item in train_items:
        q_norm = normalize_answer(item["question"])
        if exact_match_filter and q_norm in eval_exact:
            exact_flagged += 1
            if len(flagged_samples) < 20:
                flagged_samples.append(
                    {"reason": "exact", "train_id": item["id"], "question": item["question"]}
                )
            continue

        grams = _word_ngrams(q_norm, ngram_size)
        candidate_counts: dict[int, int] = defaultdict(int)
        for g in grams:
            for e_idx in inverted.get(g, ()):
                candidate_counts[e_idx] += 1

        is_near_dup = False
        best_jacc = 0.0
        best_eval_q = ""
        best_eval_ds = "unknown"
        for e_idx, inter in candidate_counts.items():
            union = len(grams) + len(eval_ngrams[e_idx]) - inter
            jacc = inter / union if union > 0 else 0.0
            if jacc >= ngram_jaccard_threshold:
                is_near_dup = True
                if jacc > best_jacc:
                    best_jacc = jacc
                    best_eval_q = eval_questions[e_idx]
                    best_eval_ds = eval_datasets[e_idx]

        if is_near_dup:
            ngram_flagged += 1
            flagged_by_eval_dataset[best_eval_ds] += 1
            if len(flagged_samples) < 20:
                flagged_samples.append(
                    {
                        "reason": "ngram_jaccard",
                        "jaccard": round(best_jacc, 4),
                        "train_id": item["id"],
                        "train_question": item["question"],
                        "matched_eval_dataset": best_eval_ds,
                        "matched_eval_question": best_eval_q,
                    }
                )
            continue

        cleaned.append(item)

    # Programmatic audit: verify zero 2Wiki rows exist in cleaned training split
    twowiki_rows_in_train = sum(1 for r in cleaned if str(r.get("dataset", "")).lower() == "2wiki")

    report = {
        "train_before": len(train_items),
        "train_after": len(cleaned),
        "eval_total_checked": len(eval_items),
        "exact_duplicates_removed": exact_flagged,
        "ngram_near_duplicates_removed": ngram_flagged,
        "ngram_flagged_by_eval_dataset": dict(flagged_by_eval_dataset),
        "verified_twowiki_rows_in_train": twowiki_rows_in_train,
        "ngram_size": ngram_size,
        "ngram_jaccard_threshold": ngram_jaccard_threshold,
        "flagged_samples": flagged_samples,
    }
    return cleaned, report


def stratified_sample(
    items: list[dict[str, Any]],
    n: int,
    *,
    key_fn,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministic stratified sampling without replacement."""
    if n <= 0:
        return []
    if n >= len(items):
        out = list(items)
        rng = random.Random(seed)
        rng.shuffle(out)
        return out

    rng = random.Random(seed)
    buckets: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        buckets[key_fn(item)].append(item)

    for b in buckets.values():
        rng.shuffle(b)

    keys = sorted(buckets.keys(), key=str)
    total = len(items)
    selected: list[dict[str, Any]] = []
    remainders: list[tuple[float, Any]] = []
    taken_per_key: dict[Any, int] = {}

    for k in keys:
        exact_quota = n * (len(buckets[k]) / total)
        floor_q = min(len(buckets[k]), int(exact_quota))
        taken_per_key[k] = floor_q
        selected.extend(buckets[k][:floor_q])
        remainders.append((exact_quota - floor_q, k))

    remainders.sort(key=lambda x: (-x[0], str(x[1])))
    shortfall = n - len(selected)
    for _, k in remainders:
        if shortfall <= 0:
            break
        cur = taken_per_key[k]
        if cur < len(buckets[k]):
            selected.append(buckets[k][cur])
            taken_per_key[k] = cur + 1
            shortfall -= 1

    if shortfall > 0:
        for k in keys:
            cur = taken_per_key[k]
            while cur < len(buckets[k]) and shortfall > 0:
                selected.append(buckets[k][cur])
                cur += 1
                shortfall -= 1

    rng.shuffle(selected)
    return selected


def partition_disjoint_splits(
    hp_train_raw: list[dict[str, Any]],
    hp_dev_all: list[dict[str, Any]],
    tw_dev_all: list[dict[str, Any]],
    *,
    hp_test_sizes: Sequence[int] = (500, 1000),
    tw_test_sizes: Sequence[int] = (500, 1000),
    mini_val_size: int = 100,
    oracle_gate_size: int = 300,
    easy_eval_size: int = 200,
    exact_match_filter: bool = True,
    ngram_size: int = 4,
    ngram_jaccard_threshold: float = 0.75,
    seed: int = 42,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Carve out strictly mutually disjoint Test / Mini-Val / Oracle-Gate / Easy-Eval / Train splits.

    Invariants asserted before returning:
      - `hotpot_test_max`, `hotpot_mini_val`, `hotpot_oracle_gate`, `hotpot_easy_eval`,
        and `hotpot_train_clean` are pairwise ID-disjoint.
      - `2wiki_test_max` and `2wiki_oracle_gate` are ID-disjoint.
      - `hotpot_train_clean` has been leakage-audited against ALL HotpotQA dev, 2Wiki dev,
        AND `hotpot_easy_eval` questions.
    """
    splits: dict[str, list[dict[str, Any]]] = {}

    # 1. HotpotQA Dev -> Test (max size) | Mini-Val | Oracle-Gate (strictly disjoint)
    hp_sizes_desc = sorted(set(int(s) for s in hp_test_sizes), reverse=True)
    hp_max_sz = hp_sizes_desc[0]
    hp_key = lambda x: (x["type"], x["level"])  # noqa: E731

    hp_test_max = stratified_sample(hp_dev_all, hp_max_sz, key_fn=hp_key, seed=seed)
    hp_used_ids = {r["id"] for r in hp_test_max}
    for sz in hp_sizes_desc:
        sub = hp_test_max if sz == hp_max_sz else stratified_sample(hp_test_max, sz, key_fn=hp_key, seed=seed)
        splits[f"hotpot_dev_{sz}"] = sub

    hp_rem_1 = [r for r in hp_dev_all if r["id"] not in hp_used_ids]
    hp_mini_val = stratified_sample(hp_rem_1, mini_val_size, key_fn=hp_key, seed=seed + 1)
    hp_used_ids |= {r["id"] for r in hp_mini_val}
    splits[f"hotpot_mini_val_{mini_val_size}"] = hp_mini_val

    hp_rem_2 = [r for r in hp_dev_all if r["id"] not in hp_used_ids]
    hp_oracle_gate = stratified_sample(hp_rem_2, oracle_gate_size, key_fn=hp_key, seed=seed + 2)
    hp_used_ids |= {r["id"] for r in hp_oracle_gate}
    splits[f"hotpot_oracle_gate_{oracle_gate_size}"] = hp_oracle_gate

    # 2. 2Wiki Dev -> Test (max size) | Oracle-Gate (strictly disjoint)
    tw_sizes_desc = sorted(set(int(s) for s in tw_test_sizes), reverse=True)
    tw_max_sz = tw_sizes_desc[0]
    tw_key = lambda x: x["type"]  # noqa: E731

    tw_test_max = stratified_sample(tw_dev_all, tw_max_sz, key_fn=tw_key, seed=seed)
    tw_used_ids = {r["id"] for r in tw_test_max}
    for sz in tw_sizes_desc:
        sub = tw_test_max if sz == tw_max_sz else stratified_sample(tw_test_max, sz, key_fn=tw_key, seed=seed)
        splits[f"2wiki_dev_{sz}"] = sub

    tw_rem = [r for r in tw_dev_all if r["id"] not in tw_used_ids]
    tw_oracle_gate = stratified_sample(tw_rem, oracle_gate_size, key_fn=tw_key, seed=seed + 3)
    tw_used_ids |= {r["id"] for r in tw_oracle_gate}
    splits[f"2wiki_oracle_gate_{oracle_gate_size}"] = tw_oracle_gate

    # 3. Easy Over-Search Evaluation Split (strictly eval-only, NEVER fed to training!)
    hp_rem_3_easy = [r for r in hp_dev_all if r["id"] not in hp_used_ids and r["level"] == "easy"]
    if len(hp_rem_3_easy) >= easy_eval_size:
        easy_eval = stratified_sample(hp_rem_3_easy, easy_eval_size, key_fn=lambda x: x["type"], seed=seed + 4)
        easy_source = "hotpot_dev_remaining"
        hp_train_candidates = list(hp_train_raw)
    else:
        # Official HotpotQA dev distractor is 100% level=="hard", so carve easy_eval from train FIRST
        # and exclude its IDs + near-duplicates from hp_train_clean via leakage audit.
        train_easy = [r for r in hp_train_raw if r["level"] == "easy"]
        easy_eval = stratified_sample(train_easy, easy_eval_size, key_fn=lambda x: x["type"], seed=seed + 4)
        easy_ids = {r["id"] for r in easy_eval}
        easy_source = "hotpot_train_held_out"
        hp_train_candidates = [r for r in hp_train_raw if r["id"] not in easy_ids]
    splits[f"hotpot_easy_eval_{easy_eval_size}"] = easy_eval

    # 4. Run leakage audit of train candidates against ALL dev + easy_eval questions
    all_protected_eval = hp_dev_all + tw_dev_all + easy_eval
    hp_train_clean, audit_report = audit_question_leakage(
        hp_train_candidates,
        all_protected_eval,
        exact_match_filter=exact_match_filter,
        ngram_size=ngram_size,
        ngram_jaccard_threshold=ngram_jaccard_threshold,
    )
    splits["hotpot_train_clean"] = hp_train_clean

    # 5. Programmatic pairwise disjointness assertions (P0 integrity lock)
    hp_groups = {
        "hotpot_test_max": {r["id"] for r in hp_test_max},
        "hotpot_mini_val": {r["id"] for r in hp_mini_val},
        "hotpot_oracle_gate": {r["id"] for r in hp_oracle_gate},
        "hotpot_easy_eval": {r["id"] for r in easy_eval},
        "hotpot_train_clean": {r["id"] for r in hp_train_clean},
    }
    group_names = list(hp_groups.keys())
    for i in range(len(group_names)):
        for j in range(i + 1, len(group_names)):
            a, b = group_names[i], group_names[j]
            overlap = hp_groups[a] & hp_groups[b]
            assert not overlap, f"Split overlap detected between {a} and {b}: {len(overlap)} shared IDs"

    tw_overlap = {r["id"] for r in tw_test_max} & {r["id"] for r in tw_oracle_gate}
    assert not tw_overlap, f"2Wiki split overlap detected: {len(tw_overlap)} shared IDs"
    assert audit_report["verified_twowiki_rows_in_train"] == 0, "2Wiki rows leaked into training split!"

    audit_report.update(
        {
            "easy_eval_source": easy_source,
            "disjointness_verified": True,
            "split_sizes": {k: len(v) for k, v in splits.items()},
        }
    )
    return splits, audit_report


def deduplicate_corpus_paragraphs(
    sources: Iterable[tuple[str, Iterable[dict[str, Any]]]],
) -> list[dict[str, Any]]:
    """Build a unique paragraph pool keyed by 128-bit digest of (normalized_title, normalized_text).

    Using compact 16-byte hashes instead of raw lowercased paragraph strings as dict keys
    cuts peak RAM by >1.5 GB on 12.7 GB Colab T4 runtimes.
    """
    seen_idx: dict[bytes, int] = {}
    corpus_docs: list[dict[str, Any]] = []

    for source_name, rows in sources:
        for row in rows:
            for title, lead, text in extract_context_paragraphs(row):
                h = hashlib.blake2b(
                    f"{normalize_title(title)}\x00{_clean_text(text).lower()}".encode("utf-8"),
                    digest_size=16,
                ).digest()
                existing_pos = seen_idx.get(h)
                if existing_pos is not None:
                    existing = corpus_docs[existing_pos]
                    if source_name not in existing["sources"]:
                        existing["sources"].append(source_name)
                    continue
                doc = {
                    "doc_id": len(corpus_docs),
                    "title": title,
                    "lead_sentence": lead,
                    "text": text,
                    "sources": [source_name],
                }
                seen_idx[h] = len(corpus_docs)
                corpus_docs.append(doc)
    return corpus_docs


def _normalize_qa_row(row: dict[str, Any], dataset_name: str, fallback_idx: int) -> dict[str, Any]:
    row_id = row.get("id") or row.get("_id") or f"{dataset_name}_{fallback_idx}"
    primary_ans, aliases = _extract_answers(row.get("answer"))
    return {
        "id": str(row_id),
        "dataset": dataset_name,
        "question": _clean_text(str(row["question"])),
        "answer": primary_ans,
        "answer_aliases": aliases,
        "type": str(row.get("type", "unknown")),
        "level": str(row.get("level", "unknown")),
        "supporting_titles": extract_supporting_titles(row),
    }


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_build(cfg_path: str | Path, work_dir_override: str | None = None, build_hybrid: bool = False) -> None:
    from datasets import load_dataset

    cfg = load_yaml(cfg_path)
    seed = int(cfg.get("seed", 42))
    dirs = resolve_work_subdirs(cfg, work_dir_override=work_dir_override)
    corpus_dir = ensure_dir(dirs["corpus_dir"])
    splits_dir = ensure_dir(dirs["splits_dir"])
    index_dir = ensure_dir(dirs["index_dir"])

    ds_cfg = cfg["datasets"]
    print(f"[build_corpus] Loading HotpotQA ({ds_cfg['hotpotqa']['hf_name']})...")
    hotpot = load_dataset(ds_cfg["hotpotqa"]["hf_name"], ds_cfg["hotpotqa"].get("hf_config"))
    print(f"[build_corpus] Loading 2WikiMultihopQA ({ds_cfg['twowiki']['hf_name']})...")
    twowiki_cfg = ds_cfg["twowiki"].get("hf_config")
    twowiki = (
        load_dataset(ds_cfg["twowiki"]["hf_name"], twowiki_cfg)
        if twowiki_cfg
        else load_dataset(ds_cfg["twowiki"]["hf_name"])
    )

    hotpot_val_split = "validation" if "validation" in hotpot else "dev"
    twowiki_val_split = "validation" if "validation" in twowiki else "dev"

    # 1. Build unified question-agnostic paragraph pool
    corpus_cfg = cfg["corpus"]
    pool_sources: list[tuple[str, Any]] = []
    if corpus_cfg.get("include_hotpot_train", True):
        pool_sources.append(("hotpot_train", hotpot["train"]))
    if corpus_cfg.get("include_hotpot_dev", True):
        pool_sources.append(("hotpot_dev", hotpot[hotpot_val_split]))
    if corpus_cfg.get("include_2wiki_train", True) and "train" in twowiki:
        pool_sources.append(("2wiki_train", twowiki["train"]))
    if corpus_cfg.get("include_2wiki_dev", True):
        pool_sources.append(("2wiki_dev", twowiki[twowiki_val_split]))

    print("[build_corpus] Deduplicating Wikipedia paragraphs across all splits...")
    corpus_docs = deduplicate_corpus_paragraphs(pool_sources)
    corpus_path = corpus_dir / "corpus.jsonl"
    _write_jsonl(corpus_path, corpus_docs)
    num_corpus_docs = len(corpus_docs)
    print(f"[build_corpus] Wrote {num_corpus_docs:,} unique paragraphs to {corpus_path}")
    # Drop `sources` lists right after persisting corpus.jsonl to trim RAM
    for d in corpus_docs:
        d.pop("sources", None)

    # 2. Partition strictly disjoint splits + run leakage audit
    hp_train_raw = [_normalize_qa_row(r, "hotpotqa", i) for i, r in enumerate(hotpot["train"])]
    hp_dev_all = [_normalize_qa_row(r, "hotpotqa", i) for i, r in enumerate(hotpot[hotpot_val_split])]
    tw_dev_all = [_normalize_qa_row(r, "2wiki", i) for i, r in enumerate(twowiki[twowiki_val_split])]
    # Release raw HuggingFace Arrow datasets immediately before leakage audit & BM25 indexing
    del hotpot, twowiki, pool_sources
    gc.collect()

    sp_cfg = cfg["splits"]
    audit_cfg = cfg["leakage_audit"]
    splits, audit_report = partition_disjoint_splits(
        hp_train_raw=hp_train_raw,
        hp_dev_all=hp_dev_all,
        tw_dev_all=tw_dev_all,
        hp_test_sizes=sp_cfg.get("hotpot_dev_sizes", [500, 1000]),
        tw_test_sizes=sp_cfg.get("twowiki_dev_sizes", [500, 1000]),
        mini_val_size=int(sp_cfg.get("mini_val_size", 100)),
        oracle_gate_size=int(sp_cfg.get("oracle_gate_size", 300)),
        easy_eval_size=int(sp_cfg.get("easy_eval_size", 200)),
        exact_match_filter=bool(audit_cfg.get("exact_match_filter", True)),
        ngram_size=int(audit_cfg.get("ngram_size", 4)),
        ngram_jaccard_threshold=float(audit_cfg.get("ngram_jaccard_threshold", 0.75)),
        seed=seed,
    )
    audit_report["corpus_unique_paragraphs"] = num_corpus_docs

    for split_name, rows in splits.items():
        _write_jsonl(splits_dir / f"{split_name}.jsonl", rows)
    _write_jsonl(splits_dir / "hotpot_dev_all.jsonl", hp_dev_all)
    _write_jsonl(splits_dir / "2wiki_dev_all.jsonl", tw_dev_all)
    (splits_dir / "leakage_audit.json").write_text(
        json.dumps(audit_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"[build_corpus] Disjoint splits & leakage audit complete: train {audit_report['train_before']} -> "
        f"{audit_report['train_after']} (exact={audit_report['exact_duplicates_removed']}, "
        f"ngram={audit_report['ngram_near_duplicates_removed']}, "
        f"disjoint_verified={audit_report['disjointness_verified']})"
    )
    # Free all QA split lists BEFORE BM25S tokenization to keep peak RAM safe on 12.7 GB T4
    del hp_train_raw, hp_dev_all, tw_dev_all, splits
    gc.collect()

    # 3. Build BM25S index
    bm25_cfg = cfg["retriever"]["bm25"]
    bm25_dir = index_dir / "bm25"
    print(f"[build_corpus] Building title+lead boosted BM25S index -> {bm25_dir}...")
    bm25 = BM25Retriever.build_from_docs(
        corpus_docs,
        method=bm25_cfg.get("method", "lucene"),
        k1=float(bm25_cfg.get("k1", 1.5)),
        b=float(bm25_cfg.get("b", 0.75)),
        title_boost_repeat=int(corpus_cfg.get("title_boost_repeat", 2)),
        include_lead_sentence_boost=bool(corpus_cfg.get("include_lead_sentence_boost", True)),
        show_progress=True,
    )
    bm25.save(bm25_dir, save_corpus=True)
    print(f"[build_corpus] BM25S index saved ({bm25.corpus_size:,} docs).")

    if build_hybrid or cfg["retriever"].get("mode") == "hybrid":
        run_build_dense_only(cfg_path, work_dir_override=work_dir_override)


def run_build_dense_only(cfg_path: str | Path, work_dir_override: str | None = None) -> None:
    """Build only the FAISS-IVF dense index from an already-created `corpus.jsonl`."""
    from search_r1.retrieval.hybrid_retriever import HybridRRFRetriever

    cfg = load_yaml(cfg_path)
    dirs = resolve_work_subdirs(cfg, work_dir_override=work_dir_override)
    corpus_path = dirs["corpus_dir"] / "corpus.jsonl"
    if not corpus_path.exists():
        raise FileNotFoundError(f"Expected existing corpus at {corpus_path}; run build_corpus first.")

    corpus_docs: list[dict[str, Any]] = []
    with corpus_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                corpus_docs.append(json.loads(line))

    hyb_cfg = cfg["retriever"]["hybrid"]
    dense_dir = ensure_dir(dirs["index_dir"]) / "dense_ivf"
    print(f"[build_corpus] Building dense FAISS-IVF index ({len(corpus_docs):,} docs) -> {dense_dir}...")
    HybridRRFRetriever.build_dense_index(
        corpus_docs,
        output_dir=dense_dir,
        dense_model_name=hyb_cfg.get("dense_model", "BAAI/bge-small-en-v1.5"),
        batch_size=int(hyb_cfg.get("dense_batch_size", 256)),
        nlist=int(hyb_cfg.get("faiss_nlist", 1024)),
        nprobe=int(hyb_cfg.get("faiss_nprobe", 16)),
    )
    print(f"[build_corpus] Dense FAISS-IVF index saved to {dense_dir}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Search-R1-Lite corpus, splits, and BM25S index.")
    parser.add_argument("--config", type=str, default="configs/data.yaml")
    parser.add_argument("--work_dir", type=str, default=None)
    parser.add_argument("--build_hybrid", action="store_true", help="Also build bge-small + FAISS-IVF index.")
    parser.add_argument(
        "--dense_only",
        action="store_true",
        help="Build only dense FAISS-IVF index from existing corpus.jsonl.",
    )
    args = parser.parse_args()
    if args.dense_only:
        run_build_dense_only(args.config, work_dir_override=args.work_dir)
    else:
        run_build(args.config, work_dir_override=args.work_dir, build_hybrid=args.build_hybrid)


if __name__ == "__main__":
    main()
