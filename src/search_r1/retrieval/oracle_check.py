"""Oracle Recall@3 / @5 / @20 retrieval gate for deciding BM25 vs Hybrid RRF."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from search_r1.config import load_yaml, resolve_work_subdirs
from search_r1.metrics import normalize_title
from search_r1.retrieval.base import BaseRetriever
from search_r1.retrieval.bm25_retriever import BM25Retriever

_STOPWORDS = {
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "is", "are", "was", "were", "be", "been", "being", "the", "a", "an",
    "in", "on", "at", "of", "to", "for", "from", "by", "with", "about",
    "as", "into", "that", "this", "these", "those", "and", "or", "both",
    "did", "do", "does", "has", "have", "had", "same", "first", "more",
}
_WORD_RE = re.compile(r"[a-zA-Z0-9]+")


def _extract_content_keywords(question: str, exclude_text: str, max_words: int = 2) -> list[str]:
    excl = {w.lower() for w in _WORD_RE.findall(exclude_text)}
    out: list[str] = []
    for w in _WORD_RE.findall(question):
        wl = w.lower()
        if len(wl) < 3 or wl in _STOPWORDS or wl in excl or wl in out:
            continue
        out.append(wl)
        if len(out) >= max_words:
            break
    return out


def make_noisy_entity_query(gold_title: str, question: str) -> str:
    """Construct a realistic imperfect multi-hop agent query from gold title + question terms."""
    # Drop parenthetical Wikipedia disambiguators like "(film)" to simulate natural agent queries
    base = re.sub(r"\s*\([^)]*\)\s*", " ", gold_title).strip().lower()
    kws = _extract_content_keywords(question, exclude_text=base, max_words=2)
    return " ".join([base, *kws]).strip()


def bootstrap_ci(values: list[float], n_resamples: int = 500, seed: int = 42) -> tuple[float, float, float]:
    """Return (mean, ci_low_95, ci_high_95)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean = float(arr.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return mean, float(lo), float(hi)


def evaluate_oracle_split(
    retriever: BaseRetriever,
    items: list[dict[str, Any]],
    *,
    ks: list[int] = [3, 5, 20],
    bootstrap_resamples: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Raw-Question, Gold-Title, and Entity-Noisy Recall@k with 95% bootstrap CIs."""
    max_k = max(ks)
    valid_items = [it for it in items if it.get("supporting_titles")]

    # 1. Raw-Question probe (Single-Turn RAG ceiling & Hop-1 discoverability)
    raw_queries = [it["question"] for it in valid_items]
    raw_results = retriever.batch_search(raw_queries, top_k=max_k)

    raw_hit: dict[int, list[float]] = {k: [] for k in ks}
    raw_cov: dict[int, list[float]] = {k: [] for k in ks}
    raw_rec: dict[int, list[float]] = {k: [] for k in ks}

    for it, docs in zip(valid_items, raw_results):
        gold_set = {normalize_title(t) for t in it["supporting_titles"]}
        doc_titles = [normalize_title(d.title) for d in docs]
        for k in ks:
            top_set = set(doc_titles[:k])
            inter = len(gold_set & top_set)
            raw_hit[k].append(1.0 if inter > 0 else 0.0)
            raw_cov[k].append(1.0 if inter == len(gold_set) else 0.0)
            raw_rec[k].append(inter / len(gold_set))

    # 2. Gold-Title probe & 3. Entity-Noisy probe (per supporting title)
    gold_queries: list[str] = []
    noisy_queries: list[str] = []
    query_meta: list[tuple[int, str]] = []  # (item_idx, norm_gold_title)

    for idx, it in enumerate(valid_items):
        for title in it["supporting_titles"]:
            gold_queries.append(title)
            noisy_queries.append(make_noisy_entity_query(title, it["question"]))
            query_meta.append((idx, normalize_title(title)))

    gold_results = retriever.batch_search(gold_queries, top_k=max_k)
    noisy_results = retriever.batch_search(noisy_queries, top_k=max_k)

    def _agg_per_title(batch_res: list[list[Any]]) -> dict[str, Any]:
        per_title_hit: dict[int, list[float]] = {k: [] for k in ks}
        per_item_all: dict[int, list[bool]] = {k: [True] * len(valid_items) for k in ks}

        for (item_idx, norm_t), docs in zip(query_meta, batch_res):
            doc_titles = [normalize_title(d.title) for d in docs]
            for k in ks:
                found = norm_t in doc_titles[:k]
                per_title_hit[k].append(1.0 if found else 0.0)
                if not found:
                    per_item_all[k][item_idx] = False

        out: dict[str, Any] = {}
        for k in ks:
            m_rec, lo_rec, hi_rec = bootstrap_ci(per_title_hit[k], bootstrap_resamples, seed)
            m_all, lo_all, hi_all = bootstrap_ci(
                [1.0 if x else 0.0 for x in per_item_all[k]], bootstrap_resamples, seed
            )
            out[f"@{k}"] = {
                "title_recall": round(m_rec, 4),
                "title_recall_ci95": [round(lo_rec, 4), round(hi_rec, 4)],
                "all_gold_coverage": round(m_all, 4),
                "all_gold_coverage_ci95": [round(lo_all, 4), round(hi_all, 4)],
            }
        return out

    raw_summary: dict[str, Any] = {}
    for k in ks:
        mh, loh, hih = bootstrap_ci(raw_hit[k], bootstrap_resamples, seed)
        mc, loc, hic = bootstrap_ci(raw_cov[k], bootstrap_resamples, seed)
        mr, lor, hir = bootstrap_ci(raw_rec[k], bootstrap_resamples, seed)
        raw_summary[f"@{k}"] = {
            "hit": round(mh, 4),
            "hit_ci95": [round(loh, 4), round(hih, 4)],
            "all_gold_coverage": round(mc, 4),
            "all_gold_coverage_ci95": [round(loc, 4), round(hic, 4)],
            "mean_title_recall": round(mr, 4),
            "mean_title_recall_ci95": [round(lor, 4), round(hir, 4)],
        }

    return {
        "num_questions": len(valid_items),
        "num_gold_titles": len(query_meta),
        "raw_question": raw_summary,
        "gold_title": _agg_per_title(gold_results),
        "entity_noisy": _agg_per_title(noisy_results),
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_oracle_gate(
    cfg_path: str | Path,
    *,
    work_dir_override: str | None = None,
    mode_override: str | None = None,
) -> dict[str, Any]:
    cfg = load_yaml(cfg_path)
    dirs = resolve_work_subdirs(cfg, work_dir_override=work_dir_override)
    gate_cfg = cfg["oracle_gate"]
    mode = mode_override or cfg["retriever"].get("mode", "bm25")

    bm25_dir = dirs["index_dir"] / "bm25"
    if mode == "hybrid":
        from search_r1.retrieval.hybrid_retriever import HybridRRFRetriever

        hyb_cfg = cfg["retriever"]["hybrid"]
        retriever: BaseRetriever = HybridRRFRetriever.load(
            bm25_dir=bm25_dir,
            dense_dir=dirs["index_dir"] / "dense_ivf",
            encoder_device="cpu",
            candidate_k=int(hyb_cfg.get("candidate_k", 20)),
            rrf_k=int(hyb_cfg.get("rrf_k", 60)),
            lru_cache_size=int(cfg["retriever"].get("lru_cache_size", 50_000)),
        )
    else:
        retriever = BM25Retriever.load(
            bm25_dir,
            mmap=True,
            lru_cache_size=int(cfg["retriever"].get("lru_cache_size", 50_000)),
        )

    gate_size = int(cfg.get("splits", {}).get("oracle_gate_size", 300))
    resamples = int(gate_cfg.get("bootstrap_resamples", 500))
    ks = [int(k) for k in gate_cfg.get("ks", [3, 5, 20])]
    seed = int(cfg.get("seed", 42))

    # Strictly disjoint oracle gate splits (never peek at dev_500 / dev_1000 final test sets!)
    hp_gate_path = dirs["splits_dir"] / f"hotpot_oracle_gate_{gate_size}.jsonl"
    tw_gate_path = dirs["splits_dir"] / f"2wiki_oracle_gate_{gate_size}.jsonl"
    hp_sub = load_jsonl(hp_gate_path)
    tw_sub = load_jsonl(tw_gate_path)

    hp_metrics = evaluate_oracle_split(retriever, hp_sub, ks=ks, bootstrap_resamples=resamples, seed=seed)
    tw_metrics = evaluate_oracle_split(retriever, tw_sub, ks=ks, bootstrap_resamples=resamples, seed=seed + 1)

    min_gt3 = float(gate_cfg.get("min_gold_title_recall_at_3", 0.72))
    min_gt5 = float(gate_cfg.get("min_gold_title_recall_at_5", 0.80))
    min_en5 = float(gate_cfg.get("min_entity_noisy_recall_at_5", 0.55))

    triggers: list[str] = []
    for name, res in [("hotpot_dev", hp_metrics), ("2wiki_dev", tw_metrics)]:
        gt3 = res["gold_title"]["@3"]["title_recall"]
        gt5 = res["gold_title"]["@5"]["title_recall"]
        en5 = res["entity_noisy"]["@5"]["title_recall"]
        if gt3 < min_gt3:
            triggers.append(f"{name} gold_title@3={gt3:.4f} < {min_gt3}")
        if gt5 < min_gt5:
            triggers.append(f"{name} gold_title@5={gt5:.4f} < {min_gt5}")
        if en5 < min_en5:
            triggers.append(f"{name} entity_noisy@5={en5:.4f} < {min_en5}")

    recommendation = "TRIGGER_HYBRID" if triggers else "KEEP_BM25"
    report = {
        "retriever_mode": mode,
        "recommendation": recommendation,
        "triggers": triggers,
        "thresholds": {
            "min_gold_title_recall_at_3": min_gt3,
            "min_gold_title_recall_at_5": min_gt5,
            "min_entity_noisy_recall_at_5": min_en5,
        },
        "hotpot_dev": hp_metrics,
        "2wiki_dev": tw_metrics,
        "retriever_stats": retriever.stats.to_dict(),
    }

    out_path = dirs["index_dir"] / f"oracle_gate_report_{mode}.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Pretty console summary
    print("\n================ ORACLE RETRIEVAL GATE REPORT ================")
    print(f"Retriever Mode : {mode}")
    print(f"Decision       : {recommendation}")
    if triggers:
        print("Triggered by   :", "; ".join(triggers))
    for name in ("hotpot_dev", "2wiki_dev"):
        r = report[name]
        print(f"\n[{name}] (n={r['num_questions']} questions, {r['num_gold_titles']} gold titles)")
        print("  Probe         |   @3 (Title / AllCov)   |   @5 (Title / AllCov)   |  @20 (Title / AllCov)")
        for probe in ("raw_question", "gold_title", "entity_noisy"):
            p = r[probe]
            if probe == "raw_question":
                vals = [f"{p[f'@{k}']['mean_title_recall']:.3f} / {p[f'@{k}']['all_gold_coverage']:.3f}" for k in ks]
            else:
                vals = [f"{p[f'@{k}']['title_recall']:.3f} / {p[f'@{k}']['all_gold_coverage']:.3f}" for k in ks]
            print(f"  {probe:13s} | {vals[0]:23s} | {vals[1]:23s} | {vals[2]}")
    print(f"\nRetriever stats: {report['retriever_stats']}")
    print(f"Saved report -> {out_path}\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Oracle Recall@3/@5/@20 retrieval gate.")
    parser.add_argument("--config", type=str, default="configs/data.yaml")
    parser.add_argument("--work_dir", type=str, default=None)
    parser.add_argument("--mode", type=str, choices=["bm25", "hybrid"], default=None)
    args = parser.parse_args()
    run_oracle_gate(args.config, work_dir_override=args.work_dir, mode_override=args.mode)


if __name__ == "__main__":
    main()
