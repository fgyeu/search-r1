"""Unified greedy evaluation CLI for Direct, Single-Turn RAG (Top-6), ReAct, SFT, and RL.

All methods share the exact same corpus index, sentence-aligned observation truncator,
greedy decoding (temperature=0.0, do_sample=False), and Token-ID TrajectoryBuilder.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

from tqdm import tqdm

from search_r1.config import ensure_dir, load_yaml, resolve_work_subdirs
from search_r1.env.observation import format_observation_block
from search_r1.env.search_env import BatchSearchEnv, SearchEnvConfig
from search_r1.metrics import (
    evidence_recall_metrics,
    exact_match_score,
    extract_answer_text,
    f1_score,
)
from search_r1.prompts import build_direct_messages, build_rag_messages
from search_r1.retrieval.base import BaseRetriever
from search_r1.retrieval.bm25_retriever import BM25Retriever
from search_r1.rollout.base import RolloutBackend


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _encode_messages(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    if hasattr(tokenizer, "apply_chat_template"):
        encoded = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )
        if isinstance(encoded, dict):
            return list(encoded["input_ids"])
        if hasattr(encoded, "input_ids"):
            return list(encoded.input_ids)
        return list(encoded)
    flat = "\n\n".join(m["content"] for m in messages) + "\n"
    return list(tokenizer.encode(flat, add_special_tokens=False))


def _load_retriever(data_cfg: dict[str, Any], index_dir: Path, mode_override: str | None = None) -> BaseRetriever:
    mode = mode_override or data_cfg["retriever"].get("mode", "bm25")
    lru_size = int(data_cfg["retriever"].get("lru_cache_size", 50_000))
    bm25_dir = index_dir / "bm25"
    if mode == "hybrid":
        from search_r1.retrieval.hybrid_retriever import HybridRRFRetriever

        hyb = data_cfg["retriever"]["hybrid"]
        return HybridRRFRetriever.load(
            bm25_dir=bm25_dir,
            dense_dir=index_dir / "dense_ivf",
            encoder_device="cpu",
            candidate_k=int(hyb.get("candidate_k", 20)),
            rrf_k=int(hyb.get("rrf_k", 60)),
            lru_cache_size=lru_size,
        )
    return BM25Retriever.load(bm25_dir, mmap=True, lru_cache_size=lru_size)


def _load_hf_model_and_tokenizer(
    model_name: str,
    *,
    dtype_str: str = "bfloat16",
    lora_paths: Sequence[str] = (),
) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
    }
    if dtype_str.lower() == "auto":
        if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
            torch_dtype = torch.bfloat16
        elif torch.cuda.is_available():
            # Turing GPUs (e.g. Colab T4, sm_75) lack native bf16 Tensor Cores -> use fp16
            torch_dtype = torch.float16
        else:
            torch_dtype = torch.float32
    else:
        torch_dtype = dtype_map.get(dtype_str.lower(), torch.bfloat16)
    print(f"[run_eval] Selected torch_dtype={torch_dtype}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # When merging LoRA lineage (e.g. [sft_lora, rl_lora]), merge sequentially in fp32 then cast
    # to target dtype to prevent BF16 quantization drift across chained adapters.
    load_dtype = torch.float32 if lora_paths else torch_dtype
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=load_dtype,
        device_map="auto" if not lora_paths else None,
    )
    if lora_paths:
        from peft import PeftModel

        for lp in lora_paths:
            model = PeftModel.from_pretrained(model, lp)
            model = model.merge_and_unload()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device=device, dtype=torch_dtype)
    model.eval()
    return model, tokenizer


def evaluate_direct_or_rag(
    method: str,
    items: Sequence[dict[str, Any]],
    backend: RolloutBackend,
    tokenizer: Any,
    *,
    retriever: BaseRetriever | None = None,
    rag_top_k: int = 6,
    max_doc_words: int = 100,
    max_new_tokens: int = 256,
    batch_size: int = 16,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run greedy Direct Zero-Shot or Single-Turn RAG (fixed Top-6) evaluation."""
    assert method in {"direct", "rag"}
    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for start in tqdm(range(0, len(items), batch_size), desc=f"eval:{method}"):
        batch = items[start : start + batch_size]
        prompt_ids_batch: list[list[int]] = []
        batch_retrieved_titles: list[list[str]] = []

        if method == "rag":
            assert retriever is not None
            docs_batch = retriever.batch_search([it["question"] for it in batch], top_k=rag_top_k)
            for it, docs in zip(batch, docs_batch):
                obs = format_observation_block(
                    docs,
                    max_doc_words=max_doc_words,
                    searches_used=None,
                    max_search_calls=None,
                )
                prompt_ids_batch.append(_encode_messages(tokenizer, build_rag_messages(it["question"], obs)))
                batch_retrieved_titles.append([d.title for d in docs])
        else:
            for it in batch:
                prompt_ids_batch.append(_encode_messages(tokenizer, build_direct_messages(it["question"])))
                batch_retrieved_titles.append([])

        gens = backend.generate_turn(
            prompt_ids_batch,
            max_new_tokens=max_new_tokens,
            stop_strings=["</answer>"],
            temperature=0.0,
            top_p=1.0,
            return_logprobs=False,
        )

        for it, gen, ret_titles in zip(batch, gens, batch_retrieved_titles):
            completion_text = tokenizer.decode(gen.token_ids, skip_special_tokens=False)
            extracted = extract_answer_text(completion_text)
            format_valid = extracted is not None and len(extracted) > 0
            pred_answer = extracted if extracted is not None else ""

            gt_answers = it.get("answer_aliases") or it["answer"]
            em = exact_match_score(pred_answer, gt_answers)
            f1 = f1_score(pred_answer, gt_answers)
            ev = evidence_recall_metrics(ret_titles, it.get("supporting_titles", []))

            records.append(
                {
                    "id": it["id"],
                    "dataset": it.get("dataset", ""),
                    "type": it.get("type", ""),
                    "level": it.get("level", ""),
                    "question": it["question"],
                    "ground_truth": it["answer"],
                    "supporting_titles": it.get("supporting_titles", []),
                    "method": method,
                    "final_answer": pred_answer,
                    "format_valid": format_valid,
                    "searches_used": 1 if method == "rag" else 0,
                    "search_queries": [it["question"]] if method == "rag" else [],
                    "all_retrieved_titles": ret_titles,
                    "em": em,
                    "f1": f1,
                    "evidence_hit": ev["hit"],
                    "evidence_all_covered": ev["all_covered"],
                    "evidence_recall": ev["recall"],
                    "finish_reason": "answer" if format_valid else gen.finish_reason,
                    "completion_text": completion_text,
                }
            )

    elapsed = time.perf_counter() - t0
    summary = summarize_eval_records(records, method=method, elapsed_seconds=elapsed)
    return records, summary


def evaluate_multiturn_agent(
    method: str,
    items: Sequence[dict[str, Any]],
    env: BatchSearchEnv,
    backend: RolloutBackend,
    *,
    batch_size: int = 16,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run greedy multi-turn agent evaluation (ReAct Prompt / SFT / RL) via BatchSearchEnv."""
    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for start in tqdm(range(0, len(items), batch_size), desc=f"eval:{method}"):
        batch = items[start : start + batch_size]
        states = env.run_batch(
            batch,
            backend,
            temperature=0.0,
            top_p=1.0,
            return_logprobs=False,
        )

        for it, st in zip(batch, states):
            pred = st.final_answer or ""
            gt_answers = it.get("answer_aliases") or it["answer"]
            em = exact_match_score(pred, gt_answers)
            f1 = f1_score(pred, gt_answers)
            ev = evidence_recall_metrics(st.all_retrieved_titles, it.get("supporting_titles", []))
            dup_count = sum(1 for t in st.turns if t.is_duplicate_query)

            rec = st.to_record_dict(tokenizer=env.tokenizer)
            rec.update(
                {
                    "dataset": it.get("dataset", ""),
                    "type": it.get("type", ""),
                    "level": it.get("level", ""),
                    "method": method,
                    "em": em,
                    "f1": f1,
                    "evidence_hit": ev["hit"],
                    "evidence_all_covered": ev["all_covered"],
                    "evidence_recall": ev["recall"],
                    "dup_query_count": dup_count,
                }
            )
            records.append(rec)

    elapsed = time.perf_counter() - t0
    summary = summarize_eval_records(records, method=method, elapsed_seconds=elapsed)
    return records, summary


def summarize_eval_records(
    records: Sequence[dict[str, Any]],
    *,
    method: str,
    elapsed_seconds: float = 0.0,
) -> dict[str, Any]:
    """Compute aggregate metrics table entry from per-sample evaluation records."""
    n = len(records)
    if n == 0:
        return {"method": method, "num_samples": 0}

    em = sum(r["em"] for r in records) / n
    f1 = sum(r["f1"] for r in records) / n
    avg_turns = sum(r["searches_used"] for r in records) / n
    ev_hit = sum(r["evidence_hit"] for r in records) / n
    ev_all = sum(r["evidence_all_covered"] for r in records) / n
    ev_rec = sum(r["evidence_recall"] for r in records) / n
    fmt_valid = sum(1.0 if r["format_valid"] else 0.0 for r in records) / n
    zero_search = sum(1.0 if r["searches_used"] == 0 else 0.0 for r in records) / n
    zero_search_items = [r for r in records if r["searches_used"] == 0]
    zero_search_em = (
        sum(r["em"] for r in zero_search_items) / len(zero_search_items) if zero_search_items else 0.0
    )
    total_searches = sum(r["searches_used"] for r in records)
    total_dups = sum(r.get("dup_query_count", 0) for r in records)
    dup_rate = total_dups / total_searches if total_searches > 0 else 0.0

    # Parametric memory vs live-retrieval attribution: among EM==1 predictions, how many had
    # full gold evidence retrieved (all_covered == 1.0)?
    correct_items = [r for r in records if r["em"] >= 1.0]
    grounded_em_rate = (
        sum(1.0 for r in correct_items if r.get("evidence_all_covered", 0.0) >= 1.0) / len(correct_items)
        if correct_items
        else 0.0
    )

    return {
        "method": method,
        "num_samples": n,
        "em": round(em, 4),
        "f1": round(f1, 4),
        "avg_search_turns": round(avg_turns, 3),
        "evidence_hit": round(ev_hit, 4),
        "evidence_all_covered": round(ev_all, 4),
        "evidence_recall": round(ev_rec, 4),
        "grounded_em_rate": round(grounded_em_rate, 4),
        "format_valid_rate": round(fmt_valid, 4),
        "zero_search_rate": round(zero_search, 4),
        "zero_search_em": round(zero_search_em, 4),
        "dup_search_rate": round(dup_rate, 4),
        "elapsed_seconds": round(elapsed_seconds, 2),
    }


def render_comparison_markdown(summaries: dict[str, dict[str, dict[str, Any]]]) -> str:
    """Render Markdown comparison table from `{method: {benchmark: summary_dict}}`."""
    method_order = ["direct", "rag", "react", "sft", "rl"]
    ordered_methods = [m for m in method_order if m in summaries] + [
        m for m in sorted(summaries.keys()) if m not in method_order
    ]

    lines = [
        "| Method | HotpotQA EM | HotpotQA F1 | HotpotQA EvRec | HotpotQA Turns | 2Wiki EM (OOD) | 2Wiki F1 (OOD) | 2Wiki EvRec | 2Wiki Turns | Fmt Valid |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in ordered_methods:
        hp = summaries[m].get("hotpot")
        tw = summaries[m].get("twowiki")

        def _fmt(d: dict[str, Any] | None, k: str, pct: bool = True) -> str:
            if not d:
                return "-"
            v = d.get(k)
            if v is None:
                return "-"
            return f"{v * 100:.2f}%" if pct else f"{v:.2f}"

        fmt_rates = [d["format_valid_rate"] for d in (hp, tw) if d and "format_valid_rate" in d]
        avg_fmt = f"{(sum(fmt_rates) / len(fmt_rates)) * 100:.1f}%" if fmt_rates else "-"

        lines.append(
            f"| `{m}` | {_fmt(hp, 'em')} | {_fmt(hp, 'f1')} | {_fmt(hp, 'evidence_recall')} | "
            f"{_fmt(hp, 'avg_search_turns', pct=False)} | {_fmt(tw, 'em')} | {_fmt(tw, 'f1')} | "
            f"{_fmt(tw, 'evidence_recall')} | {_fmt(tw, 'avg_search_turns', pct=False)} | {avg_fmt} |"
        )
    return "\n".join(lines) + "\n"


def aggregate_eval_dir(
    eval_dir: Path,
    *,
    hotpot_size: int | None = None,
    twowiki_size: int | None = None,
    run_tag: str | None = None,
) -> str:
    """Aggregate `summary_*.json` files filtered by benchmark size and run_tag to prevent mix-ups."""
    merged: dict[str, dict[str, dict[str, Any]]] = {}
    for p in sorted(eval_dir.glob("summary_*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        if run_tag is not None and data.get("run_tag") != run_tag:
            continue
        bench = data["benchmark"]
        num_samples = int(data.get("num_samples", 0))
        if bench == "hotpot" and hotpot_size is not None and num_samples != hotpot_size:
            continue
        if bench == "twowiki" and twowiki_size is not None and num_samples != twowiki_size:
            continue
        method = data["method"]
        merged.setdefault(method, {})[bench] = data["summary"]
    md = render_comparison_markdown(merged)
    table_name = f"comparison_table_{run_tag}.md" if run_tag else "comparison_table.md"
    (eval_dir / table_name).write_text(md, encoding="utf-8")
    (eval_dir / "comparison_table.md").write_text(md, encoding="utf-8")
    return md


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified greedy evaluation for Search-R1-Lite.")
    parser.add_argument("--eval_config", type=str, default="configs/eval.yaml")
    parser.add_argument("--data_config", type=str, default="configs/data.yaml")
    parser.add_argument("--work_dir", type=str, default=None)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["direct", "rag", "react"],
        choices=["direct", "rag", "react", "sft", "rl"],
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["hotpot", "twowiki"],
        choices=["hotpot", "twowiki", "easy"],
    )
    parser.add_argument("--hotpot_size", type=int, default=None)
    parser.add_argument("--twowiki_size", type=int, default=None)
    parser.add_argument("--retriever_mode", type=str, choices=["bm25", "hybrid"], default=None)
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--lora_path", type=str, default=None, help="Single LoRA adapter path (shorthand).")
    parser.add_argument(
        "--lora_paths",
        nargs="+",
        default=None,
        help="Ordered LoRA lineage merged sequentially in fp32 (e.g. sft_lora rl_lora).",
    )
    parser.add_argument("--run_tag", type=str, default=None, help="Tag isolating eval runs (default: retriever mode).")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--dtype", type=str, default=None, help="auto | bfloat16 | float16 | float32")
    args = parser.parse_args()

    eval_cfg = load_yaml(args.eval_config)
    data_cfg = load_yaml(args.data_config)
    dirs = resolve_work_subdirs(eval_cfg, work_dir_override=args.work_dir)
    eval_dir = ensure_dir(dirs["eval_dir"])

    model_name = args.model_name or eval_cfg["model_name"]
    batch_size = int(args.batch_size or eval_cfg["runtime"].get("batch_size", 16))
    dtype_str = str(args.dtype or eval_cfg["runtime"].get("dtype", "auto"))
    retriever_mode = args.retriever_mode or data_cfg["retriever"].get("mode", "bm25")
    run_tag = args.run_tag or retriever_mode

    hp_size = int(args.hotpot_size or eval_cfg["benchmarks"].get("hotpot_dev_size", 500))
    tw_size = int(args.twowiki_size or eval_cfg["benchmarks"].get("twowiki_dev_size", 500))
    easy_size = int(eval_cfg["benchmarks"].get("easy_eval_size", 200))

    bench_files = {
        "hotpot": dirs["splits_dir"] / f"hotpot_dev_{hp_size}.jsonl",
        "twowiki": dirs["splits_dir"] / f"2wiki_dev_{tw_size}.jsonl",
        "easy": dirs["splits_dir"] / f"hotpot_easy_eval_{easy_size}.jsonl",
    }

    needs_retriever = any(m != "direct" for m in args.methods)
    retriever = (
        _load_retriever(data_cfg, dirs["index_dir"], mode_override=args.retriever_mode)
        if needs_retriever
        else None
    )

    from search_r1.rollout.hf_backend import HFRolloutBackend

    lora_paths: list[str] = list(args.lora_paths or ([] if not args.lora_path else [args.lora_path]))
    print(f"[run_eval] Loading model={model_name} (lora_lineage={lora_paths})...")
    model, tokenizer = _load_hf_model_and_tokenizer(
        model_name, dtype_str=dtype_str, lora_paths=lora_paths
    )
    backend = HFRolloutBackend(model=model, tokenizer=tokenizer, max_batch_size=batch_size)

    obs_cfg = eval_cfg["observation"]
    rag_cfg = eval_cfg["single_turn_rag"]

    for bench in args.benchmarks:
        split_path = bench_files[bench]
        items = load_jsonl(split_path)
        print(f"\n[run_eval] Loaded benchmark `{bench}` ({len(items)} items) from {split_path}")

        for method in args.methods:
            if retriever is not None:
                retriever.reset_stats()

            if method in {"direct", "rag"}:
                records, summary = evaluate_direct_or_rag(
                    method=method,
                    items=items,
                    backend=backend,
                    tokenizer=tokenizer,
                    retriever=retriever if method == "rag" else None,
                    rag_top_k=int(rag_cfg.get("top_k", 6)),
                    max_doc_words=int(rag_cfg.get("max_doc_words", 100)),
                    max_new_tokens=int(rag_cfg.get("max_new_tokens", 256)),
                    batch_size=batch_size,
                )
            else:
                assert retriever is not None
                env = BatchSearchEnv(
                    retriever=retriever,
                    tokenizer=tokenizer,
                    config=SearchEnvConfig(
                        top_k=int(obs_cfg.get("top_k", 3)),
                        max_doc_words=int(obs_cfg.get("max_doc_words", 100)),
                        max_search_calls=int(obs_cfg.get("max_search_calls", 4)),
                        max_tokens_per_turn=int(obs_cfg.get("max_tokens_per_turn", 256)),
                        max_seq_len=int(obs_cfg.get("max_seq_len", 3584)),
                        dup_query_jaccard_threshold=float(obs_cfg.get("dup_query_jaccard_threshold", 0.85)),
                    ),
                )
                records, summary = evaluate_multiturn_agent(
                    method=method,
                    items=items,
                    env=env,
                    backend=backend,
                    batch_size=batch_size,
                )

            if retriever is not None and method != "direct":
                summary["retriever_stats"] = retriever.stats.to_dict()

            lora_suffix = f"_{Path(lora_paths[-1]).name}" if lora_paths else ""
            file_stem = f"{method}_{bench}_{len(items)}_{run_tag}{lora_suffix}"
            traj_path = eval_dir / f"trajectories_{file_stem}.jsonl"
            sum_path = eval_dir / f"summary_{file_stem}.json"
            write_jsonl(traj_path, records)
            sum_path.write_text(
                json.dumps(
                    {
                        "method": method,
                        "benchmark": bench,
                        "num_samples": len(items),
                        "run_tag": run_tag,
                        "retriever_mode": retriever_mode,
                        "model_name": model_name,
                        "lora_paths": lora_paths,
                        "summary": summary,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            print(
                f"[run_eval] {method:7s} | {bench:7s} | EM={summary['em']:.4f} | "
                f"F1={summary['f1']:.4f} | EvRec={summary['evidence_recall']:.4f} | "
                f"Turns={summary['avg_search_turns']:.2f} | Fmt={summary['format_valid_rate']:.3f}"
            )
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    md_table = aggregate_eval_dir(
        eval_dir,
        hotpot_size=hp_size,
        twowiki_size=tw_size,
        run_tag=run_tag,
    )
    print("\n================ COMPARISON TABLE ================\n")
    print(md_table)


if __name__ == "__main__":
    main()
