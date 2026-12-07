# Search-R1-Lite

Lightweight single-GPU **Agentic RL (Search-R1)** project for multi-hop retrieval QA built on `Qwen/Qwen2.5-3B-Instruct`, evaluated on in-domain **HotpotQA** and out-of-domain **2WikiMultihopQA**.

## Architecture Highlights
- **Zero-Drift Token-ID Trajectory Engine**: Physical stop truncation (`</search>`, `</answer>`, `<information>`) with incremental token-ID concatenation (`TrajectoryBuilder`) shared identically across SFT, RL, and Eval — zero string re-tokenization, exact `loss_mask = 0` on prompts and `<information>` observations, and exact `search_span_mask` for localized step credit.
- **Strictly Disjoint Splits & Fixed In-Corpus KB**: Deduplicated ~250k–300k-paragraph Wikipedia KB from HotpotQA + 2Wiki contexts (retaining all hard distractors; controlled relative gains across all 5 methods on identical KB, distinct from 21M full-Wikipedia Search-R1). Programmatic pairwise disjointness assertions isolate Test (`dev_500/1000`), Validation/Checkpoint selection (`mini_val_100`), Retriever Gate (`oracle_gate_300`), Easy Over-Search Eval (`easy_eval_200`), SFT synthesis pool, and RL training pool.
- **High-Throughput Local Retrieval**: Title + lead-sentence boosted `bm25s` (`mmap`, 0 GB GPU VRAM) with turn-boundary batch search, intra-step query dedup, and 50k LRU cache; `Recall@3 / @5 / @20` gate on disjoint `oracle_gate_300` decides whether to activate optional `bge-small-en-v1.5 + FAISS-IVF` Hybrid RRF.
- **Single-GPU A100 40GB RL Design (M2/M3)**:
  - Hand-written PyTorch PPO/DAPO loop with LoRA (`r=32, alpha=64`), Chunked Log-Softmax (`chunk=256`), dual `RolloutBackend` (Colocated vLLM Sleep Mode + auto-fallback to HF raw-logit dynamic active-set batching), and zero-VRAM exact `pi_ref = pi_SFT` via `disable_adapter()` on fp32-merged `base_sft`.
  - **Active DAPO Clip-Higher + Decoupled TIS**: `batch_prompts=12, G=6` (72 rollouts) split into `3` mini-batches × `2` PPO epochs (`6` updates/rollout) so `r_t(theta)` moves genuinely off `1.0`; detached `w_t^TIS` (cap `2.0`) sits strictly outside `min(rA, clip(r)A)` alongside standalone K3 KL (`beta=0.005`).
  - **Asymmetric Zero-Variance & Annealed `<search>`-Span Credit**: All-correct groups are always masked (preventing over-search penalties); all-wrong groups with evidence contrast retain only annealed (`0.25 -> 0.05`) unit-std `<search>`-span step shaping normalized against pre-mask batch statistics.
- **Fair & Attribution-Aware Evaluation**: Matching 1-shot prompts across all 5 methods, pure greedy argmax (`top_k=None, repetition_penalty=1.0`), `Single-Turn RAG Top-6` aligned to expected 2-hop budget (~2 turns × Top-3), sequential fp32 dual-LoRA lineage (`[sft_lora, rl_lora]`), `grounded_em_rate`, Gold-Doc Ablation causal probe, paired bootstrap 95% CIs, `Pass@1 vs Pass@4`, `easy_eval_200` over-search calibration, and 3-way error taxonomy.

## Milestones
- [x] **M1**: Project scaffold, strictly disjoint splits + leakage audit, `bm25s` (+ optional Hybrid) retriever & disjoint `Recall@3/@5/@20` gate, Token-ID `TrajectoryBuilder` + `BatchSearchEnv`, raw-logit/true-greedy `HFRolloutBackend`, unified eval CLI, Colab L4 notebook, 17 CPU unit tests.
- [ ] **M2**: 7B-synthesized micro Cold-Start SFT (~450 traces, 12% strictly evidence-covered 1-turn mix), L4 7k offline difficulty filtering (standalone vLLM), vLLM/HF dual-backend RL trainer + Chunked Log-Softmax + 10-step L4 smoke test.
- [ ] **M3**: Single 3–4h A100 40GB core RL run (~150 rollout iters / 900 updates) with guardrails & 5 TB Drive persistence.
- [ ] **M4**: Full L4 evaluation (5 methods × ID/OOD + paired bootstrap CI), Gold-Doc causal ablation, `Pass@1 vs Pass@4`, `easy_eval_200` over-search calibration, 3-way error taxonomy & paired case export.
