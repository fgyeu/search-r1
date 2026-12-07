"""Optional Hybrid RRF retriever (BM25S + bge-small-en-v1.5 + FAISS-IVF).

Lazy-imports `faiss` and `sentence_transformers` so pure-BM25 workflows incur
zero extra dependencies or GPU VRAM overhead. Activated only if M1 oracle
Recall@3 / Recall@5 gate triggers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from search_r1.retrieval.base import BaseRetriever, RetrievedDoc
from search_r1.retrieval.bm25_retriever import BM25Retriever


class HybridRRFRetriever(BaseRetriever):
    """Reciprocal Rank Fusion combining BM25Retriever and CPU FAISS-IVF dense search."""

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        faiss_index: Any,
        dense_encoder: Any,
        corpus_docs: Sequence[dict[str, Any]],
        *,
        candidate_k: int = 20,
        rrf_k: int = 60,
        lru_cache_size: int = 50_000,
    ) -> None:
        super().__init__(lru_cache_size=lru_cache_size)
        self.bm25_retriever = bm25_retriever
        self.faiss_index = faiss_index
        self.dense_encoder = dense_encoder
        self._corpus_docs = list(corpus_docs)
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

    @classmethod
    def build_dense_index(
        cls,
        corpus_docs: Sequence[dict[str, Any]],
        output_dir: str | Path,
        *,
        dense_model_name: str = "BAAI/bge-small-en-v1.5",
        batch_size: int = 256,
        nlist: int = 1024,
        nprobe: int = 16,
        device: str | None = None,
    ) -> Path:
        """Encode corpus with bge-small and build FAISS-IVFFlat (cosine/IP) index."""
        import faiss
        from sentence_transformers import SentenceTransformer

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        encoder = SentenceTransformer(dense_model_name, device=device)
        texts = [f"{d['title']}\n{d['text']}" for d in corpus_docs]
        embeddings = encoder.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True,
        ).astype(np.float32)

        num_docs, dim = embeddings.shape
        # Use FlatIP if corpus is tiny (e.g., unit test), else IVFFlat for fast CPU search
        if num_docs < max(nlist * 4, 256):
            index = faiss.IndexFlatIP(dim)
            index.add(embeddings)
            index_type = "FlatIP"
        else:
            effective_nlist = min(nlist, max(16, num_docs // 40))
            quantizer = faiss.IndexFlatIP(dim)
            index = faiss.IndexIVFFlat(quantizer, dim, effective_nlist, faiss.METRIC_INNER_PRODUCT)
            index.train(embeddings)
            index.add(embeddings)
            index.nprobe = nprobe
            index_type = f"IVFFlat(nlist={effective_nlist},nprobe={nprobe})"

        faiss.write_index(index, str(out_dir / "dense.faiss"))
        with (out_dir / "dense_config.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "dense_model_name": dense_model_name,
                    "dim": dim,
                    "num_docs": num_docs,
                    "index_type": index_type,
                    "nprobe": nprobe,
                },
                f,
                indent=2,
            )
        return out_dir

    @classmethod
    def load(
        cls,
        bm25_dir: str | Path,
        dense_dir: str | Path,
        *,
        corpus_path: str | Path | None = None,
        encoder_device: str = "cpu",
        candidate_k: int = 20,
        rrf_k: int = 60,
        lru_cache_size: int = 50_000,
    ) -> "HybridRRFRetriever":
        """Load BM25 + FAISS-IVF index; defaults query encoder to CPU (0 GB GPU VRAM)."""
        import faiss
        from sentence_transformers import SentenceTransformer

        bm25 = BM25Retriever.load(bm25_dir, corpus_path=corpus_path, mmap=True, lru_cache_size=0)
        d_dir = Path(dense_dir)
        cfg = json.loads((d_dir / "dense_config.json").read_text(encoding="utf-8"))
        index = faiss.read_index(str(d_dir / "dense.faiss"))
        if hasattr(index, "nprobe"):
            index.nprobe = int(cfg.get("nprobe", 16))
        encoder = SentenceTransformer(cfg["dense_model_name"], device=encoder_device)
        return cls(
            bm25_retriever=bm25,
            faiss_index=index,
            dense_encoder=encoder,
            corpus_docs=bm25._corpus_docs,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            lru_cache_size=lru_cache_size,
        )

    def _batch_search_uncached(self, queries: list[str], top_k: int) -> list[list[RetrievedDoc]]:
        cand_k = min(max(self.candidate_k, top_k), len(self._corpus_docs))
        bm25_batch = self.bm25_retriever._batch_search_uncached(queries, top_k=cand_k)

        # BGE query instruction prefix improves retrieval quality for short queries
        prefixed = [f"Represent this sentence for searching relevant passages: {q}" for q in queries]
        q_emb = self.dense_encoder.encode(
            prefixed,
            batch_size=min(64, len(queries)),
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        _, dense_indices = self.faiss_index.search(q_emb, cand_k)

        fused_batch: list[list[RetrievedDoc]] = []
        for bm25_docs, dense_row in zip(bm25_batch, dense_indices):
            rrf_scores: dict[int, float] = {}
            doc_lookup: dict[int, RetrievedDoc] = {}

            for rank, doc in enumerate(bm25_docs, start=1):
                rrf_scores[doc.doc_id] = rrf_scores.get(doc.doc_id, 0.0) + 1.0 / (self.rrf_k + rank)
                doc_lookup[doc.doc_id] = doc

            for rank, idx in enumerate(dense_row, start=1):
                idx_int = int(idx)
                if idx_int < 0 or idx_int >= len(self._corpus_docs):
                    continue
                meta = self._corpus_docs[idx_int]
                did = int(meta.get("doc_id", idx_int))
                rrf_scores[did] = rrf_scores.get(did, 0.0) + 1.0 / (self.rrf_k + rank)
                if did not in doc_lookup:
                    doc_lookup[did] = RetrievedDoc(
                        doc_id=did,
                        title=str(meta["title"]),
                        text=str(meta["text"]),
                        score=0.0,
                        lead_sentence=str(meta.get("lead_sentence", "")),
                    )

            ranked_ids = sorted(rrf_scores.keys(), key=lambda d: rrf_scores[d], reverse=True)[:top_k]
            fused_batch.append(
                [
                    RetrievedDoc(
                        doc_id=doc_lookup[d].doc_id,
                        title=doc_lookup[d].title,
                        text=doc_lookup[d].text,
                        score=rrf_scores[d],
                        lead_sentence=doc_lookup[d].lead_sentence,
                    )
                    for d in ranked_ids
                ]
            )
        return fused_batch
