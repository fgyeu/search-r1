"""Title + lead-sentence boosted BM25S retriever (0 GB GPU VRAM, mmap-backed)."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any, Sequence

import bm25s

from search_r1.retrieval.base import BaseRetriever, RetrievedDoc


def format_index_document(
    title: str,
    text: str,
    lead_sentence: str = "",
    *,
    title_boost_repeat: int = 2,
    include_lead_sentence_boost: bool = True,
) -> str:
    """Build weighted text representation for BM25 indexing."""
    parts: list[str] = []
    clean_title = title.strip()
    if clean_title and title_boost_repeat > 0:
        parts.extend([clean_title] * title_boost_repeat)
    if include_lead_sentence_boost and lead_sentence.strip():
        parts.append(lead_sentence.strip())
    parts.append(text.strip())
    return "\n".join(parts)


class BM25Retriever(BaseRetriever):
    """Fast CPU sparse retriever built on bm25s with mmap loading and LRU caching."""

    def __init__(
        self,
        retriever: bm25s.BM25,
        corpus_docs: Sequence[dict[str, Any]],
        *,
        stopwords: str = "en",
        lru_cache_size: int = 50_000,
    ) -> None:
        super().__init__(lru_cache_size=lru_cache_size)
        self._retriever = retriever
        self._corpus_docs = list(corpus_docs)
        self._stopwords = stopwords

    @property
    def corpus_size(self) -> int:
        return len(self._corpus_docs)

    @classmethod
    def build_from_docs(
        cls,
        corpus_docs: Sequence[dict[str, Any]],
        *,
        method: str = "lucene",
        k1: float = 1.5,
        b: float = 0.75,
        title_boost_repeat: int = 2,
        include_lead_sentence_boost: bool = True,
        stopwords: str = "en",
        lru_cache_size: int = 50_000,
        show_progress: bool = True,
    ) -> "BM25Retriever":
        """Build an in-memory BM25S index from a list of corpus doc dictionaries."""
        if not corpus_docs:
            raise ValueError("Cannot build BM25Retriever from an empty corpus.")

        indexed_texts = [
            format_index_document(
                title=str(d.get("title", "")),
                text=str(d.get("text", "")),
                lead_sentence=str(d.get("lead_sentence", "")),
                title_boost_repeat=title_boost_repeat,
                include_lead_sentence_boost=include_lead_sentence_boost,
            )
            for d in corpus_docs
        ]

        corpus_tokens = bm25s.tokenize(
            indexed_texts,
            stopwords=stopwords,
            show_progress=show_progress,
        )
        del indexed_texts
        gc.collect()
        retriever = bm25s.BM25(method=method, k1=k1, b=b)
        retriever.index(corpus_tokens, show_progress=show_progress)
        del corpus_tokens
        gc.collect()
        return cls(
            retriever=retriever,
            corpus_docs=corpus_docs,
            stopwords=stopwords,
            lru_cache_size=lru_cache_size,
        )

    def save(self, index_dir: str | Path, save_corpus: bool = True) -> Path:
        """Persist BM25S sparse index and optional corpus metadata."""
        out_dir = Path(index_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        # Save index without duplicating full corpus inside bm25s json; store clean jsonl once.
        self._retriever.save(str(out_dir))
        if save_corpus:
            meta_path = out_dir / "corpus_meta.jsonl"
            with meta_path.open("w", encoding="utf-8") as f:
                for doc in self._corpus_docs:
                    f.write(
                        json.dumps(
                            {
                                "doc_id": int(doc["doc_id"]),
                                "title": doc["title"],
                                "lead_sentence": doc.get("lead_sentence", ""),
                                "text": doc["text"],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
        with (out_dir / "bm25_config.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "corpus_size": len(self._corpus_docs),
                    "stopwords": self._stopwords,
                },
                f,
                indent=2,
            )
        return out_dir

    @classmethod
    def load(
        cls,
        index_dir: str | Path,
        *,
        corpus_path: str | Path | None = None,
        mmap: bool = True,
        lru_cache_size: int = 50_000,
    ) -> "BM25Retriever":
        """Load persisted BM25S index (mmap-backed by default) and corpus metadata."""
        in_dir = Path(index_dir)
        cfg_path = in_dir / "bm25_config.json"
        stopwords = "en"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            stopwords = cfg.get("stopwords", "en")

        meta_path = Path(corpus_path) if corpus_path else (in_dir / "corpus_meta.jsonl")
        if not meta_path.exists():
            raise FileNotFoundError(f"Corpus metadata not found at {meta_path}")

        corpus_docs: list[dict[str, Any]] = []
        with meta_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    corpus_docs.append(json.loads(line))

        retriever = bm25s.BM25.load(str(in_dir), load_corpus=False, mmap=mmap)
        return cls(
            retriever=retriever,
            corpus_docs=corpus_docs,
            stopwords=stopwords,
            lru_cache_size=lru_cache_size,
        )

    def _batch_search_uncached(self, queries: list[str], top_k: int) -> list[list[RetrievedDoc]]:
        k = min(max(1, int(top_k)), len(self._corpus_docs))
        query_tokens = bm25s.tokenize(
            queries,
            stopwords=self._stopwords,
            show_progress=False,
        )
        results_idx, results_scores = self._retriever.retrieve(
            query_tokens,
            k=k,
            show_progress=False,
        )

        batch_docs: list[list[RetrievedDoc]] = []
        for row_idx, row_scores in zip(results_idx, results_scores):
            docs: list[RetrievedDoc] = []
            for doc_pos, score in zip(row_idx, row_scores):
                idx_int = int(doc_pos)
                if idx_int < 0 or idx_int >= len(self._corpus_docs):
                    continue
                meta = self._corpus_docs[idx_int]
                docs.append(
                    RetrievedDoc(
                        doc_id=int(meta.get("doc_id", idx_int)),
                        title=str(meta["title"]),
                        text=str(meta["text"]),
                        score=float(score),
                        lead_sentence=str(meta.get("lead_sentence", "")),
                    )
                )
            batch_docs.append(docs)
        return batch_docs
