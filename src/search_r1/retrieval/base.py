"""Retrieval interfaces, shared batch deduplication, and bounded LRU cache."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass, field


@dataclass(frozen=True)
class RetrievedDoc:
    """Single retrieved Wikipedia paragraph."""

    doc_id: int
    title: str
    text: str
    score: float
    lead_sentence: str = ""


@dataclass
class RetrieverStats:
    """Runtime telemetry for batch deduplication, LRU caching, and latency."""

    total_queries: int = 0
    cache_hits: int = 0
    intra_batch_dedup_hits: int = 0
    backend_queries: int = 0
    backend_calls: int = 0
    total_backend_seconds: float = 0.0

    @property
    def cache_hit_rate(self) -> float:
        return self.cache_hits / self.total_queries if self.total_queries else 0.0

    @property
    def avg_ms_per_backend_call(self) -> float:
        return (self.total_backend_seconds * 1000.0 / self.backend_calls) if self.backend_calls else 0.0

    def to_dict(self) -> dict[str, float | int]:
        return {
            "total_queries": self.total_queries,
            "cache_hits": self.cache_hits,
            "intra_batch_dedup_hits": self.intra_batch_dedup_hits,
            "backend_queries": self.backend_queries,
            "backend_calls": self.backend_calls,
            "cache_hit_rate": round(self.cache_hit_rate, 4),
            "total_backend_seconds": round(self.total_backend_seconds, 4),
            "avg_ms_per_backend_call": round(self.avg_ms_per_backend_call, 2),
        }


def normalize_query_key(query: str) -> str:
    """Canonical key for exact cache & intra-batch deduplication."""
    return " ".join(query.strip().lower().split())


class BaseRetriever(ABC):
    """Abstract retriever with built-in intra-batch deduplication and bounded LRU cache."""

    def __init__(self, lru_cache_size: int = 50_000) -> None:
        self.lru_cache_size = max(0, int(lru_cache_size))
        self._cache: OrderedDict[tuple[str, int], list[RetrievedDoc]] = OrderedDict()
        self.stats = RetrieverStats()

    def clear_cache(self) -> None:
        self._cache.clear()

    def reset_stats(self) -> None:
        self.stats = RetrieverStats()

    def _cache_get(self, key: tuple[str, int]) -> list[RetrievedDoc] | None:
        if self.lru_cache_size <= 0:
            return None
        val = self._cache.get(key)
        if val is not None:
            self._cache.move_to_end(key)
        return val

    def _cache_put(self, key: tuple[str, int], docs: list[RetrievedDoc]) -> None:
        if self.lru_cache_size <= 0:
            return
        self._cache[key] = docs
        self._cache.move_to_end(key)
        while len(self._cache) > self.lru_cache_size:
            self._cache.popitem(last=False)

    @abstractmethod
    def _batch_search_uncached(self, queries: list[str], top_k: int) -> list[list[RetrievedDoc]]:
        """Execute backend retrieval on a deduplicated list of non-empty queries."""

    def batch_search(self, queries: list[str], top_k: int = 3) -> list[list[RetrievedDoc]]:
        """Retrieve top_k documents per query using LRU cache + intra-batch deduplication."""
        if not queries:
            return []

        results: list[list[RetrievedDoc] | None] = [None] * len(queries)
        miss_keys: list[str] = []
        miss_raw_queries: list[str] = []
        miss_positions: dict[str, list[int]] = {}

        for idx, q in enumerate(queries):
            self.stats.total_queries += 1
            norm_q = normalize_query_key(q)
            if not norm_q:
                results[idx] = []
                continue

            cache_key = (norm_q, top_k)
            cached = self._cache_get(cache_key)
            if cached is not None:
                self.stats.cache_hits += 1
                results[idx] = list(cached)
                continue

            if norm_q in miss_positions:
                self.stats.intra_batch_dedup_hits += 1
                miss_positions[norm_q].append(idx)
            else:
                miss_keys.append(norm_q)
                miss_raw_queries.append(q.strip())
                miss_positions[norm_q] = [idx]

        if miss_raw_queries:
            t0 = time.perf_counter()
            fetched_batch = self._batch_search_uncached(miss_raw_queries, top_k=top_k)
            elapsed = time.perf_counter() - t0
            self.stats.backend_calls += 1
            self.stats.backend_queries += len(miss_raw_queries)
            self.stats.total_backend_seconds += elapsed

            if len(fetched_batch) != len(miss_keys):
                raise RuntimeError(
                    f"Backend returned {len(fetched_batch)} results for {len(miss_keys)} queries."
                )

            for norm_q, docs in zip(miss_keys, fetched_batch):
                self._cache_put((norm_q, top_k), docs)
                for pos in miss_positions[norm_q]:
                    results[pos] = list(docs)

        return [r if r is not None else [] for r in results]

    def search(self, query: str, top_k: int = 3) -> list[RetrievedDoc]:
        """Convenience single-query wrapper."""
        return self.batch_search([query], top_k=top_k)[0]
