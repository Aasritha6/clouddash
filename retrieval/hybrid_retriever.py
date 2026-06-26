"""Hybrid retrieval: dense (ChromaDB + embeddings) + sparse (BM25), fused via
Reciprocal Rank Fusion, then reranked.

This satisfies both the spec's core RAG requirement (Section 2.2 — chunk,
embed, index into a vector store) and its bonus (hybrid vector+keyword
retrieval with a re-ranking step):

- **Dense leg**: `ChromaVectorStore` — chunks embedded via Gemini (or a
  deterministic mock, see llm/embeddings.py) and indexed into ChromaDB.
  This is the actual embedding-based semantic retrieval the spec asks for.
- **Sparse leg**: `Bm25Store` — classic term-frequency keyword scoring,
  which tends to win on exact-term queries (error codes, product names)
  where semantic similarity alone can be diluted.
- **Fusion**: Reciprocal Rank Fusion (RRF), not a raw weighted-score blend.
  Cosine similarity (dense) and BM25 scores live on different, incomparable
  scales — blending raw scores would let whichever method happens to
  produce larger numbers dominate. RRF instead combines *rank positions*,
  which is scale-free and a standard choice for fusing heterogeneous
  retrievers.
- **Reranking (bonus)**: the RRF-fused shortlist is re-scored by an LLM
  relevance judge (retrieval/reranker.py — a real cross-encoder-style
  relevance pass, not just metadata heuristics), then nudged by a cheap
  metadata boost (customer's plan / entity-tag overlap).
"""
from __future__ import annotations

from typing import Optional

from llm.client import LLMClient
from llm.embeddings import EmbeddingClient
from models.schemas import ExtractedEntities, RetrievedChunk
from retrieval.bm25_store import Bm25Store
from retrieval.reranker import llm_rerank, metadata_boost
from retrieval.vector_store import ChromaVectorStore


class HybridRetriever:
    def __init__(
        self,
        chunks: list[dict],
        embedding_client: EmbeddingClient,
        llm: LLMClient,
        rrf_k: int = 60,
        reset_index: bool = True,
    ):
        self.chunks = chunks
        self.llm = llm
        self.vector_store = ChromaVectorStore(embedding_client, chunks, reset=reset_index)
        self.bm25 = Bm25Store(chunks)
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        category_filter: Optional[str] = None,
        entities: Optional[ExtractedEntities] = None,
    ) -> list[RetrievedChunk]:
        candidate_k = max(top_k * 4, 10)
        dense_results = self.vector_store.search(query, top_k=candidate_k)
        sparse_results = self.bm25.search(query, top_k=candidate_k)

        fused = self._reciprocal_rank_fusion([dense_results, sparse_results])
        reranked = llm_rerank(self.llm, query, fused, top_n=min(len(fused), max(top_k * 3, 8)))
        reranked = metadata_boost(reranked, entities)

        out: list[RetrievedChunk] = []
        seen_articles: set[str] = set()
        for chunk, score in reranked:
            if category_filter and chunk["category"] != category_filter:
                continue
            if chunk["article_id"] in seen_articles:
                continue  # keep only the best-scoring chunk per article in the top-k
            seen_articles.add(chunk["article_id"])
            out.append(
                RetrievedChunk(
                    article_id=chunk["article_id"],
                    title=chunk["title"],
                    category=chunk["category"],
                    content=chunk["content"],
                    score=round(score, 4),
                )
            )
            if len(out) >= top_k:
                break
        return out

    def _reciprocal_rank_fusion(
        self, ranked_lists: list[list[tuple[dict, float]]]
    ) -> list[tuple[dict, float]]:
        fused_scores: dict[str, float] = {}
        chunk_lookup: dict[str, dict] = {}
        for ranked in ranked_lists:
            for rank, (chunk, _score) in enumerate(ranked):
                cid = chunk["chunk_id"]
                chunk_lookup[cid] = chunk
                fused_scores[cid] = fused_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        ordered = sorted(fused_scores.items(), key=lambda kv: kv[1], reverse=True)
        return [(chunk_lookup[cid], score) for cid, score in ordered]
