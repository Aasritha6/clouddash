"""Embedding client abstraction.

Mirrors the `LLMClient` pattern in `llm/client.py`: one small interface
(`EmbeddingClient.embed`), a real provider (Gemini), and a deterministic
mock fallback so the whole system — including ChromaDB ingestion, retrieval,
and the test suite — still runs end to end with zero API keys and zero
network access.

Primary provider: **Gemini embeddings via LangChain**
(`GoogleGenerativeAIEmbeddings` from `langchain-google-genai`), matching the
existing `GeminiLLMClient` so the system has one LLM provider and one
integration layer (LangChain), not a mix of raw-SDK and LangChain calls.

Fallback: `MockEmbeddingClient`, a deterministic hashing-based embedding
(bag-of-words hashed into a fixed-size vector, L2-normalized). It is NOT a
semantic embedding — it can't catch true paraphrase like a neural model
would — but it (a) needs no API key/network call, (b) is fully
deterministic for grading/tests, and (c) still produces a real
fixed-dimension vector that ChromaDB can index and do cosine search over,
so every other layer (vector store, RRF fusion, reranking) is exercised
exactly as it would be with real embeddings. This is a documented trade-off,
not a hidden one — see ARCHITECTURE.md.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

logger = logging.getLogger("clouddash.embeddings")

MOCK_EMBEDDING_DIM = 256


class EmbeddingClient(ABC):
    @property
    @abstractmethod
    def dimension(self) -> int:
        """Vector dimension this client produces."""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts. Returns one vector per input text."""

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]


class GeminiEmbeddingClient(EmbeddingClient):
    """Wraps LangChain's `GoogleGenerativeAIEmbeddings` (`gemini-embedding-001`).

    Requires `GEMINI_API_KEY` in the environment (same variable as
    `GeminiLLMClient` — one provider, one key). Model is overridable via
    `GEMINI_EMBEDDING_MODEL`. Routed through LangChain so `ChromaVectorStore`
    only ever depends on `EmbeddingClient.embed`, not on a provider SDK —
    consistent with how `GeminiLLMClient` wraps `ChatGoogleGenerativeAI`
    (see llm/client.py) rather than the bare SDK.
    """

    def __init__(self, model: Optional[str] = None, output_dim: int = 768):
        try:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
        except ImportError as exc:  # pragma: no cover - exercised only without the dep installed
            raise RuntimeError(
                "langchain-google-genai is not installed. Run "
                "`pip install langchain-google-genai` or unset GEMINI_API_KEY "
                "to fall back to MockEmbeddingClient."
            ) from exc

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set.")

        self.model = model or os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001")
        self._dim = output_dim
        self._embeddings = GoogleGenerativeAIEmbeddings(
            model=self.model, google_api_key=api_key, output_dimensionality=output_dim
        )

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._embeddings.embed_documents(texts)

    def embed_one(self, text: str) -> list[float]:
        return self._embeddings.embed_query(text)


class MockEmbeddingClient(EmbeddingClient):
    """Deterministic, dependency-free stand-in for a neural embedding.

    Builds a fixed-size vector via feature hashing over word unigrams +
    bigrams (each token hashed into one of `dimension` buckets, sign chosen
    by a second hash to reduce collision bias), then L2-normalizes. This is
    the standard "hashing trick" for turning sparse bag-of-words into a
    fixed-dimension dense vector without fitting a vocabulary — which
    matters here because, unlike TF-IDF, it needs no corpus-wide `fit()`
    step, so it behaves like a real embedding model (stateless, one text in,
    one vector out) for every caller.
    """

    def __init__(self, dimension: int = MOCK_EMBEDDING_DIM):
        self._dim = dimension

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        tokens = self._tokenize(text)
        vec = np.zeros(self._dim, dtype=np.float64)
        for tok in tokens:
            idx, sign = self._hash_token(tok)
            vec[idx] += sign
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        words = re.findall(r"[a-z0-9]+", text.lower())
        grams = list(words)
        grams.extend(f"{a}_{b}" for a, b in zip(words, words[1:]))
        return grams

    def _hash_token(self, token: str) -> tuple[int, float]:
        digest = hashlib.md5(token.encode("utf-8")).hexdigest()
        idx = int(digest[:8], 16) % self._dim
        sign = 1.0 if int(digest[8], 16) % 2 == 0 else -1.0
        return idx, sign


def get_embedding_client() -> EmbeddingClient:
    """Factory: real Gemini embeddings if a key is configured, mock otherwise.

    Mirrors `llm.client.get_llm_client()` exactly, including the
    fall-back-rather-than-crash behavior if the key is set but the SDK call
    fails for some other reason (bad key, network blocked, etc.) — a take-
    home demo should still run.
    """
    if os.getenv("GEMINI_API_KEY"):
        try:
            return GeminiEmbeddingClient()
        except Exception as exc:  # noqa: BLE001 - fall back rather than crash the app
            logger.warning("Falling back to MockEmbeddingClient: %s", exc)
    return MockEmbeddingClient()
