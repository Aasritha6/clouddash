import pytest

from knowledge_base.ingest import load_articles
from llm.client import MockLLMClient
from llm.embeddings import MockEmbeddingClient
from orchestration.orchestrator import Orchestrator
from retrieval.chunking import chunk_articles
from retrieval.hybrid_retriever import HybridRetriever


@pytest.fixture
def llm() -> MockLLMClient:
    return MockLLMClient()


@pytest.fixture(scope="session")
def retriever() -> HybridRetriever:
    articles = load_articles()
    chunks = chunk_articles(articles)
    # Session-scoped, but each test run gets its own Chroma collection
    # reset (reset_index=True, the default) on first build — deterministic
    # mock embeddings make repeated runs reproducible across a session.
    return HybridRetriever(chunks, embedding_client=MockEmbeddingClient(), llm=MockLLMClient())


@pytest.fixture
def make_orchestrator(llm, retriever):
    def _make() -> Orchestrator:
        return Orchestrator(llm, retriever)

    return _make
