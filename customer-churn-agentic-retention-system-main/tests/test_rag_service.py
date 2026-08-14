from types import SimpleNamespace

import pytest
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from app.services.rag_service import RagService

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@pytest.fixture(scope="module")
def rag_service(tmp_path_factory):
    docs = [
        Document(page_content="Offer an annual contract discount to month-to-month customers.",
                 metadata={"source": "test"}),
        Document(page_content="Provide a fiber technical health check to reduce churn.",
                 metadata={"source": "test"}),
    ]
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    store = FAISS.from_documents(docs, embeddings)
    path = tmp_path_factory.mktemp("vector_store")
    store.save_local(str(path))

    settings = SimpleNamespace(
        embedding_model=EMBEDDING_MODEL, vector_store_dir=path, retrieval_top_k=2
    )
    return RagService(settings)


def test_search_returns_ranked_documents_with_expected_shape(rag_service):
    results = rag_service.search("discount for month-to-month contract customers")

    assert len(results) == 2
    for result in results:
        assert set(result.keys()) == {"content", "source", "relevance_score"}
        assert 0.0 <= result["relevance_score"] <= 1.0


def test_search_respects_k_override(rag_service):
    results = rag_service.search("fiber technical support", k=1)
    assert len(results) == 1
