"""Thin wrapper around a persisted FAISS index (Phase 5: Production RAG).

The index itself is built offline by scripts/build_vector_store.py and loaded here
once at API startup — never rebuilt per-request.
"""
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from app.config import Settings


class RagService:
    def __init__(self, settings: Settings):
        self._settings = settings
        self.embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
        self.vector_store = FAISS.load_local(
            str(settings.vector_store_dir),
            self.embeddings,
            allow_dangerous_deserialization=True,
        )

    def search(self, query: str, k: int | None = None) -> list[dict]:
        k = k or self._settings.retrieval_top_k
        results = self.vector_store.similarity_search_with_score(query, k=k)
        output = []
        for doc, distance in results:
            relevance_score = 1.0 / (1.0 + float(distance))
            output.append({
                "content": doc.page_content,
                "source": doc.metadata.get("source", "knowledge_base"),
                "relevance_score": relevance_score,
            })
        return output
