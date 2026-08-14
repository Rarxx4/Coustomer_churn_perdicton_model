"""Phase 5: RAG ingestion pipeline. Chunks knowledge_base/*.md by section, embeds each
chunk with sentence-transformers/all-MiniLM-L6-v2, and persists a FAISS index to
vector_store/. Run once offline — the API only ever loads the persisted index.

Run standalone: python scripts/build_vector_store.py
"""
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "knowledge_base"
VECTOR_STORE_DIR = PROJECT_ROOT / "vector_store"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_documents() -> list[Document]:
    """Splits each markdown file on its '## ' section headers — each retention tactic
    is a self-contained chunk, which keeps retrieval precise without a generic
    fixed-size splitter cutting a tactic in half."""
    documents = []
    for md_path in sorted(KNOWLEDGE_BASE_DIR.glob("*.md")):
        text = md_path.read_text(encoding="utf-8")
        sections = text.split("\n## ")
        for i, section in enumerate(sections):
            section = section.strip()
            if i > 0:
                section = "## " + section
            if len(section.lstrip("# ").strip()) < 40:
                continue
            documents.append(Document(page_content=section, metadata={"source": md_path.stem}))
    return documents


def build_vector_store() -> None:
    documents = load_documents()
    print(f"Loaded {len(documents)} knowledge-base chunks from {KNOWLEDGE_BASE_DIR}")

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vector_store = FAISS.from_documents(documents, embeddings)

    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(VECTOR_STORE_DIR))
    print(f"Saved FAISS index ({len(documents)} vectors) to {VECTOR_STORE_DIR}")


if __name__ == "__main__":
    build_vector_store()
