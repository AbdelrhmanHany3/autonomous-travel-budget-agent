"""RAG retrieval tool exposed to the LangChain agent."""

import os
from pathlib import Path
from typing import Optional

from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.tools import tool

ROOT_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = Path(os.getenv("RAG_DB_DIR", str(ROOT_DIR / "rag" / "chroma_db")))
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 4
HF_HUB_OFFLINE=1
_vectordb: Optional[Chroma] = None


def _get_db() -> Chroma:
    global _vectordb
    if _vectordb is None:
        if not CHROMA_DIR.exists():
            raise FileNotFoundError(
                "ChromaDB folder not found. Run 'python -m rag.build_rag' first."
            )
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        _vectordb = Chroma(
            persist_directory=str(CHROMA_DIR),
            embedding_function=embeddings,
        )
    return _vectordb


@tool
def search_travel_knowledge_base(query: str, destination_filter: str = "") -> str:
    """Search local travel policy documents for visa, baggage, transit, and safety rules.

    Returns top-k=4 matching chunks with exact [Source: <document_name>, Chunk <id>] tags.
    """
    if not query.strip():
        return "Error: search query cannot be empty."

    db = _get_db()
    results = db.similarity_search(query, k=TOP_K)

    if destination_filter.strip():
        needle = destination_filter.strip().lower()
        filtered = [
            doc for doc in results
            if needle in doc.metadata.get("document_name", "").lower()
            or needle in doc.page_content.lower()
        ]
        if filtered:
            results = filtered

    if not results:
        return "No matching travel policy documents found in the local knowledge base."

    formatted = []
    for doc in results:
        doc_name = doc.metadata.get("document_name", "unknown")
        chunk_id = doc.metadata.get("chunk_id", 0)
        formatted.append(f"[Source: {doc_name}, Chunk {chunk_id}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)
