"""Builds the local ChromaDB vector store from the 12 travel documents.

Design choices documented in the proposal:
- chunk_size = 500 characters, chunk_overlap = 80 characters
- embedding model = all-MiniLM-L6-v2 (local, fast, 384-dim, free)
- vector store = ChromaDB local persistent directory
- retriever k = 4 chunks per query
"""

import os
import re
import shutil
from pathlib import Path
from typing import List

from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT_DIR / "rag" / "documents"
CHROMA_DIR = Path(os.getenv("RAG_DB_DIR", str(ROOT_DIR / "rag" / "chroma_db")))

CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def clean_text(raw: str) -> str:
    """Normalize extra whitespace while keeping readable paragraphs."""
    text = raw.replace("\r\n", "\n").strip()
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def load_and_chunk_documents() -> List[Document]:
    """Load all .md files from rag/documents and split them into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    all_chunks: List[Document] = []

    for doc_path in sorted(DOCS_DIR.glob("*.md")):
        cleaned = clean_text(doc_path.read_text(encoding="utf-8"))
        pieces = splitter.split_text(cleaned)
        for idx, piece in enumerate(pieces):
            all_chunks.append(
                Document(
                    page_content=piece,
                    metadata={
                        "document_name": doc_path.name,
                        "chunk_id": idx,
                    },
                )
            )
    return all_chunks


def build_vector_store() -> Chroma:
    """Embed chunks locally and save them inside a fresh ChromaDB directory."""
    chunks = load_and_chunk_documents()
    print(f"Loaded and split {len(chunks)} chunks from {DOCS_DIR}")

    # Remove any previous index to avoid duplicate chunks on re-runs.
    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
    )
    print(f"Saved ChromaDB vector store to {CHROMA_DIR}")
    return vectordb


if __name__ == "__main__":
    build_vector_store()
