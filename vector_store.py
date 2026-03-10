"""
vector_store.py
Handles embedding generation and FAISS vector store operations.
"""

import os
from typing import List
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


class VectorStore:
    """
    Wraps a FAISS vector store with HuggingFace embeddings.

    Usage
    -----
    vs = VectorStore()
    vs.create_vector_store(chunks)       # build from text chunks
    retriever = vs.get_retriever()       # pass to RAGPipeline
    vs.save("./my_index")                # optional persistence
    vs.load("./my_index")                # reload a saved index
    """

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2", top_k: int = 4):
        self.model = model
        self.top_k = top_k

        # HuggingFace embedding model (free)
        self._embeddings = HuggingFaceEmbeddings(
            model_name=model
        )

        self._store: FAISS | None = None

    # ------------------------------------------------------------------
    # Build / Load
    # ------------------------------------------------------------------

    def create_vector_store(self, chunks: List[str]) -> None:
        """
        Convert text chunks into embeddings and store them in FAISS.
        """

        if not chunks:
            raise ValueError("Cannot create a vector store from an empty chunk list.")

        documents = [
            Document(page_content=chunk, metadata={"chunk_id": i})
            for i, chunk in enumerate(chunks)
        ]

        self._store = FAISS.from_documents(documents, self._embeddings)

    def save(self, path: str) -> None:
        """Persist the FAISS index to disk."""

        if self._store is None:
            raise RuntimeError("No vector store to save. Call create_vector_store() first.")

        os.makedirs(path, exist_ok=True)
        self._store.save_local(path)

    def load(self, path: str) -> None:
        """Load a previously saved FAISS index from disk."""

        self._store = FAISS.load_local(
            path,
            self._embeddings,
            allow_dangerous_deserialization=True,
        )

    # ------------------------------------------------------------------
    # Retrieval helpers
    # ------------------------------------------------------------------

    def get_retriever(self):
        """Return a LangChain retriever for the stored index."""

        if self._store is None:
            raise RuntimeError("No vector store available. Process a PDF first.")

        return self._store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.top_k},
        )

    def similarity_search(self, query: str) -> List[Document]:
        """Direct similarity search (useful for debugging)."""

        if self._store is None:
            raise RuntimeError("No vector store available.")

        return self._store.similarity_search(query, k=self.top_k)

    def similarity_search_with_score(self, query: str):
        """Return (Document, score) pairs for inspection."""

        if self._store is None:
            raise RuntimeError("No vector store available.")

        return self._store.similarity_search_with_score(query, k=self.top_k)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_ready(self) -> bool:
        return self._store is not None

    @property
    def document_count(self) -> int:
        if self._store is None:
            return 0
        return self._store.index.ntotal