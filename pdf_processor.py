"""
pdf_processor.py
Handles PDF text extraction and splitting into chunks.
"""

import io
from typing import List
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter


class PDFProcessor:
    """Extracts text from a PDF and splits it into overlapping chunks."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_pdf(self, pdf_bytes: bytes) -> List[str]:
        """
        Full pipeline: bytes → raw text → cleaned text → chunks.

        Parameters
        ----------
        pdf_bytes : bytes
            Raw bytes of the uploaded PDF file.

        Returns
        -------
        List[str]
            List of text chunks ready for embedding.
        """
        raw_text = self._extract_text(pdf_bytes)
        if not raw_text.strip():
            raise ValueError(
                "Could not extract any text from the PDF. "
                "The file may be scanned/image-based and requires OCR."
            )
        cleaned = self._clean_text(raw_text)
        chunks = self._split_text(cleaned)
        return chunks

    def get_page_count(self, pdf_bytes: bytes) -> int:
        """Return the number of pages in the PDF."""
        reader = PdfReader(io.BytesIO(pdf_bytes))
        return len(reader.pages)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _extract_text(self, pdf_bytes: bytes) -> str:
        """Extract plain text from all pages of the PDF."""
        reader = PdfReader(io.BytesIO(pdf_bytes))
        pages_text: List[str] = []

        for page_num, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text()
                if text:
                    pages_text.append(f"[Page {page_num}]\n{text}")
            except Exception as e:
                # Skip unreadable pages silently
                pages_text.append(f"[Page {page_num} – could not extract: {e}]")

        return "\n\n".join(pages_text)

    def _clean_text(self, text: str) -> str:
        """Basic text cleaning: strip excess whitespace and blank lines."""
        lines = text.splitlines()
        cleaned_lines = []
        for line in lines:
            stripped = line.strip()
            if stripped:
                cleaned_lines.append(stripped)
        return "\n".join(cleaned_lines)

    def _split_text(self, text: str) -> List[str]:
        """Split cleaned text into overlapping chunks."""
        chunks = self.text_splitter.split_text(text)
        # Filter out chunks that are too short to be meaningful
        return [c for c in chunks if len(c.strip()) > 50]
