"""Semantic chunking strategy (preserve boundaries, not naive splits)."""

import re
from typing import List, Dict, Any


class SemanticChunker:
    """Split documents semantically (respects sentence/section boundaries)."""
    
    def __init__(self, chunk_size: int = 1024, overlap: int = 100):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def _is_table_paragraph(self, paragraph: str) -> bool:
        """Check if a paragraph is a markdown table (has header + separator + rows)."""
        lines = paragraph.strip().split("\n")
        if not lines:
            return False
        first = lines[0].strip()
        if not first.startswith("|"):
            return False
        # Check for a separator row: | --- | - | ...
        has_separator = any(
            re.match(r"^\s*\|[\s\-:|.]+\|\s*$", line.strip())
            for line in lines[1:]
        )
        return has_separator

    def _split_table_paragraph(self, paragraph: str) -> List[str]:
        """Split a markdown table paragraph into row-respecting chunks.

        Each returned chunk starts with the header row, followed by the
        separator row, followed by as many data rows as fit within
        chunk_size.  The header row is repeated at the top of every
        continuation chunk.
        """
        lines = paragraph.strip().split("\n")
        header = lines[0]

        # Find the separator row and the data rows that follow it
        separator = None
        data_start = 1
        for i in range(1, len(lines)):
            if re.match(r"^\s*\|[\s\-:|.]+\|\s*$", lines[i].strip()):
                separator = lines[i]
                data_start = i + 1
                break

        if separator is None:
            # No explicit separator; treat first line as header and
            # everything after as data rows.
            separator = ""
            data_start = 1

        data_rows = lines[data_start:]

        # Build the base unit: header + separator
        base = header + ("\n" + separator if separator else "")

        chunks: List[str] = []
        current = base

        for row in data_rows:
            candidate = current + "\n" + row if current else row
            if len(candidate) <= self.chunk_size:
                current = candidate
                continue

            # Current piece is full — emit it and start a new one with the header
            if current:
                chunks.append(current)
            current = base + "\n" + row

        if current:
            chunks.append(current)

        return chunks

    def _split_text(self, text: str) -> List[str]:
        """Split text into chunks, keeping markdown tables together.

        A markdown table is kept intact when it fits in a single chunk.
        When a table is too long to fit, the header row is repeated at the
        top of every continuation chunk, and no row is split across chunks.
        Text without tables is cut exactly as before.
        """

        paragraphs = [paragraph.strip() for paragraph in text.split("\n\n") if paragraph.strip()]
        if not paragraphs:
            return []

        chunks: List[str] = []
        current = ""

        for paragraph in paragraphs:
            if self._is_table_paragraph(paragraph):
                # Split the table into row-respecting pieces first; each piece
                # alone fits within chunk_size, so never hard-cut a table row.
                table_pieces = self._split_table_paragraph(paragraph)
                for piece in table_pieces:
                    candidate = f"{current}\n\n{piece}" if current else piece
                    if len(candidate) <= self.chunk_size:
                        current = candidate
                        continue

                    if current:
                        chunks.append(current)
                    current = piece
            else:
                candidate = f"{current}\n\n{paragraph}" if current else paragraph
                if len(candidate) <= self.chunk_size:
                    current = candidate
                    continue

                if current:
                    chunks.append(current)
                    overlap_text = current[-self.overlap:] if self.overlap else ""
                    current = f"{overlap_text}{paragraph}" if overlap_text else paragraph
                else:
                    current = paragraph

                while len(current) > self.chunk_size:
                    chunks.append(current[: self.chunk_size])
                    overlap_text = current[
                        self.chunk_size - self.overlap : self.chunk_size
                    ] if self.overlap else ""
                    current = (
                        f"{overlap_text}{current[self.chunk_size:]}"
                        if overlap_text
                        else current[self.chunk_size:]
                    )

        if current:
            chunks.append(current)

        return chunks

    def chunk_documents(self, docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Chunk a list of documents semantically."""
        chunks = []
        for doc in docs:
            text = doc["content"]
            chunk_texts = self._split_text(text)

            for i, chunk in enumerate(chunk_texts):
                chunks.append({
                    "content": chunk,
                    "source": doc["source"],
                    "chunk_index": i,
                    "format": doc.get("format", "unknown"),
                    "metadata": doc.get("metadata", {})
                })

        return chunks
