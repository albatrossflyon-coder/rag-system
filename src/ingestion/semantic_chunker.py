"""Semantic chunking strategy (preserve boundaries, not naive splits)."""

from typing import List, Dict, Any, Tuple
import re


_TABLE_SEPARATOR_RE = re.compile(
    r"^\s*\|?\s*:?-{1,}:?\s*(?:\|\s*:?-{1,}:?\s*)+\|?\s*$"
)


class SemanticChunker:
    """Split documents semantically (respects sentence/section boundaries)."""

    def __init__(self, chunk_size: int = 1024, overlap: int = 100):
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        # overlap >= chunk_size would make the splitting loop in _split_text
        # keep the same length for ever, so it is refused here instead.
        if not 0 <= overlap < chunk_size:
            raise ValueError(
                f"overlap must satisfy 0 <= overlap < chunk_size, "
                f"got overlap={overlap} and chunk_size={chunk_size}"
            )
        self.chunk_size = chunk_size
        self.overlap = overlap

    def _extract_headings(self, text: str) -> List[Dict[str, Any]]:
        """Extract markdown headings with their positions from text.

        Returns list of dicts with 'level', 'text', 'position' keys.
        Position is the character index where the heading starts.
        """
        headings = []
        # Match ATX headings. The space after the hashes is optional so
        # '#Heading' is captured, and trailing closing hashes are stripped.
        for match in re.finditer(r'^(#{1,3})(?!#)[ \t]*(.+?)[ \t]*$', text, re.MULTILINE):
            hashes = match.group(1)
            heading_text = match.group(2).strip()
            heading_text = re.sub(r'\s*#+\s*$', '', heading_text).strip()
            if not heading_text:
                continue
            headings.append({
                'level': len(hashes),
                'text': heading_text,
                'position': match.start()
            })
        return headings

    def _table_spans(self, text: str) -> List[Tuple[int, int]]:
        """Return character spans of complete markdown tables.

        A table starts at a header line followed by a separator row and keeps
        every following non-blank line that still contains a pipe. Treating the
        whole table as one block is what keeps rows from being cut in half.
        """
        lines: List[Tuple[int, int, str]] = []
        offset = 0
        if not text:
            return []
        for line in text.splitlines(keepends=True):
            content = line.rstrip("\r\n")
            lines.append((offset, offset + len(content), content))
            offset += len(line)

        spans: List[Tuple[int, int]] = []
        index = 0
        while index < len(lines) - 1:
            header = lines[index][2]
            separator = lines[index + 1][2]
            if "|" not in header or not _TABLE_SEPARATOR_RE.match(separator):
                index += 1
                continue

            start = lines[index][0]
            end_index = index + 2
            while end_index < len(lines):
                row = lines[end_index][2]
                if not row.strip() or "|" not in row:
                    break
                end_index += 1
            spans.append((start, lines[end_index - 1][1]))
            index = end_index
        return spans

    @staticmethod
    def _paragraph_blocks(text: str, start: int, end: int) -> List[Tuple[str, int, bool]]:
        """Split a plain-text region into stripped paragraphs with real offsets."""
        blocks: List[Tuple[str, int, bool]] = []
        position = start
        while position < end:
            separator = re.search(r"\r?\n[ \t]*\r?\n", text[position:end])
            raw_end = position + separator.start() if separator is not None else end
            raw = text[position:raw_end]
            stripped = raw.strip()
            if stripped:
                leading = len(raw) - len(raw.lstrip())
                blocks.append((stripped, position + leading, False))
            if separator is None:
                break
            position += separator.end()
        return blocks

    def _blocks(self, text: str) -> List[Tuple[str, int, bool]]:
        """Split text into paragraphs while keeping each markdown table whole."""
        if text is None:
            return []
        blocks: List[Tuple[str, int, bool]] = []
        cursor = 0
        for start, end in self._table_spans(text):
            blocks.extend(self._paragraph_blocks(text, cursor, start))
            raw = text[start:end]
            stripped = raw.strip()
            if stripped:
                leading = len(raw) - len(raw.lstrip())
                blocks.append((stripped, start + leading, True))
            cursor = end
        blocks.extend(self._paragraph_blocks(text, cursor, len(text)))
        return blocks

    def _split_table(self, table: str, start: int) -> List[Tuple[str, int]]:
        """Split an oversized table by rows, repeating its header in each piece."""
        if table is None:
            return []
        lines = table.splitlines()
        if not lines:
            return []

        header_size = 2 if len(lines) > 1 and _TABLE_SEPARATOR_RE.match(lines[1]) else 1
        header = lines[:header_size]
        rows = lines[header_size:]
        if not rows:
            return [(table, start)]

        line_offsets: List[int] = []
        position = start
        for line in table.splitlines(keepends=True):
            line_offsets.append(position)
            position += len(line)

        header_text = "\n".join(header)
        # Characters of a row that still fit under the repeated header. When
        # the header alone leaves no room, the old row-by-row behaviour is kept.
        row_space = self.chunk_size - len(header_text) - 1

        pieces: List[Tuple[str, int]] = []
        current = list(header)
        current_start = start
        row_index = header_size
        for row in rows:
            candidate = "\n".join(current + [row])
            if len(current) > len(header) and len(candidate) > self.chunk_size:
                pieces.append(("\n".join(current), current_start))
                current = list(header)
                current_start = line_offsets[row_index]

            if (
                len(current) == len(header)
                and row_space > 0
                and len(header_text) + 1 + len(row) > self.chunk_size
            ):
                # Header plus this single row is over the limit: cut the row
                # into parts that fit, repeating the header on each piece.
                offset = line_offsets[row_index]
                remaining = row
                while remaining:
                    part = remaining[:row_space]
                    remaining = remaining[len(part):]
                    pieces.append((f"{header_text}\n{part}", offset))
                    offset += len(part)
                current = list(header)
                row_index += 1
                current_start = (
                    line_offsets[row_index]
                    if row_index < len(line_offsets)
                    else offset
                )
                continue

            current.append(row)
            row_index += 1
        if len(current) > len(header):
            pieces.append(("\n".join(current), current_start))
        return pieces

    def _split_text(self, text: str) -> List[Tuple[str, int]]:
        """Split text into chunks, carrying the real start offset of each chunk.

        Returns a list of (chunk_text, start_offset) tuples where start_offset
        is the character index in the original text where the chunk begins.
        Markdown tables are kept whole; an oversized table is split only at row
        boundaries and repeats its header in every piece.
        """
        blocks = self._blocks(text)
        if not blocks:
            return []

        chunks: List[Tuple[str, int]] = []
        current = ""
        current_start = 0
        current_has_table = False

        for block_text, block_start, is_table in blocks:
            if is_table:
                candidate = f"{current}\n\n{block_text}" if current else block_text
                if len(candidate) <= self.chunk_size:
                    if not current:
                        current_start = block_start
                    current = candidate
                    current_has_table = True
                    continue

                if current:
                    chunks.append((current, current_start))
                    current = ""
                    current_has_table = False

                if len(block_text) <= self.chunk_size:
                    current = block_text
                    current_start = block_start
                    current_has_table = True
                else:
                    chunks.extend(self._split_table(block_text, block_start))
                continue

            candidate = f"{current}\n\n{block_text}" if current else block_text
            candidate_start = current_start if current else block_start

            if len(candidate) <= self.chunk_size:
                current = candidate
                current_start = candidate_start
                continue

            if current:
                chunks.append((current, current_start))
                overlap_text = "" if current_has_table else (current[-self.overlap:] if self.overlap else "")
                if overlap_text:
                    prev_len = len(current)
                    current = f"{overlap_text}{block_text}"
                    current_start = current_start + prev_len - len(overlap_text)
                else:
                    current = block_text
                    current_start = block_start
            else:
                current = block_text
                current_start = block_start
            current_has_table = False

            while len(current) > self.chunk_size:
                # Find the best position to cut: sentence end > last space > raw count
                limit = min(self.chunk_size, len(current) - 1)  # leave at least 1 char
                window = current[:limit]
                cut_pos = None

                # 1. Last sentence end (. ! ?) inside the limit, followed by a
                #    space or sitting at the end of the window.
                for index in range(len(window) - 1, -1, -1):
                    if window[index] in ".!?" and (
                        index + 1 == len(window)
                        or window[index + 1].isspace()
                    ):
                        # Check if the word before the period is an abbreviation
                        # (e.g., Dr., Mr., Ms., Mrs., Prof.) - these should not trigger a split
                        start_of_word = index
                        while start_of_word > 0 and window[start_of_word - 1].isalpha():
                            start_of_word -= 1
                        word_before_period = window[start_of_word:index].strip()
                        word_no_dot = word_before_period.rstrip(".").lower()
                        ABBREVIATIONS = {
                            "dr", "mr", "mrs", "ms", "prof", "sr", "jr", "st",
                            "ave", "blvd", "deg", "gov", "hon", "hr", "intl",
                            "liq", "mag", "min", "mon", "neg", "pos", "sec",
                            "vol", "est", "rep", "sen", "govt",
                        }
                        if word_no_dot in ABBREVIATIONS:
                            continue  # don't split at this abbreviation
                        cut_pos = index + 1
                        break

                if cut_pos is None:
                    # 2. Last space inside the limit.
                    last_space = window.rfind(" ")
                    if last_space >= 0:
                        cut_pos = last_space + 1
                    else:
                        # 3. Raw character count.
                        cut_pos = self.chunk_size

                # The loop must always move forward.
                if cut_pos <= 0:
                    cut_pos = 1
                if cut_pos > len(current):
                    cut_pos = len(current)

                chunks.append((current[:cut_pos], current_start))
                overlap_text = current[cut_pos - self.overlap : cut_pos] if self.overlap and cut_pos > self.overlap else ""
                if overlap_text:
                    current = f"{overlap_text}{current[cut_pos:]}"
                    current_start = current_start + cut_pos - len(overlap_text)
                else:
                    current = current[cut_pos:]
                    current_start = current_start + cut_pos

        if current:
            chunks.append((current, current_start))

        return chunks

    def _find_nearest_heading(self, all_headings: List[Dict[str, Any]], chunk_start_pos: int) -> str:
        """Find the nearest heading to a given position in the document.

        The nearest heading is the most recent heading that appears
        before the given position (heading position <= chunk_start_pos).
        Among qualifying headings, we prefer the one with the highest position.

        If no heading is found, return None.
        """
        nearest = None
        nearest_pos = -1

        for heading in all_headings or []:
            pos = heading.get('position')
            text = heading.get('text')
            if pos is None or text is None:
                continue
            if pos <= chunk_start_pos:
                if pos > nearest_pos:
                    nearest = text
                    nearest_pos = pos

        return nearest

    def chunk_documents(self, docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Chunk a list of documents semantically.

        Each chunk will include:
        - content: the chunk text
        - source: the source document
        - chunk_index: index of the chunk within the document
        - format: the document format
        - metadata: document metadata
        - heading: the nearest heading (optional, may be absent in old data)
        - page_number: page number if known (optional, may be absent in old data)
        """
        chunks = []
        for doc in docs:
            text = doc["content"]

            # Extract headings from the full document text
            all_headings = self._extract_headings(text)

            # Get chunk texts together with their real start offsets
            chunk_texts = self._split_text(text)

            # For each chunk, find the nearest heading
            for i, (chunk, chunk_start_pos) in enumerate(chunk_texts):
                # Find the nearest heading for this chunk's real position
                nearest_heading = self._find_nearest_heading(all_headings, chunk_start_pos)

                # Carry a page number only when the document already has one.
                # It may be top-level or part of the document metadata.
                page_number = doc.get("page_number")
                if page_number is None:
                    page_number = (doc.get("metadata") or {}).get("page_number")

                chunks.append({
                    "content": chunk,
                    "source": doc["source"],
                    "chunk_index": i,
                    "format": doc.get("format", "unknown"),
                    "metadata": doc.get("metadata", {}),
                    "heading": nearest_heading,
                    "page_number": page_number
                })

        return chunks
