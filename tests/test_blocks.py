"""Tests for SemanticChunker._blocks().

The only caller is SemanticChunker._split_text(), which passes the full
document text. These cases use the same markdown shape as the corpus files.
"""

import unittest

from src.ingestion.semantic_chunker import SemanticChunker


class BlocksTests(unittest.TestCase):
    def setUp(self):
        self.chunker = SemanticChunker(chunk_size=512, overlap=50)

    def assert_real_offsets(self, text, blocks):
        for block_text, start, _is_table in blocks:
            self.assertEqual(
                text[start : start + len(block_text)],
                block_text,
                f"offset {start} does not point at {block_text!r}",
            )

    def test_normal_markdown_keeps_table_as_one_block(self):
        text = (
            "# Quarterly report\n\n"
            "Revenue grew in all three years.\n\n"
            "| Line item | FY2024 |\n"
            "| --- | --- |\n"
            "| Revenue | 145.2 |\n"
            "| Net income | 25.6 |\n\n"
            "Notes follow the table."
        )

        blocks = self.chunker._blocks(text)

        self.assertEqual(
            [is_table for _text, _start, is_table in blocks],
            [False, False, True, False],
        )
        self.assertEqual(
            blocks[2][0],
            "| Line item | FY2024 |\n"
            "| --- | --- |\n"
            "| Revenue | 145.2 |\n"
            "| Net income | 25.6 |",
        )
        self.assert_real_offsets(text, blocks)

    def test_text_without_a_table_uses_only_paragraph_blocks(self):
        text = "# Heading\n\nFirst paragraph.\n\nSecond paragraph."

        blocks = self.chunker._blocks(text)

        self.assertEqual(
            blocks,
            [
                ("# Heading", 0, False),
                ("First paragraph.", 11, False),
                ("Second paragraph.", 29, False),
            ],
        )

    def test_empty_and_missing_input_return_no_blocks(self):
        self.assertEqual(self.chunker._blocks(""), [])
        self.assertEqual(self.chunker._blocks(" \n\n\t"), [])
        self.assertEqual(self.chunker._blocks(None), [])

    def test_broken_table_is_kept_as_plain_text(self):
        text = "| Name | Value |\n| alpha | 1 |\n| beta | 2 |\n"

        blocks = self.chunker._blocks(text)

        self.assertEqual(len(blocks), 1)
        self.assertFalse(blocks[0][2])
        self.assertEqual(blocks[0][0], text.strip())
        self.assert_real_offsets(text, blocks)

    def test_prose_immediately_after_table_keeps_its_real_offset(self):
        text = (
            "| Name | Value |\n"
            "| --- | --- |\n"
            "| alpha | 1 |\n"
            "Tail without a blank line."
        )

        blocks = self.chunker._blocks(text)

        self.assertEqual([is_table for _text, _start, is_table in blocks], [True, False])
        self.assertEqual(blocks[1][0], "Tail without a blank line.")
        self.assert_real_offsets(text, blocks)


if __name__ == "__main__":
    unittest.main()
