import unittest
from unittest.mock import patch

from fixed_size import chunk_document as fixed_chunks
from recursive_chunking import chunk_document as recursive_chunks
from semantic_chunking import chunk_document as semantic_chunks
from structure_chunking import chunk_document as structure_chunks


class FakeTokenizer:
    is_fast = True
    backend_tokenizer = None

    def __init__(self):
        self.backend_tokenizer = self
        self.truncation_disabled = False

    def no_truncation(self):
        self.truncation_disabled = True

    def encode(self, text, add_special_tokens=False):
        if not self.truncation_disabled:
            raise AssertionError("The tokenizer's configured truncation must be disabled.")

        class Encoding:
            ids = [11, 12, 13, 14]
            offsets = [(0, 5), (6, 10), (11, 16), (17, 22)]

        return Encoding()


class ChunkingTests(unittest.TestCase):
    def test_fixed_windows_use_token_offsets_and_configured_overlap(self):
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=FakeTokenizer()):
            result = fixed_chunks("alpha beta gamma delta", chunk_size=3, overlap=1)

        self.assertEqual([chunk["text"] for chunk in result["chunks"]], ["alpha beta gamma", "gamma delta"])
        self.assertEqual(
            [(chunk["start_token"], chunk["end_token"]) for chunk in result["chunks"]],
            [(0, 3), (2, 4)],
        )

    def test_structure_chunks_keep_heading_paths_separate(self):
        text = "# Manual\n\nintro paragraph.\n\n## A\n\none.\n\ntwo.\n\n## B\n\nother paragraph.\n"
        result = structure_chunks(text, max_chars=9)

        self.assertEqual([chunk["heading_path"] for chunk in result["chunks"]], ["Manual", "Manual > A", "Manual > A", "Manual > B"])
        self.assertEqual([chunk["text"] for chunk in result["chunks"]], ["intro paragraph.", "one.", "two.", "other paragraph."])

    def test_recursive_result_matches_langchain_splitter(self):
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        text = "First paragraph has several words.\n\nSecond paragraph also has several words."
        result = recursive_chunks(text, chunk_size=24, overlap=6)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=24,
            chunk_overlap=6,
            add_start_index=True,
        )

        self.assertEqual([chunk["text"] for chunk in result["chunks"]], splitter.split_text(text))

    def test_semantic_threshold_is_validated_before_loading_model(self):
        with self.assertRaisesRegex(ValueError, "between -1 and 1"):
            semantic_chunks("A sentence.", threshold=1.1)


if __name__ == "__main__":
    unittest.main()
