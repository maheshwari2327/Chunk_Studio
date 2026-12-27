"""Fixed-size token-window chunking using the MiniLM tokenizer."""

from __future__ import annotations

import argparse
from typing import Any

from chunking_utils import print_chunks, read_document, write_result

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def chunk_document(text: str, chunk_size: int, overlap: int) -> dict[str, Any]:
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install the project requirements before running this exercise.") from exc

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    if not tokenizer.is_fast:
        raise RuntimeError(f"{MODEL_NAME} must provide a fast tokenizer with offset mappings.")
    tokenizer.backend_tokenizer.no_truncation()
    encoded = tokenizer.backend_tokenizer.encode(text, add_special_tokens=False)
    offsets = [[int(start), int(end)] for start, end in encoded.offsets]
    token_ids = encoded.ids
    chunks: list[dict[str, Any]] = []
    step = chunk_size - overlap

    for first in range(0, len(token_ids), step):
        last = min(first + chunk_size, len(token_ids))
        start_char = offsets[first][0]
        end_char = offsets[last - 1][1]
        chunks.append(
            {
                "text": text[start_char:end_char],
                "start_char": start_char,
                "end_char": end_char,
                "start_token": first,
                "end_token": last,
                "token_count": last - first,
            }
        )

    return {
        "strategy": "fixed-size",
        "model": MODEL_NAME,
        "parameters": {"chunk_size": chunk_size, "overlap": overlap},
        "document_chars": len(text),
        "document_tokens": len(token_ids),
        "token_offsets": offsets,
        "chunks": chunks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk-size", type=int, default=100, help="maximum tokens per chunk")
    parser.add_argument("--overlap", type=int, default=20, help="tokens repeated between windows")
    parser.add_argument("--output", help="optional JSON output path")
    args = parser.parse_args()

    result = chunk_document(read_document(), args.chunk_size, args.overlap)
    path = write_result("fixed_size", result, args.output)
    print_chunks(result)
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
