"""LangChain recursive character splitting."""

from __future__ import annotations

import argparse
from typing import Any

from chunking_utils import print_chunks, read_document, write_result


def chunk_document(text: str, chunk_size: int, overlap: int) -> dict[str, Any]:
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError as exc:
        raise RuntimeError("Install the project requirements before running this exercise.") from exc

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        add_start_index=True,
    )
    documents = splitter.create_documents([text])
    chunks: list[dict[str, Any]] = []
    for document in documents:
        start = document.metadata["start_index"]
        chunk_text = document.page_content
        chunks.append(
            {
                "text": chunk_text,
                "start_char": start,
                "end_char": start + len(chunk_text),
                "char_count": len(chunk_text),
            }
        )
    return {
        "strategy": "recursive",
        "parameters": {"chunk_size": chunk_size, "overlap": overlap},
        "document_chars": len(text),
        "chunks": chunks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk-size", type=int, default=500, help="maximum characters per chunk")
    parser.add_argument("--overlap", type=int, default=80, help="target character overlap")
    parser.add_argument("--output", help="optional JSON output path")
    args = parser.parse_args()

    result = chunk_document(read_document(), args.chunk_size, args.overlap)
    path = write_result("recursive", result, args.output)
    print_chunks(result)
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
