"""Generate the standalone visualizer with fresh Python results and source."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from chunking_utils import ROOT, read_document, write_result
from fixed_size import chunk_document as fixed_chunks
from recursive_chunking import chunk_document as recursive_chunks
from semantic_chunking import chunk_document as semantic_chunks
from structure_chunking import chunk_document as structure_chunks

TEMPLATE_PATH = ROOT / "chunking_template.html"
OUTPUT_PATH = ROOT / "chunking.html"
SOURCE_FILES = (
    "fixed_size.py",
    "recursive_chunking.py",
    "structure_chunking.py",
    "semantic_chunking.py",
)


def embedded_json(value: Any) -> str:
    return (
        json.dumps(value, ensure_ascii=True, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def build() -> Path:
    document = read_document()
    results = {
        "document": document,
        "fixed_size": fixed_chunks(document, 100, 20),
        "recursive": recursive_chunks(document, 500, 80),
        "structure": structure_chunks(document, 600),
        "semantic": semantic_chunks(document),
    }
    for name, result in (
        ("fixed_size", results["fixed_size"]),
        ("recursive", results["recursive"]),
        ("structure", results["structure"]),
        ("semantic", results["semantic"]),
    ):
        write_result(name, result)

    try:
        template = TEMPLATE_PATH.read_text(encoding="utf-8")
        sources = {
            name: (ROOT / name).read_text(encoding="utf-8")
            for name in SOURCE_FILES
        }
    except OSError as exc:
        raise RuntimeError(f"Could not read HTML template or source: {exc}") from exc

    html = template.replace("__EMBEDDED_DATA__", embedded_json(results))
    html = html.replace("__SOURCE_DATA__", embedded_json(sources))
    if "__EMBEDDED_DATA__" in html or "__SOURCE_DATA__" in html:
        raise RuntimeError("HTML template contains an unfilled embed placeholder.")
    try:
        OUTPUT_PATH.write_text(html, encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"Could not write standalone page at {OUTPUT_PATH}: {exc}") from exc
    return OUTPUT_PATH


def main() -> None:
    path = build()
    print(f"Built standalone visualizer: {path}")


if __name__ == "__main__":
    main()
