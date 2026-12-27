"""Shared file and output helpers for the ChunkStudio exercises."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
SAMPLE_PATH = ROOT / "data" / "sample_document.txt"


def read_document() -> str:
    try:
        return SAMPLE_PATH.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"Could not read sample document at {SAMPLE_PATH}: {exc}") from exc


def write_result(name: str, result: dict[str, Any], output_path: str | None = None) -> Path:
    path = Path(output_path) if output_path else ROOT / "output" / f"{name}.json"
    if not path.is_absolute():
        path = ROOT / path
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"Could not write {path}: {exc}") from exc
    return path


def print_chunks(result: dict[str, Any]) -> None:
    for index, chunk in enumerate(result["chunks"], start=1):
        size = chunk.get("token_count", chunk.get("char_count", chunk.get("sentence_count")))
        unit = "tokens" if "token_count" in chunk else "chars" if "char_count" in chunk else "sentences"
        print(f"\n--- Chunk {index} ({size} {unit}) ---")
        print(chunk["text"])
