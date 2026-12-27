"""Markdown-heading-aware paragraph chunking."""

from __future__ import annotations

import argparse
import re
from typing import Any

from chunking_utils import print_chunks, read_document, write_result

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def parse_sections(text: str) -> list[tuple[str, list[str], int, int]]:
    sections: list[tuple[str, list[str], int, int]] = []
    current_path: list[str] = []
    current_heading = ""
    current_start = 0
    body: list[tuple[str, int, int]] = []
    offset = 0

    def save_section(end_offset: int) -> None:
        if current_heading:
            sections.append(
                (
                    current_heading,
                    [text[start:end].strip() for _, start, end in body if text[start:end].strip()],
                    current_start,
                    end_offset,
                )
            )

    heading_positions: list[tuple[int, int, str, int]] = []
    for line in text.splitlines(keepends=True):
        match = HEADING.match(line.rstrip("\r\n"))
        if match:
            heading_positions.append((offset, offset + len(line), match.group(2), len(match.group(1))))
        offset += len(line)

    if not heading_positions:
        return [("", [paragraph.strip() for paragraph in re.split(r"\n\s*\n", text) if paragraph.strip()], 0, len(text))]

    for index, (line_start, line_end, title, level) in enumerate(heading_positions):
        if current_heading:
            save_section(line_start)
        current_path = current_path[: level - 1] + [title]
        current_heading = " > ".join(current_path)
        current_start = line_start
        section_end = heading_positions[index + 1][0] if index + 1 < len(heading_positions) else len(text)
        section_text_start = line_end
        section_text = text[section_text_start:section_end]
        body = []
        cursor = section_text_start
        for part in re.finditer(r"\S(?:.*?\S)?(?=\n\s*\n|\s*\Z)", section_text, re.DOTALL):
            start = section_text_start + part.start()
            end = section_text_start + part.end()
            body.append((part.group(0), start, end))
            cursor = end
        save_section(section_end)
        current_heading = ""
        current_path = current_path[: level]

    return sections


def chunk_document(text: str, max_chars: int) -> dict[str, Any]:
    if max_chars < 1:
        raise ValueError("max_chars must be greater than zero")

    chunks: list[dict[str, Any]] = []
    for heading_path, paragraphs, section_start, _ in parse_sections(text):
        section_body_start = section_start
        if heading_path:
            line_end = text.find("\n", section_start)
            section_body_start = len(text) if line_end < 0 else line_end + 1

        pending: list[str] = []
        pending_start: int | None = None
        cursor = section_body_start
        for paragraph in paragraphs:
            paragraph_start = text.find(paragraph, cursor)
            if paragraph_start < 0:
                paragraph_start = cursor
            paragraph_end = paragraph_start + len(paragraph)
            candidate = "\n\n".join(pending + [paragraph])
            if pending and len(candidate) > max_chars:
                chunk_text = "\n\n".join(pending)
                start = pending_start if pending_start is not None else paragraph_start
                chunks.append(
                    {
                        "text": chunk_text,
                        "start_char": start,
                        "end_char": start + len(chunk_text),
                        "char_count": len(chunk_text),
                        "heading_path": heading_path,
                    }
                )
                pending = []
                pending_start = None
            if not pending:
                pending_start = paragraph_start
            pending.append(paragraph)
            cursor = paragraph_end

        if pending:
            chunk_text = "\n\n".join(pending)
            start = pending_start if pending_start is not None else section_body_start
            chunks.append(
                {
                    "text": chunk_text,
                    "start_char": start,
                    "end_char": start + len(chunk_text),
                    "char_count": len(chunk_text),
                    "heading_path": heading_path,
                }
            )

    return {
        "strategy": "structure",
        "parameters": {"max_chars": max_chars},
        "document_chars": len(text),
        "chunks": chunks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-chars", type=int, default=600, help="maximum merged paragraph size")
    parser.add_argument("--output", help="optional JSON output path")
    args = parser.parse_args()

    result = chunk_document(read_document(), args.max_chars)
    path = write_result("structure", result, args.output)
    print_chunks(result)
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
