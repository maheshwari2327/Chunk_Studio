"""Sentence-embedding chunking based on adjacent cosine similarity."""

from __future__ import annotations

import argparse
import re
from typing import Any

from chunking_utils import print_chunks, read_document, write_result

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SENTENCE_PATTERN = re.compile(r".+?(?:[.!?](?=\s|$)|$)", re.DOTALL)


def split_sentences(text: str) -> list[dict[str, Any]]:
    sentences: list[dict[str, Any]] = []
    for match in SENTENCE_PATTERN.finditer(text):
        raw = match.group(0)
        leading = len(raw) - len(raw.lstrip())
        sentence = raw.strip()
        if sentence:
            start = match.start() + leading
            sentences.append({"text": sentence, "start_char": start, "end_char": start + len(sentence)})
    return sentences


def percentile(values: list[float], percentile_value: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * percentile_value / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def chunk_document(text: str, threshold: float | None = None) -> dict[str, Any]:
    if threshold is not None and not -1 <= threshold <= 1:
        raise ValueError("threshold must be between -1 and 1")
    sentences = split_sentences(text)
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Install the project requirements before running this exercise.") from exc

    model = SentenceTransformer(MODEL_NAME)
    if sentences:
        vectors = model.encode(
            [sentence["text"] for sentence in sentences],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        similarities = [
            float(vectors[index] @ vectors[index + 1])
            for index in range(len(vectors) - 1)
        ]
    else:
        similarities = []

    selected_threshold = percentile(similarities, 20) if threshold is None else threshold
    boundaries = [index for index, score in enumerate(similarities) if score < selected_threshold]
    chunks: list[dict[str, Any]] = []
    first_sentence = 0
    for boundary in boundaries + [len(sentences) - 1]:
        if first_sentence >= len(sentences):
            break
        last_sentence = boundary
        selected = sentences[first_sentence : last_sentence + 1]
        start = selected[0]["start_char"]
        end = selected[-1]["end_char"]
        chunk_text = text[start:end]
        chunks.append(
            {
                "text": chunk_text,
                "start_char": start,
                "end_char": end,
                "char_count": len(chunk_text),
                "start_sentence": first_sentence,
                "end_sentence": last_sentence + 1,
                "sentence_count": len(selected),
            }
        )
        first_sentence = last_sentence + 1

    return {
        "strategy": "semantic",
        "model": MODEL_NAME,
        "parameters": {"threshold": selected_threshold, "threshold_percentile": 20 if threshold is None else None},
        "document_chars": len(text),
        "sentences": sentences,
        "similarities": similarities,
        "boundaries": boundaries,
        "chunks": chunks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, help="cosine-similarity cutoff (default: 20th percentile)")
    parser.add_argument("--output", help="optional JSON output path")
    args = parser.parse_args()

    result = chunk_document(read_document(), args.threshold)
    path = write_result("semantic", result, args.output)
    print_chunks(result)
    print(f"\nThreshold: {result['parameters']['threshold']:.6f}")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
