"""M2 — Three chunking strategies with a shared interface.

All three expose the same signature: chunk(text: str) -> list[str].
The CHUNKERS dict lets indexer.py pick one by name.

Strategies
----------
1. fixed    — 500-token windows, no overlap (baseline, intentionally dumb)
2. recursive — paragraph -> sentence -> word splits, 100-token overlap
3. semantic  — split where embedding similarity drops (needs OpenAI key)
"""
from __future__ import annotations

from typing import Callable

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_TOKENS = 500
OVERLAP_TOKENS = 100
ENCODING_NAME = "cl100k_base"  # what text-embedding-3-small uses

_ENCODER = tiktoken.get_encoding(ENCODING_NAME)


def chunk_fixed(text: str) -> list[str]:
    """Split into 500-token windows with no overlap. Baseline."""
    token_ids = _ENCODER.encode(text)
    chunks: list[str] = []
    for start in range(0, len(token_ids), CHUNK_TOKENS):
        window = token_ids[start : start + CHUNK_TOKENS]
        chunks.append(_ENCODER.decode(window))
    return chunks


def chunk_recursive(text: str) -> list[str]:
    """RecursiveCharacterTextSplitter — paragraph/sentence/word aware, with overlap."""
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=ENCODING_NAME,
        chunk_size=CHUNK_TOKENS,
        chunk_overlap=OVERLAP_TOKENS,
    )
    return splitter.split_text(text)


def chunk_semantic(text: str) -> list[str]:
    """SemanticChunker — split where embedding similarity between sentences drops."""
    # Lazy imports: this path needs an OpenAI key, so don't crash module-load
    # for callers that only use fixed/recursive.
    from langchain_experimental.text_splitter import SemanticChunker
    from langchain_openai import OpenAIEmbeddings

    splitter = SemanticChunker(
        embeddings=OpenAIEmbeddings(model="text-embedding-3-small"),
        breakpoint_threshold_type="percentile",
    )
    return splitter.split_text(text)


CHUNKERS: dict[str, Callable[[str], list[str]]] = {
    "fixed": chunk_fixed,
    "recursive": chunk_recursive,
    "semantic": chunk_semantic,
}


if __name__ == "__main__":
    # Smoke test: chunk one essay three ways, print counts.
    from pathlib import Path

    sample = next(Path("data/raw").glob("*.txt"))
    text = sample.read_text(encoding="utf-8")
    print(f"Sample essay: {sample.name} ({len(text)} chars)")
    for name, fn in CHUNKERS.items():
        if name == "semantic":
            print(f"  {name:10s}: (skipped in smoke test — costs API calls)")
            continue
        chunks = fn(text)
        sizes = [len(_ENCODER.encode(c)) for c in chunks]
        print(f"  {name:10s}: {len(chunks)} chunks, sizes {min(sizes)}-{max(sizes)} tokens")
