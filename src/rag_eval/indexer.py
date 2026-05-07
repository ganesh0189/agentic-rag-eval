"""M3 — Build + cache FAISS indexes, one per chunking strategy.

Reads essays from data/raw/, chunks them with each strategy, embeds chunks
with OpenAI text-embedding-3-small, and saves FAISS indexes to data/indexes/{strategy}/.
Re-runs are cheap: existing indexes are loaded, not rebuilt.

Run: uv run python -m rag_eval.indexer
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from rag_eval.chunkers import CHUNKERS

load_dotenv()

RAW_DIR = Path("data/raw")
INDEX_DIR = Path("data/indexes")
EMBEDDING_MODEL = "text-embedding-3-small"


def _iter_essays() -> Iterable[tuple[str, str]]:
    """Yield (slug, text) for every scraped essay."""
    for path in sorted(RAW_DIR.glob("*.txt")):
        yield path.stem, path.read_text(encoding="utf-8")


def _build_documents(strategy: str) -> list[Document]:
    """Chunk every essay with the named strategy; attach slug + chunk index as metadata."""
    chunk_fn = CHUNKERS[strategy]
    docs: list[Document] = []
    for slug, text in _iter_essays():
        for i, chunk in enumerate(chunk_fn(text)):
            docs.append(
                Document(page_content=chunk, metadata={"essay": slug, "chunk_index": i})
            )
    return docs


def _embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=EMBEDDING_MODEL)


def build_index(strategy: str, force: bool = False) -> FAISS:
    """Build (or load) the FAISS index for a chunking strategy."""
    if strategy not in CHUNKERS:
        raise ValueError(f"Unknown strategy {strategy!r}; expected one of {list(CHUNKERS)}")

    path = INDEX_DIR / strategy
    embeddings = _embeddings()

    if path.exists() and not force:
        print(f"[{strategy}] cache hit — loading {path}")
        return FAISS.load_local(
            str(path), embeddings, allow_dangerous_deserialization=True
        )

    print(f"[{strategy}] chunking {sum(1 for _ in _iter_essays())} essays...")
    docs = _build_documents(strategy)
    print(f"[{strategy}] embedding {len(docs)} chunks with {EMBEDDING_MODEL}...")
    store = FAISS.from_documents(docs, embeddings)

    path.parent.mkdir(parents=True, exist_ok=True)
    store.save_local(str(path))
    print(f"[{strategy}] saved -> {path}")
    return store


def load_index(strategy: str) -> FAISS:
    """Load a previously-built index (convenience wrapper)."""
    return build_index(strategy, force=False)


if __name__ == "__main__":
    for name in CHUNKERS:
        store = build_index(name)
        print(f"[{name}] index has {store.index.ntotal} vectors\n")
