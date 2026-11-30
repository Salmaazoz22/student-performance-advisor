from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
import pandas as pd

from vector.chunker import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    chunk_documents,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCS_DIR = REPO_ROOT / "data" / "documents"
DEFAULT_TOPICS_CSV = REPO_ROOT / "data" / "graph" / "topics.csv"
DEFAULT_CHROMA_DIR = REPO_ROOT / "artifacts" / "chroma_db"
DEFAULT_COLLECTION_NAME = "study_resources"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def load_topics(topics_csv: str | Path = DEFAULT_TOPICS_CSV) -> list[str]:
    csv_path = Path(topics_csv)
    if not csv_path.exists() or not csv_path.is_file():
        return []

    df = pd.read_csv(csv_path)
    if df.empty:
        return []

    col_name = "topic" if "topic" in df.columns else df.columns[0]
    seen: set[str] = set()
    topics: list[str] = []
    for raw_val in df[col_name].dropna():
        cleaned = str(raw_val).strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            topics.append(cleaned)
    return topics


def assign_topic(text: str, topics: list[str]) -> str:
    haystack = (text or "").lower()
    if not haystack:
        return "General Study Skills"

    for topic in topics:
        clean_topic = str(topic).strip()
        if not clean_topic:
            continue
        pattern = r"\b" + re.escape(clean_topic.lower()) + r"\b"
        if re.search(pattern, haystack):
            return clean_topic

    return "General Study Skills"


def build_index(
    docs_dir: str | Path = DEFAULT_DOCS_DIR,
    topics_csv: str | Path = DEFAULT_TOPICS_CSV,
    persist_dir: str | Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> int:
    chunks = chunk_documents(
        docs_dir=docs_dir,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if not chunks:
        raise ValueError(f"No chunks were produced from {docs_dir}")

    topics = load_topics(topics_csv)
    chroma_path = Path(persist_dir)
    if chroma_path.exists():
        shutil.rmtree(chroma_path)
    chroma_path.mkdir(parents=True, exist_ok=True)

    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=embedding_model
    )
    client = chromadb.PersistentClient(path=str(chroma_path))
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, str | int]] = []

    for item in chunks:
        meta = dict(item["metadata"])
        combined_text = f"{meta.get('title', '')} {item['text']}"
        meta["topic"] = assign_topic(combined_text, topics)
        ids.append(item["id"])
        documents.append(item["text"])
        metadatas.append(meta)

    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    return len(ids)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build ChromaDB vector index for study resources."
    )
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument("--topics-csv", type=Path, default=DEFAULT_TOPICS_CSV)
    parser.add_argument("--persist-dir", type=Path, default=DEFAULT_CHROMA_DIR)
    parser.add_argument(
        "--collection-name", type=str, default=DEFAULT_COLLECTION_NAME
    )
    parser.add_argument(
        "--embedding-model", type=str, default=DEFAULT_EMBEDDING_MODEL
    )
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument(
        "--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP
    )
    args = parser.parse_args()

    count = build_index(
        docs_dir=args.docs_dir,
        topics_csv=args.topics_csv,
        persist_dir=args.persist_dir,
        collection_name=args.collection_name,
        embedding_model=args.embedding_model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    print(
        f"Indexed {count} chunks into '{args.persist_dir}' (collection: '{args.collection_name}')."
    )


if __name__ == "__main__":
    main()
