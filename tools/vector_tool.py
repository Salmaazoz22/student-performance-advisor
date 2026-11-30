from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils import embedding_functions

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHROMA_DIR = REPO_ROOT / "artifacts" / "chroma_db"
DEFAULT_COLLECTION_NAME = "study_resources"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_MIN_SCORE = 0.15

_EMBEDDING_FN_CACHE: dict[str, Any] = {}
_COLLECTION_CACHE: dict[tuple[str, str, str], Any] = {}


def _error_response(error_type: str, message: str) -> dict[str, Any]:
    return {
        "status": "error",
        "tool": "search_study_resources",
        "error_type": error_type,
        "message": message,
    }


def _get_cached_collection(chroma_path: Path, collection_name: str, embedding_model: str):
    cache_key = (str(chroma_path.resolve()), collection_name, embedding_model)
    if cache_key not in _COLLECTION_CACHE:
        if embedding_model not in _EMBEDDING_FN_CACHE:
            _EMBEDDING_FN_CACHE[embedding_model] = (
                embedding_functions.SentenceTransformerEmbeddingFunction(
                    model_name=embedding_model
                )
            )
        embedding_fn = _EMBEDDING_FN_CACHE[embedding_model]
        client = chromadb.PersistentClient(path=str(chroma_path))
        _COLLECTION_CACHE[cache_key] = client.get_collection(
            name=collection_name,
            embedding_function=embedding_fn,
        )
    return _COLLECTION_CACHE[cache_key]


def search_study_resources(
    query: str,
    top_k: int = 3,
    persist_dir: str | Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    min_score: float = DEFAULT_MIN_SCORE,
) -> dict[str, Any]:
    if not isinstance(query, str) or not query.strip():
        return _error_response("invalid_input", "query must not be empty")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        return _error_response("invalid_input", "top_k must be a positive integer")

    try:
        chroma_path = Path(persist_dir)
        if not chroma_path.exists():
            return _error_response(
                "index_not_found",
                f"Vector index directory not found at '{chroma_path}'. Run 'python -m vector.build_index' first.",
            )

        collection = _get_cached_collection(chroma_path, collection_name, embedding_model)

        total_docs = collection.count()
        if total_docs == 0:
            return {"status": "success", "tool": "search_study_resources", "results": []}

        raw = collection.query(
            query_texts=[query.strip()],
            n_results=min(top_k, total_docs),
            include=["documents", "metadatas", "distances"],
        )

        docs_list = (raw.get("documents") or [[]])[0]
        metas_list = (raw.get("metadatas") or [[]])[0]
        dists_list = (raw.get("distances") or [[]])[0]

        results: list[dict[str, Any]] = []
        for doc_text, meta, dist in zip(docs_list, metas_list, dists_list):
            if doc_text is None or dist is None:
                continue
            score = round(max(0.0, min(1.0, 1.0 - float(dist))), 4)
            if score < min_score:
                continue
            source_name = str(meta.get("source", "unknown")) if isinstance(meta, dict) else "unknown"
            results.append({"text": doc_text, "source": source_name, "score": score})

        return {"status": "success", "tool": "search_study_resources", "results": results}

    except Exception as exc:
        return _error_response("runtime_error", f"Failed to search study resources: {exc}")
