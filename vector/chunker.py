from __future__ import annotations

from pathlib import Path
from typing import Any

from pypdf import PdfReader

DEFAULT_CHUNK_SIZE = 650
DEFAULT_CHUNK_OVERLAP = 100
EXCLUDED_FILENAMES = {"sources.md"}


def _extract_markdown_title(text: str, fallback_stem: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            if title:
                return title
    return fallback_stem.replace("_", " ").strip().title() or fallback_stem


def _read_document_text(file_path: Path) -> str:
    suffix = file_path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return file_path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages)
    return ""


def _chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: list[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(start + chunk_size, length)
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= length:
            break
        step = max(1, chunk_size - chunk_overlap)
        start += step

    return chunks


def chunk_documents(
    docs_dir: str | Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    excluded_filenames: set[str] | None = None,
) -> list[dict[str, Any]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    base_dir = Path(docs_dir)
    if not base_dir.exists() or not base_dir.is_dir():
        raise FileNotFoundError(f"Documents directory not found: {base_dir}")

    excluded = {
        name.lower()
        for name in (
            excluded_filenames
            if excluded_filenames is not None
            else EXCLUDED_FILENAMES
        )
    }
    records: list[dict[str, Any]] = []

    for file_path in sorted(base_dir.iterdir()):
        if not file_path.is_file():
            continue
        if file_path.name.lower() in excluded:
            continue
        if file_path.suffix.lower() not in {".md", ".txt", ".pdf"}:
            continue

        raw_text = _read_document_text(file_path)
        title = _extract_markdown_title(raw_text, file_path.stem)
        pieces = _chunk_text(
            raw_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )

        for idx, piece in enumerate(pieces):
            records.append(
                {
                    "id": f"{file_path.stem}__chunk_{idx}",
                    "text": piece,
                    "metadata": {
                        "source": file_path.name,
                        "title": title,
                        "chunk_index": idx,
                    },
                }
            )

    return records
