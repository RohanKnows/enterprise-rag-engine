"""Split markdown documents into section-aware chunks."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def embed_text(self) -> str:
        """Text used for embedding: title and section give the model useful context."""
        return f"{self.title} - {self.section}: {self.text}"


def _split_words(text: str, max_words: int, overlap: int) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text.strip()]
    step = max_words - overlap
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words) - overlap, step)]


def chunk_markdown(doc_id: str, markdown: str, max_words: int = 120, overlap: int = 20) -> list[Chunk]:
    """Create one chunk per '## ' section, splitting long sections with word overlap."""
    if overlap >= max_words:
        raise ValueError("overlap must be smaller than max_words")
    title_match = re.search(r"^# (.+)$", markdown, flags=re.MULTILINE)
    title = title_match.group(1).strip() if title_match else doc_id
    parts = re.split(r"^## (.+)$", markdown, flags=re.MULTILINE)
    sections = [("Overview", parts[0].replace(title_match.group(0), "") if title_match else parts[0])]
    sections += [(parts[i].strip(), parts[i + 1]) for i in range(1, len(parts) - 1, 2)]

    chunks: list[Chunk] = []
    for section, body in sections:
        body = " ".join(body.split())
        if not body:
            continue
        for n, piece in enumerate(_split_words(body, max_words, overlap)):
            chunks.append(Chunk(f"{doc_id}::{section}::{n}", doc_id, title, section, piece))
    return chunks


def load_corpus(corpus_dir: str | Path, **kwargs) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(corpus_dir).glob("*.md")):
        chunks.extend(chunk_markdown(path.stem, path.read_text(encoding="utf-8"), **kwargs))
    if not chunks:
        raise FileNotFoundError(f"No markdown documents found in {corpus_dir}")
    return chunks
