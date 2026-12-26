"""Retrieval: find the parts of the internal docs that match a question.

This is simple keyword retrieval, so it runs with no extra services. A production
version would use embeddings and a vector database; the shape stays the same:
question in, the best few chunks out.
"""

import re
from dataclasses import dataclass
from pathlib import Path

DOCS_DIR = Path(__file__).parent / "docs"

STOP_WORDS = {
    "the", "and", "for", "you", "your", "are", "can", "how", "what", "who", "with",
    "not", "but", "does", "need", "get", "use", "have", "this", "that", "when", "from",
}


@dataclass(frozen=True)
class Chunk:
    source: str
    title: str
    text: str


def load_chunks(docs_dir: Path = DOCS_DIR) -> list[Chunk]:
    """Split every doc into paragraphs. Each paragraph is one chunk."""
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        lines = path.read_text(encoding="utf-8").strip().split("\n")
        title = lines[0].lstrip("# ").strip()
        body = "\n".join(lines[1:])
        for paragraph in body.split("\n\n"):
            paragraph = paragraph.strip()
            if paragraph:
                chunks.append(Chunk(source=path.name, title=title, text=paragraph))
    return chunks


def keywords(text: str) -> set[str]:
    """Lowercase words, without stop words and a plural "s", so "passwords" matches "password"."""
    words = re.findall(r"[a-z0-9-]+", text.lower())
    return {w.removesuffix("s") for w in words if len(w) > 2 and w not in STOP_WORDS}


def retrieve(question: str, chunks: list[Chunk], k: int = 2) -> list[Chunk]:
    """Return the k chunks that share the most keywords with the question."""
    question_words = keywords(question)
    scored: list[tuple[int, Chunk]] = []
    for chunk in chunks:
        score = len(question_words & keywords(chunk.title + " " + chunk.text))
        if score > 0:
            scored.append((score, chunk))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [chunk for _, chunk in scored[:k]]
