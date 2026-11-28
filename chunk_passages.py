#!/usr/bin/env python3
"""Chunk markdown book chapters into passages suitable for LLM training."""

import json
import re
from pathlib import Path
from collections import Counter

CHAPTERS_DIR = Path("./chapters")
OUTPUT_FILE = Path("./passages.jsonl")

MIN_WORDS = 250      # Minimum before we consider flushing at MAX_WORDS
TARGET_WORDS = 450    # Target size so chunks stay well-proportioned
MAX_WORDS = 800       # Hard cap even mid-accumulation


def strip_frontmatter(text: str) -> str:
    """Remove optional YAML frontmatter at the top of a Markdown file."""
    return re.sub(r"\A---\s*\n.*?\n---\s*\n", "", text, flags=re.DOTALL)


def clean_markdown(text: str) -> str:
    """Normalize Markdown artifacts while keeping readable prose and paragraph breaks."""
    # Remove image tags and HTML comments
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", text)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    # Convert [link text](url) -> link text
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Strip bold/italic/inline-code wrappers while keeping inner text
    text = re.sub(r"(\*\*|__)(.*?)\1", r"\2", text)
    text = re.sub(r"(\*|_)(.*?)\1", r"\2", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    # Collapse 3+ newlines into a clean double newline
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_into_chapters(md_text: str, default_title: str) -> list[dict]:
    """Split a file into top-level chapter sections (H1 headings only).

    Within each chapter we keep all text including H2/H3 headings so
    paragraph packing can freely cross sub-heading boundaries.
    """
    chapters = []
    current_chapter = default_title
    buffer = []

    for line in md_text.splitlines():
        h1 = re.match(r"^#\s+(.+)$", line)

        if h1:
            if buffer:
                chapters.append({
                    "chapter": current_chapter,
                    "body": "\n".join(buffer).strip(),
                })
                buffer = []
        else:
            buffer.append(line)

    if buffer:
        chapters.append({
            "chapter": default_title,
            "body": "\n".join(buffer).strip(),
        })

    return [c for c in chapters if c["body"]]


def pack_paragraphs(chapter: dict) -> list[dict]:
    """Pack all paragraphs in a chapter into chunk-sized groups.

    Does NOT split on H2/H3 headings — treats them just like any
    other line so that accumulation crosses section boundaries.
    """
    # Split on blank-line gaps to get paragraph units
    paragraphs = [
        clean_markdown(p)
        for p in re.split(r"\n\s*\n", chapter["body"])
        if clean_markdown(p)
    ]

    chunks: list[str] = []
    current_paras: list[str] = []
    current_words = 0

    for para in paragraphs:
        para_words = len(para.split())

        # Force-flush: adding this paragraph would exceed MAX_WORDS
        if current_words > 0 and (current_words + para_words > MAX_WORDS):
            if current_words >= MIN_WORDS:
                chunks.append("\n\n".join(current_paras))
                current_paras = [para]
                current_words = para_words
            else:
                current_paras.append(para)
                current_words += para_words
            continue

        current_paras.append(para)
        current_words += para_words

        # Flush cleanly once we reach TARGET_WORDS
        if current_words >= TARGET_WORDS:
            chunks.append("\n\n".join(current_paras))
            current_paras = []
            current_words = 0

    # Handle trailing content
    if current_paras:
        tail = "\n\n".join(current_paras)
        if chunks and current_words < MIN_WORDS:
            merged = chunks[-1] + "\n\n" + tail
            if len(merged.split()) <= MAX_WORDS + 100:
                chunks[-1] = merged
            else:
                chunks.append(tail)
        else:
            chunks.append(tail)

    return [
        {
            "chapter": chapter["chapter"],
            "section": "",
            "word_count": len(c.split()),
            "text": c,
        }
        for c in chunks
    ]


def main():
    md_files = sorted(CHAPTERS_DIR.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No .md files found in {CHAPTERS_DIR.resolve()}")

    all_passages = []
    passage_id = 1

    for path in md_files:
        raw = strip_frontmatter(path.read_text(encoding="utf-8"))
        chapters = split_into_chapters(raw, default_title=path.stem)

        for chap in chapters:
            for chunk in pack_paragraphs(chap):
                if chunk["word_count"] < 60:
                    continue
                all_passages.append({
                    "id": passage_id,
                    "source_file": path.name,
                    "chapter": chunk["chapter"],
                    "section": chunk["section"],
                    "word_count": chunk["word_count"],
                    "text": chunk["text"],
                })
                passage_id += 1

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        for row in all_passages:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    word_counts = [p["word_count"] for p in all_passages]
    print(f"Processed {len(md_files)} chapter files -> {len(all_passages)} passages.")
    print(f"Word count range: min={min(word_counts)}, avg={sum(word_counts)//len(word_counts)}, max={max(word_counts)}")

    # Distribution breakdown
    buckets = Counter()
    for w in word_counts:
        if w < 200:   buckets["<200"]  += 1
        elif w < 300: buckets["200-299"] += 1
        elif w < 400: buckets["300-399"] += 1
        elif w < 600: buckets["400-599"] += 1
        else:         buckets["600+"]   += 1
    print(f"Distribution: {dict(buckets)}")


if __name__ == "__main__":
    main()
