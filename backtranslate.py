#!/usr/bin/env python3
"""
Backtranslate passages.jsonl → synthetic user prompts using an
OpenAI-compatible LLM endpoint (Qwen3.6-35B-A3B-NVFP4).

Writes data/train.jsonl and data/valid.jsonl (90 / 10 split).
"""

import json
import random
import re
import time
from pathlib import Path
from openai import OpenAI

API_URL = "http://100.95.26.48:1919/v1"
API_KEY = "none"
MODEL = "Qwen3.6-35B-A3B-NVFP4"

SYSTEM_PROMPT = (
    "You are creating fine-tuning data from a book. Given an excerpt from the book, "
    "write a single, specific user prompt or question that this excerpt directly answers "
    "or fulfills. Vary prompt styles across excerpts: direct questions, requests to explain "
    "a concept, requests to write a passage on a topic, or analytical comparisons. "
    "Output ONLY the raw text of the user prompt—nothing before it, nothing after it. "
    "Do NOT include labels like 'User Prompt:', 'Here is', 'Question:', etc. "
    "Do NOT use markdown formatting. Just output the prompt text itself."
)

MAX_RETRIES = 3
RETRY_DELAY = 2

# Common prefixes the model adds despite instructions — strip these aggressively
PREFIX_PATTERN = re.compile(
    r"""^\**(?:User Prompt|Prompt|Question|Prompt Question|Request|Ask|Task)\**\s*:?"""
    r"""\s*(?:-\s*)?(?:—\s*)?(?::\s*)?""",
    re.IGNORECASE,
)

# Also strip bold/italic markdown wrappers on the whole response
BOLD_MARKDOWN = re.compile(r"^\*\*(.+?)\*\*$", re.DOTALL)
ITALIC_MARKDOWN = re.compile(r"^\*(.+?)\*$", re.DOTALL)


def generate_prompt(passage: str) -> str | None:
    """Call the LLM API and return the clean user prompt, or None on failure."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Book excerpt:\n\n{passage}"},
    ]

    client = OpenAI(base_url=API_URL, api_key=API_KEY)

    for attempt in range(MAX_RETRIES):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                max_completion_tokens=2048,
                temperature=0.7,
                top_p=0.9,
            )
            text = resp.choices[0].message.content or ""

            # Clean up common prefix artifacts
            text = PREFIX_PATTERN.sub("", text)
            text = BOLD_MARKDOWN.sub(r"\1", text)
            text = ITALIC_MARKDOWN.sub(r"\1", text)
            text = text.strip().strip('"').strip()
            return text

        except Exception as exc:
            wait = RETRY_DELAY * (attempt + 1)
            print(f"  [Err] API error (attempt {attempt+1}/{MAX_RETRIES}): {exc}", flush=True)
            if attempt < MAX_RETRIES - 1:
                time.sleep(wait)
            else:
                print(f"  [Err] Giving up after {MAX_RETRIES} attempts.", flush=True)
                return None


def quality_gate(text: str) -> bool:
    """Return True if the generated prompt passes basic quality checks."""
    if not text:
        return False
    lower = text.lower()
    # Skip self-referential prompts
    for keyword in ("excerpt", "passage", "book excerpt", "the excerpt", "this excerpt"):
        if keyword in lower:
            return False
    # Skip if it's too long (likely generated an essay rather than a prompt)
    if len(text.split()) > 150:
        return False
    return True


def main():
    passages_path = Path("passages.jsonl")
    if not passages_path.exists():
        print(f"Error: {passages_path} not found.", flush=True)
        return

    print(f"Reading {passages_path} ...", flush=True)
    passages = [
        json.loads(line)
        for line in passages_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"  {len(passages)} total records", flush=True)

    records: list[dict] = []
    skipped_short = 0
    skipped_quality = 0
    skipped_api = 0

    for idx, item in enumerate(passages):
        passage = item["text"].strip()
        word_count = len(passage.split())

        if word_count < 40:
            skipped_short += 1
            continue

        user_query = generate_prompt(passage)

        if user_query is None:
            skipped_api += 1
        elif not quality_gate(user_query):
            skipped_quality += 1
        else:
            records.append({
                "messages": [
                    {"role": "user", "content": user_query},
                    {"role": "assistant", "content": passage},
                ]
            })

        # Print progress every passage (unbuffered)
        print(
            f"  [{idx+1}/{len(passages)}] word_count={word_count:>4d}  "
            f"result={'OK' if user_query else 'FAIL'}  "
            f"len={len(user_query) if user_query else 0}",
            flush=True,
        )

    if not records:
        print("No valid records produced.", flush=True)
        return

    random.seed(42)
    random.shuffle(records)
    split_idx = max(1, int(len(records) * 0.9))

    out_dir = Path("data")
    out_dir.mkdir(exist_ok=True)

    with open(out_dir / "train.jsonl", "w", encoding="utf-8") as f:
        for row in records[:split_idx]:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(out_dir / "valid.jsonl", "w", encoding="utf-8") as f:
        for row in records[split_idx:]:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(flush=True)
    print("Done!", flush=True)
    print(f"  Total passages:    {len(passages)}", flush=True)
    print(f"  Skipped (short):   {skipped_short}", flush=True)
    print(f"  Skipped (quality): {skipped_quality}", flush=True)
    print(f"  Skipped (API err): {skipped_api}", flush=True)
    print(f"  Wrote train:       {split_idx}", flush=True)
    print(f"  Wrote valid:       {len(records) - split_idx}", flush=True)


if __name__ == "__main__":
    main()
