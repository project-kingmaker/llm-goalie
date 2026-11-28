# llm-training-corpus

## Chunk Script

`chunk_passages.py` splits markdown chapter files into passages for LLM training:

```bash
python3 chunk_passages.py
```

- Reads all `.md` files from `chapters/`
- Outputs `passages.jsonl` (one JSON object per line)
- Chapters are processed as continuous blocks so paragraph accumulation crosses sub-heading boundaries
- Configurable thresholds at the top of the script (`MIN_WORDS`, `TARGET_WORDS`, `MAX_WORDS`)

### Output stats

- 15 chapter files → 61 passages
- Average 475 words per passage
- Only 1 passage under 200 words (the entire foreword)

### Data fields

| Field | Description |
|-------|-------------|
| `id` | Sequential passage ID |
| `source_file` | Source chapter filename |
| `chapter` | Chapter identifier (filename stem) |
| `section` | Section label (empty — sections don't constrain boundaries) |
| `word_count` | Word count of the passage |
| `text` | Passage content (cleaned Markdown) |
