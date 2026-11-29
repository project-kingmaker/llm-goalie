# LLM Fine-Tuning Pipeline

LoRA adapter fine-tuning pipeline for coaching and skill-acquisition dialogue, trained on content from *Modern Applications of Ninjutsu*.

## Published Models

| Model | Type | Size | Link |
|-------|------|------|------|
| **LoRA Adapter** | `adapters.safetensors` | ~28 MB | [itslenoid/llama3.2-3b-ninjutsu](https://huggingface.co/itslenoid/llama3.2-3b-ninjutsu) |
| **Fused Model** | Standalone weights | ~1.8 GB | [itslenoid/llama3.2-3b-ninjutsu-fused](https://huggingface.co/itslenoid/llama3.2-3b-ninjutsu-fused) |

### Quick usage

**With adapter (MLX-LM):**

```bash
huggingface-cli download itslenoid/llama3.2-3b-ninjutsu --local-dir ./adapter
python -m mlx_lm.generate \
  --model mlx-community/Llama-3.2-3B-Instruct-4bit \
  --adapter-path ./adapter \
  --prompt "How do I learn a physical skill?" \
  --max-tokens 256
```

**With fused model (any framework):**

```bash
huggingface-cli download itslenoid/llama3.2-3b-ninjutsu-fused --local-dir ./model
python -m mlx_lm.generate --model ./model --prompt "How do I learn a physical skill?" --max-tokens 256
```

## Prerequisites

- **Apple Silicon Mac** (Metal required for MLX inference/training)
- [MLX-LM](https://huggingface.co/docs/mlx_lm) — `pip install mlx-lm`
- [HuggingFace CLI](https://huggingface.co/docs/huggingface_hub) — `pip install huggingface_hub`
- [PyYAML](https://pypi.org/project/PyYAML/) — `pip install pyyaml`
- [OpenAI Python client](https://pypi.org/project/openai/) — `pip install openai` (for data generation)
- HuggingFace account + CLI login for pulling the base model:
  ```bash
  huggingface-cli login
  ```

## Training Data Pipeline

The project generates instruction-tuning data in two stages: **chunking** raw text into passages, then **back-translation** to create synthetic user prompts.

### Step 1: Chunk passages

Splits Markdown chapter files into passages (250–800 words each).

**Preparation:** place `.md` chapter files in the `chapters/` directory before running.

```bash
python3 chunk_passages.py
```

**What it does:**
- Reads all `.md` files from `chapters/`
- Strips frontmatter, image tags, HTML comments, and Markdown formatting
- Packs paragraphs into chunks crossing sub-heading boundaries
- Writes `passages.jsonl` — one JSON object per line

**Configurable thresholds** (at the top of the script):

| Threshold | Default | Meaning |
|-----------|---------|---------|
| `MIN_WORDS` | 250 | Minimum words before flush at max cap |
| `TARGET_WORDS` | 450 | Target size for clean flushes |
| `MAX_WORDS` | 800 | Hard cap mid-accumulation |

**Output stats:** 15 chapter files → ~60 passages, ~475 words average.

### Step 2: Back-translation

Generates synthetic user prompts from passages using an LLM:

```bash
python3 backtranslate.py
```

**What it does:**
- Sends each passage to an OpenAI-compatible endpoint (default: `http://100.95.26.48:1919/v1`)
- The model generates a specific user prompt/question that the passage answers
- Applies quality gates (rejects self-referential or overly long outputs)
- Writes `data/train.jsonl` (90%) and `data/valid.jsonl` (10%)

**Parameters:**

| Parameter | Default | Notes |
|-----------|---------|-------|
| `max_completion_tokens` | 2048 | Budget for both reasoning and output |
| `temperature` | 0.7 | Matches MLX sampler |
| `top_p` | 0.9 | Matches MLX sampler |
| `MAX_RETRIES` | 3 | Retry delay: 2s × attempt number |

**Quality gate** — generated prompts are rejected if they:
- Are empty or null (API errors)
- Contain self-references ("excerpt", "passage", "book excerpt")
- Exceed 150 words (likely generated an essay)

### End-to-end data generation

```bash
python3 chunk_passages.py
python3 backtranslate.py
```

## Training

### Sweep configurations

Experiments are defined in `sweep_config.yaml` — a list of LoRA configurations, each varying one or two hyperparameters while holding others constant.

**Common settings:**

| Setting | Value |
|---------|-------|
| Base model | `mlx-community/Llama-3.2-3B-Instruct-4bit` |
| Iters | 100 |
| Steps per eval | 25 |
| Save every | 50 |
| Max seq length | 1024 |
| Early stop patience | 3 |
| Optimizer | adam |
| Seed | 42 |

**Sweep dimensions:**

| Dimension | Values tested |
|-----------|---------------|
| Learning rate | 1e-5, 2e-5, 5e-5 |
| Scale | 16, 20 |
| Dropout | 0.0, 0.05 |

### Running the sweep

```bash
# Full end-to-end sweep (train → test → eval → generate → bench → cleanup)
python3 sweep_and_bench.py --stage all --force

# Run individual stages
python3 sweep_and_bench.py --stage train --force
python3 sweep_and_bench.py --stage test
python3 sweep_and_bench.py --stage eval --force --keep-fused
python3 sweep_and_bench.py --stage generate --force
python3 sweep_and_bench.py --stage bench --force
python3 sweep_and_bench.py --stage cleanup
```

`--force` re-runs a stage even if it already has a `.completed` marker.
`--keep-fused` preserves fused adapter directories after eval/bench so they can be benchmarked.

### Stages

| Stage | Description | Scope |
|-------|-------------|-------|
| `train` | LoRA training with active early stopping | All runs |
| `test` | Perplexity evaluation on held-out test set | All runs |
| `eval` | Fuse adapters + lm-eval benchmark | Top 3 by val loss |
| `generate` | Qualitative generation + control prompt checks | All runs |
| `bench` | Speed/memory profiling on fused adapters | Top 3 only |
| `cleanup` | Remove fused models, intermediate checkpoints | All runs |

### Results

**Winner: `lora_r8_l16_lr5e5`** — LoRA, rank 8, 16 layers, lr 5e-5, scale 20, dropout 0

| Metric | Value |
|--------|-------|
| Best validation loss | 2.540 (step 50) |
| Early stop | Yes (patience exhausted at iter 75) |
| Test perplexity | 12.68 vs base 19.05 (+33%) |
| Peak memory | ~2.2 GB |

**Key findings:**
- Learning rate matters — 5e-5 converged fastest and best val loss; all runs clustered tightly (2.540–2.600)
- Scale 20 slightly outperforms scale 16
- Dropout hurt performance (2.600 vs 2.562 with dropout=0)
- Small dataset: 51 train / 6 valid / 5 test examples — hard to distinguish models statistically

### Reports

Generated in `reports/`:

| File | Contents |
|------|----------|
| `leaderboard.csv` | All metrics per run |
| `leaderboard.md` | Markdown leaderboard with rank and delta table |
| `test_perplexity.json` | Test perplexity results |

## Reproducibility

Run the entire pipeline from raw chapters to trained adapter:

```bash
# 1. Set up environment
pip install mlx-lm pyyaml openai huggingface_hub
huggingface-cli login

# 2. Place chapter .md files in chapters/
#    (see data source below)

# 3. Generate training data
python3 chunk_passages.py
python3 backtranslate.py

# 3. Run training sweep (downloads base model on first run)
python3 sweep_and_bench.py --stage all --force

# 4. Inspect results
cat reports/leaderboard.md

# 5. Clean up intermediate files (fused models, checkpoints)
python3 sweep_and_bench.py --stage cleanup
```

The best adapter is saved in `runs/<winner_name>/adapters.safetensors` and a copy is also copied to `winner/`.

## License

Training data derived from *Modern Applications of Ninjutsu*: https://ninjainbrazil.com/book

Source chapters are not included in this repository due to licensing restrictions. Users must obtain their own copy and place `.md` files in the `chapters/` directory before running the data pipeline.
