# llm-goalie 🥅

**Automated synthetic data generation and LoRA/DoRA hyperparameter sweep & benchmarking toolkit for Apple Silicon (MLX-LM).**

Finding the right set of fine-tuning hyperparameters is tough — a slightly wrong learning rate, LoRA scale, or dropout value can easily cause overfitting, catastrophic forgetting, or repetitive output. Like a goalkeeper, **`llm-goalie`** stands in front of your training pipeline: it blocks bad hyperparameter runs (catching overfitting with active early stopping, flagging catastrophic forgetting against base-model `lm-eval` benchmarks, and filtering out broken generations with control-prompt gates) and only lets the winning configuration through.

```mermaid
flowchart LR
    subgraph Data["1. Synthetic Data Prep"]
        A["chapters/*.md"] --> B["chunk_passages.py"]
        B --> C["passages.jsonl"]
        C --> D["backtranslate.py"]
        D --> E["data/train.jsonl & valid.jsonl"]
    end

    subgraph Sweep["2. Goalie Sweep & Evaluation Engine"]
        F["sweep_config.yaml"] --> G["Stage 0: train (Early Stop)"]
        E --> G
        G --> H["Stage 1: test (Held-Out PPL)"]
        H --> I["Stage 2: eval (Top 3 lm-eval)"]
        I --> J["Stage 3 & 4: generate + bench"]
        J --> K["reports/leaderboard.md 🏆"]
    end
```

---

## Why `llm-goalie`?

- **Two-Stage Synthetic Data Prep** — Turn any raw Markdown book or document collection into clean instruction-tuning data via smart paragraph packing (`chunk_passages.py`) and LLM back-translation with quality gates (`backtranslate.py`).
- **Active Early Stopping** — Monitors live MLX validation loss curves and halts diverging or overfitting runs automatically, pruning intermediate checkpoints to save disk space.
- **Multi-Stage Goalie Funnel** — Evaluates all runs on fast metrics first (validation loss and held-out domain perplexity), then pre-selects the **Top 3** adapters for heavier fusion, `lm-eval` catastrophic forgetting benchmarks, and speed/memory profiling.
- **Qualitative Control Gates** — Runs domain test prompts side-by-side against the base model plus out-of-domain control prompts to verify general instruction-following isn't degraded.
- **Automated Leaderboards** — Compiles a composite score across accuracy, perplexity, validation loss, and generation speed (`tok/s`) into `reports/leaderboard.md`, `reports/leaderboard.csv`, and `reports/comparison.md`.

---

## 🤖 Agent-Assisted Workflow (Recommended)

While `llm-goalie` can be operated via standard shell commands, **it is designed to be run through dialogue with an AI coding agent** (such as [`opencode`](https://github.com/opencode-ai), Claude Code, or Antigravity).

Fine-tuning pipelines and hyperparameter tournaments are dynamic: they require interpreting source texts, forming hypotheses, crafting custom evaluation prompts, and navigating inevitable operational snags. An agent acts as your autonomous ML co-pilot:

1. **Analyzing the Corpus & Generating `sweep_config.yaml`**
   - Instead of guessing hyperparameter dimensions by hand, have an agent inspect your corpus in `chapters/` (measuring vocabulary, total token count, density, and structure).
   - The agent writes a targeted `sweep_config.yaml` with tailored combinations of learning rate, LoRA rank ($r$), alpha scaling ($s$), and dropout calibrated specifically to your dataset scale.

2. **Formulating Domain Testing Scenarios & Evaluation Gates**
   - An agent can read your source texts and dynamically devise domain-specific test prompts and qualitative control tasks (tone checks, refusal boundaries, structured JSON extraction) to catch edge-case regressions during the qualitative generation stage.

3. **Autonomous Supervision & Self-Healing Error Recovery**
   - Fine-tuning runs inevitably encounter friction: remote back-translation API timeouts or rate limits, Metal memory pressure (OOMs), process hangs, or `lm-eval` harness dependencies.
   - When running via an agent, it anticipates and detects these issues in real time: it can retry with backoff, tune down sequence lengths or batch sizes, resume from checkpoints with `--force`, or clean up intermediate fused directories to reclaim disk space without requiring human intervention.

> [!TIP]
> **Operating with an agent?** Point your agent directly to [**`AGENTS.md`**](AGENTS.md) for a comprehensive operational playbook covering script orchestration, sweep configuration recipes, and error recovery procedures.

---

## Prerequisites

- **Apple Silicon Mac** (Metal required for MLX training and inference)
- [MLX-LM](https://huggingface.co/docs/mlx_lm) — `pip install mlx-lm`
- [HuggingFace CLI](https://huggingface.co/docs/huggingface_hub) — `pip install huggingface_hub`
- [PyYAML](https://pypi.org/project/PyYAML/) — `pip install pyyaml`
- [OpenAI Python client](https://pypi.org/project/openai/) — `pip install openai` (for synthetic prompt back-translation)
- *(Optional)* [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) — `pip install lm-eval` (for Stage 2 catastrophic forgetting checks)

Authenticate with HuggingFace if pulling gated or private base models:

```bash
huggingface-cli login
```

---

## Part 1: Synthetic Data Pipeline

`llm-goalie` generates instruction-tuning datasets (`messages` JSONL format) from raw Markdown text in two stages: **chunking** documents into well-proportioned passages, then **back-translating** each passage into a natural user prompt that the passage answers.

### Step 1: Chunk passages (`chunk_passages.py`)

Splits Markdown files in `chapters/` into clean prose passages (250–800 words each).

```bash
# Place your .md files in chapters/ first
python3 chunk_passages.py
```

**What it does:**
- Reads all `.md` files from `chapters/`
- Strips YAML frontmatter, image tags, HTML comments, and inline Markdown wrappers
- Packs paragraphs across sub-heading (`H2`/`H3`) boundaries so context stays intact
- Writes `passages.jsonl` — one JSON object per line

**Configurable thresholds** (at the top of `chunk_passages.py`):

| Threshold | Default | Meaning |
|-----------|---------|---------|
| `MIN_WORDS` | `250` | Minimum words before flushing at max cap |
| `TARGET_WORDS` | `450` | Target word count for clean paragraph flushes |
| `MAX_WORDS` | `800` | Hard cap mid-accumulation |

### Step 2: Back-translation (`backtranslate.py`)

Generates synthetic user prompts from `passages.jsonl` using any OpenAI-compatible LLM endpoint:

```bash
python3 backtranslate.py
```

**What it does:**
- Sends each passage to an OpenAI-compatible API endpoint (`API_URL`, `MODEL`, and `SYSTEM_PROMPT` configured at the top of `backtranslate.py`)
- Prompts the teacher LLM to generate a specific question, explanation request, or analytical prompt that the passage directly fulfills
- Applies automated **quality gates** to reject empty responses, self-referential prompts (e.g., *"In this book excerpt..."*), or overly long essays (>150 words)
- Shuffles and writes an automatic 90/10 split to `data/train.jsonl` and `data/valid.jsonl`

| Parameter | Default | Notes |
|-----------|---------|-------|
| `max_completion_tokens` | `2048` | Token budget for reasoning + prompt output |
| `temperature` | `0.7` | Matches standard MLX sampling |
| `top_p` | `0.9` | Nucleus sampling threshold |
| `MAX_RETRIES` | `3` | Linear backoff (`2s × attempt`) |

---

## Part 2: Hyperparameter Sweep & Goalie Evaluation Engine

Define your base model, shared training schedule, and hyperparameter grid in `sweep_config.yaml`, then let `sweep_and_bench.py` run the tournament.

### Configuring a sweep (`sweep_config.yaml`)

```yaml
model: "mlx-community/Llama-3.2-3B-Instruct-4bit"
data_dir: "./data"
runs_dir: "./runs"
reports_dir: "./reports"

# Shared training schedule
iters: 100
steps_per_eval: 25
save_every: 50
early_stop_patience: 3
max_seq_length: 1024
batch_size: 1
optimizer: adam
seed: 42

# Experiments to sweep
sweep:
  - name: "lora_r8_l16_lr1e5"
    fine_tune_type: lora
    rank: 8
    scale: 20.0
    num_layers: 16
    learning_rate: 1.0e-5
    dropout: 0.0

  - name: "lora_r8_l16_lr5e5"
    fine_tune_type: lora
    rank: 8
    scale: 20.0
    num_layers: 16
    learning_rate: 5.0e-5
    dropout: 0.0
```

### Running the sweep (`sweep_and_bench.py`)

```bash
# Full end-to-end pipeline (train → test → eval → generate → bench → cleanup)
python3 sweep_and_bench.py --stage all --force

# Run individual stages
python3 sweep_and_bench.py --stage train --force
python3 sweep_and_bench.py --stage test
python3 sweep_and_bench.py --stage eval --force --keep-fused
python3 sweep_and_bench.py --stage generate --force
python3 sweep_and_bench.py --stage bench --force
python3 sweep_and_bench.py --stage cleanup

# Preview commands without executing
python3 sweep_and_bench.py --stage all --dry-run
```

**Useful CLI flags:**
- `--config <path>`: Path to sweep YAML config (default: `sweep_config.yaml`)
- `--force`: Re-run experiments even if a `.completed` marker exists
- `--keep-fused`: Preserve fused model directories after `eval`/`bench`
- `--keep-all-checkpoints`: Keep all intermediate checkpoint `.safetensors` files
- `--patience <int>`: Override early-stopping patience
- `--eval-benchmarks <tasks>`: Comma-separated `lm-eval` tasks (default: `arc_easy,hellaswag`)

### Pipeline Stages & Winner Selection

| Stage | Description | Scope |
|-------|-------------|-------|
| `train` | LoRA/DoRA training with active early stopping & checkpoint pruning | All runs |
| `test` | Domain perplexity evaluation on held-out test set vs. base model | All runs |
| `eval` | Fuse top adapters + run `lm-eval` benchmarks for catastrophic forgetting deltas | Top 3 by val loss / PPL |
| `generate` | Qualitative generation on domain test prompts + general control prompt checks | All runs |
| `bench` | Inference speed (`tok/s`) and peak Metal memory profiling on fused models | Top 3 only |
| `cleanup` | Remove temporary fused weights and non-best intermediate checkpoints | All runs |

**Composite Scoring:** `llm-goalie` ranks candidates using a weighted composite score combining general benchmark accuracy (40%), generation throughput (20%), held-out domain perplexity improvement (20%), and best validation loss (20%).

### Generated Reports

All outputs are written to `reports/`:

| File | Contents |
|------|----------|
| `leaderboard.md` | Ranked Markdown leaderboard with winner trophy (`🏆`) and `lm-eval` baseline delta table |
| `leaderboard.csv` | Machine-readable metrics across all runs |
| `comparison.md` | Side-by-side qualitative generation comparison (Base vs. Adapted) + control prompt pass/fail checks |
| `eval_results.json` | Cached `lm-eval` benchmark scores and deltas |

---

## Case Study: `llama3.2-3b-ninjutsu`

We built `llm-goalie` to create and discover the optimal hyperparameter configuration for **`llama3.2-3b-ninjutsu`** — a coaching and skill-acquisition dialogue model fine-tuned on content from *Modern Applications of Ninjutsu* (15 chapter files → ~60 passages averaging ~475 words).

### Published Models & Interactive Demo

| Artifact | Type | Size / Runtime | Link |
|----------|------|----------------|------|
| **MLX LoRA Adapter** | `adapters.safetensors` | ~28 MB (MLX-LM) | [itslenoid/llama3.2-3b-ninjutsu](https://huggingface.co/itslenoid/llama3.2-3b-ninjutsu) |
| **PEFT LoRA Adapter** | HuggingFace PEFT adapter | ~28 MB (PyTorch / Transformers) | [itslenoid/llama3.2-3b-ninjutsu-peft](https://huggingface.co/itslenoid/llama3.2-3b-ninjutsu-peft) |
| **Fused Model** | Standalone 4-bit weights | ~1.8 GB | [itslenoid/llama3.2-3b-ninjutsu-fused](https://huggingface.co/itslenoid/llama3.2-3b-ninjutsu-fused) |
| **Interactive Demo** | HuggingFace Space | Web UI | [itslenoid/llama3.2-3b-ninjutsu-demo](https://huggingface.co/spaces/itslenoid/llama3.2-3b-ninjutsu-demo) |

### Quick Usage

**1. Try in your browser (HuggingFace Space):**

Chat directly with the model at [**spaces/itslenoid/llama3.2-3b-ninjutsu-demo**](https://huggingface.co/spaces/itslenoid/llama3.2-3b-ninjutsu-demo).

**2. With MLX LoRA Adapter (`itslenoid/llama3.2-3b-ninjutsu`):**

```bash
huggingface-cli download itslenoid/llama3.2-3b-ninjutsu --local-dir ./adapter
python -m mlx_lm.generate \
  --model mlx-community/Llama-3.2-3B-Instruct-4bit \
  --adapter-path ./adapter \
  --prompt "How do I learn a physical skill?" \
  --max-tokens 256
```

**3. With Fused Model (`itslenoid/llama3.2-3b-ninjutsu-fused`):**

```bash
huggingface-cli download itslenoid/llama3.2-3b-ninjutsu-fused --local-dir ./model
python -m mlx_lm.generate \
  --model ./model \
  --prompt "How do I learn a physical skill?" \
  --max-tokens 256
```

**4. With HuggingFace PEFT / Transformers (`itslenoid/llama3.2-3b-ninjutsu-peft`):**

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model_id = "meta-llama/Llama-3.2-3B-Instruct"
adapter_id = "itslenoid/llama3.2-3b-ninjutsu-peft"

tokenizer = AutoTokenizer.from_pretrained(base_model_id)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id, torch_dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(base_model, adapter_id)

messages = [{"role": "user", "content": "How do I learn a physical skill?"}]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
outputs = model.generate(inputs, max_new_tokens=256)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

### Sweep Design & Winning Results

We swept 6 LoRA configurations across learning rate (`1e-5`, `2e-5`, `5e-5`), LoRA scale (`16`, `20`), and dropout (`0.0`, `0.05`) on `mlx-community/Llama-3.2-3B-Instruct-4bit` (`rank=8`, `num_layers=16`, `max_seq_length=1024`, `iters=100`, `seed=42`).

**🏆 Winner: `lora_r8_l16_lr5e5`** — LoRA, rank 8, 16 layers, learning rate `5e-5`, scale `20.0`, dropout `0.0`

| Metric | Value |
|--------|-------|
| Best validation loss | `2.540` (at step 50) |
| Early stop triggered | Yes (patience exhausted at iter 75) |
| Held-out test perplexity | `12.68` vs. base model `19.05` (**+33% improvement**) |
| Peak memory | ~2.2 GB |

**Key findings from `llm-goalie`:**
- **Learning rate mattered most** — `5e-5` converged fastest and achieved the lowest validation loss (`2.540`), while all runs clustered between `2.540` and `2.600`.
- **Scale `20.0` outperformed `16.0`** — Higher LoRA alpha scaling gave stronger domain adaptation without hurting control prompt checks.
- **Zero dropout beat `0.05` dropout** — On a compact dataset (51 train / 6 valid / 5 test examples), `dropout=0.05` degraded validation loss (`2.600` vs. `2.562` at `lr=1e-5`).

---

## Reproducibility Quickstart

Run `llm-goalie` end-to-end from raw Markdown chapters to a ranked adapter leaderboard:

```bash
# 1. Set up environment
pip install mlx-lm pyyaml openai huggingface_hub
huggingface-cli login

# 2. Place your .md files in chapters/

# 3. Generate synthetic instruction-tuning data
python3 chunk_passages.py
python3 backtranslate.py

# 4. Run the full hyperparameter sweep & benchmark tournament
python3 sweep_and_bench.py --stage all --force

# 5. Inspect the leaderboard and qualitative comparisons
cat reports/leaderboard.md
cat reports/comparison.md

# 6. Clean up intermediate fused weights and checkpoints
python3 sweep_and_bench.py --stage cleanup
```

---

## License

- **Toolkit Code (`llm-goalie`)**: Released under the **MIT License**.
- **Case Study Training Data**: The `llama3.2-3b-ninjutsu` models were trained on content derived from [*Modern Applications of Ninjutsu*](https://ninjainbrazil.com/book). Source book chapters are not distributed in this repository due to copyright restrictions; users reproducing the Ninjutsu dataset must obtain their own copy and place `.md` files in `chapters/`, or use `chapters/` with their own Markdown documents.
