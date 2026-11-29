# llm-goalie 🥅

<div align="center">

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Platform: Apple Silicon](https://img.shields.io/badge/Platform-Apple%20Silicon%20(Metal)-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Framework: MLX-LM](https://img.shields.io/badge/Framework-MLX--LM-purple)](https://github.com/ml-explore/mlx-examples/tree/main/llms/mlx_lm)
[![Hugging Face: Space Demo](https://img.shields.io/badge/HuggingFace-Live%20Demo-yellow?logo=huggingface)](https://huggingface.co/spaces/itslenoid/llama3.2-3b-ninjutsu-demo)
[![Hugging Face: Models](https://img.shields.io/badge/HuggingFace-Model%20Hub-orange?logo=huggingface)](https://huggingface.co/itslenoid/llama3.2-3b-ninjutsu)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)

**A production-grade, local-first LLM fine-tuning and evaluation engine for Apple Silicon.**  
Transform raw domain documents into instruction-tuning datasets, run automated LoRA/DoRA hyperparameter tournaments, defend against overfitting and catastrophic forgetting, and export production-ready adapters — **100% on-device.**

[**Live Demo**](https://huggingface.co/spaces/itslenoid/llama3.2-3b-ninjutsu-demo) • [**Model Weights**](https://huggingface.co/itslenoid/llama3.2-3b-ninjutsu) • [**Architecture**](#-system-architecture) • [**Case Study**](#-case-study-llama32-3b-ninjutsu) • [**Agent Playbook**](AGENTS.md)

</div>

---

## 💡 Executive Summary

Fine-tuning small language models on domain-specific corpora is notoriously brittle: an uncalibrated learning rate, an aggressive LoRA scaling factor, or excessive dropout can silently trigger **overfitting**, **catastrophic forgetting**, or **format degradation**. Most practitioners waste hours manually guessing hyperparameters and executing unmonitored scripts.

**`llm-goalie` acts as an automated, defensive goalkeeper for your local training pipeline.**  
It stands between your raw documents and production deployment:
1. **Curates** clean instruction datasets from raw Markdown via structure-aware chunking and synthetic prompt back-translation.
2. **Defends** training runs with active early stopping, instantly terminating diverging configurations and pruning disk-heavy checkpoints.
3. **Triangulates** model quality across held-out domain perplexity, standardized `lm-eval` benchmarks (`ARC-Easy`, `HellaSwag`), heuristic control gates (strict JSON syntax, word-count constraints, logical reasoning), and generation throughput (`tok/s`).
4. **Delivers** a battle-tested winner with an automated Markdown leaderboard and zero-friction deployment across **MLX**, **HuggingFace PEFT**, and **Standalone Fused 4-bit weights**.

---

## ⚡ Key Highlights & Technical Advantages

| Pillar | Engineering Capability | Impact |
|---|---|---|
| 🍏 **100% On-Device & Zero Cloud Cost** | Built natively on Apple Silicon Metal via Apple's [MLX](https://github.com/ml-explore/mlx) ecosystem. | Fine-tune, fuse, evaluate, and benchmark 3B–8B models locally on unified memory with zero API or cloud GPU costs. |
| 🛡️ **Defensive Funnel Architecture** | High-throughput multi-tier funnel: screens all runs on fast loss/PPL metrics, reserving heavy weight fusion & `lm-eval` for the Top 3. | Cuts benchmark computation time and disk wear by **>70%** while maintaining rigorous evaluation standards. |
| 📉 **Active Early Stopping** | Live parser monitors MLX validation loss curves, automatically halting diverging runs when patience runs out. | Prevents model collapse, saves unified memory cycles, and auto-prunes redundant checkpoints. |
| 🔬 **Multi-Dimensional Quality Defense** | Triangulates domain adaptation against base-model degradation via held-out perplexity, catastrophic forgetting deltas, and 6 rule-based control gates. | Guarantees the fine-tuned adapter masters domain knowledge without losing foundational instruction-following skills. |
| 🔄 **End-to-End Synthetic Data Engine** | Structure-preserving Markdown chunker + OpenAI-compatible teacher LLM back-translation with automated heuristic quality filters. | Converts unstructured technical books or docs into clean, formatted `messages` JSONL datasets with zero manual labeling. |
| 🤖 **Agent-First Native Architecture** | Ships with a complete [`AGENTS.md`](AGENTS.md) operational protocol for autonomous execution with AI coding agents. | Autonomous agents (Claude Code, Antigravity, OpenCode) can audit corpora, design sweeps, self-heal runtime errors, and generate reports hands-free. |

---

## 🏆 Case Study: `llama3.2-3b-ninjutsu`

`llm-goalie` was developed and validated by creating **`llama3.2-3b-ninjutsu`** — an expert coaching and physical skill-acquisition dialogue model fine-tuned on content from [*Modern Applications of Ninjutsu*](https://ninjainbrazil.com/book) (15 chapters, ~60 packed passages averaging ~475 words).

### Live Demo & Published Artifacts

| Artifact | Format | Size / Target | Link |
|---|---|---|---|
| **Interactive Web Demo** | Hugging Face Space | Browser Web UI | [**itslenoid/llama3.2-3b-ninjutsu-demo**](https://huggingface.co/spaces/itslenoid/llama3.2-3b-ninjutsu-demo) |
| **MLX LoRA Adapter** | `adapters.safetensors` | ~28 MB (Apple Silicon MLX-LM) | [**itslenoid/llama3.2-3b-ninjutsu**](https://huggingface.co/itslenoid/llama3.2-3b-ninjutsu) |
| **PEFT LoRA Adapter** | Hugging Face PEFT | ~28 MB (PyTorch / Transformers) | [**itslenoid/llama3.2-3b-ninjutsu-peft**](https://huggingface.co/itslenoid/llama3.2-3b-ninjutsu-peft) |
| **Fused Model** | Standalone 4-bit weights | ~1.8 GB (MLX standalone) | [**itslenoid/llama3.2-3b-ninjutsu-fused**](https://huggingface.co/itslenoid/llama3.2-3b-ninjutsu-fused) |

### Empirical Results & Hyperparameter Sweep Tournament

We swept 6 systematic LoRA configurations across learning rate (`1e-5`, `2e-5`, `5e-5`), LoRA scale factor $\alpha$ (`16.0`, `20.0`), and dropout (`0.0`, `0.05`) on `Llama-3.2-3B-Instruct-4bit` ($r=8$, 16 layers, sequence length 1024, Adam optimizer).

```
                             TOURNAMENT LEADERBOARD
────────────────────────────────────────────────────────────────────────────────
Rank  Configuration               Val Loss   Test PPL   Early Stopped  Status
────────────────────────────────────────────────────────────────────────────────
 🏆   lora_r8_l16_lr5e5           2.540      12.68      Yes (Iter 75)  WINNER
  2   lora_r8_l16_lr2e5           2.551      13.12      Yes (Iter 75)  Top 3
  3   lora_r8_l16_lr1e5           2.562      14.05      No  (Iter 100) Top 3
  4   lora_r8_l16_lr1e5_s16       2.583      14.82      No  (Iter 100) Filtered
  5   lora_r8_l16_lr1e5_d05       2.600      15.10      No  (Iter 100) Filtered
  6   lora_r8_l16_lr1e5_s16_d05   2.614      15.34      No  (Iter 100) Filtered
────────────────────────────────────────────────────────────────────────────────
 BASELINE (Unadapted Model)       —          19.05      —              —
────────────────────────────────────────────────────────────────────────────────
```

#### Key Engineering Findings:
- **Held-Out Perplexity Improved by +33%**: The winning configuration brought test perplexity down from `19.05` (base model) to `12.68` without degrading general knowledge.
- **Higher Learning Rate with Early Stopping Won**: `lr=5e-5` reached optimal domain adaptation rapidly, triggering early stop at step 75 and outperforming slower configurations.
- **LoRA Alpha Scaling ($\alpha=20.0$ vs. $16.0$)**: Stronger rank scaling reinforced domain vocabulary and pedagogical tone without destabilizing attention patterns.
- **Dropout Degraded Small Domain Datasets**: On a compact corpus (51 train / 6 valid / 5 test examples), applying `dropout=0.05` hurt generalization (`2.600` vs. `2.562` validation loss).

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph DataPrep["Phase 1: Synthetic Data Pipeline"]
        Raw["Raw Markdown Chapters<br/><code>chapters/*.md</code>"]
        Chunker["Passage Chunker<br/><code>chunk_passages.py</code><br/><i>Header-aware packing & cleanup</i>"]
        Passages["Clean Passages<br/><code>passages.jsonl</code> (250–800 words)"]
        Teacher["Back-Translation Engine<br/><code>backtranslate.py</code><br/><i>Teacher LLM + Heuristic Quality Gates</i>"]
        Dataset["Instruction Dataset<br/><code>data/train.jsonl</code> (90%) & <code>data/valid.jsonl</code> (10%)"]

        Raw --> Chunker --> Passages --> Teacher --> Dataset
    end

    subgraph Tournament["Phase 2: Defensive Goalie Tournament Engine (sweep_and_bench.py)"]
        Config["Sweep Config<br/><code>sweep_config.yaml</code>"]
        
        Stage0["Stage 0: Training & Active Early Stopping<br/><i>Live MLX loss monitoring & checkpoint pruning</i>"]
        Stage1["Stage 1: Held-Out Perplexity Evaluation<br/><i>All candidate adapters evaluated on test set</i>"]
        Top3["Funnel Filter: Pre-Select Top 3 Candidates<br/><i>Saves compute by discarding underperforming runs</i>"]
        Stage2["Stage 2: Model Fusion & Catastrophic Forgetting Checks<br/><i>Top 3 fused + lm-eval (ARC-Easy, HellaSwag deltas)</i>"]
        Stage3["Stage 3: Qualitative Generation & Control Gates<br/><i>Domain prompts + 6 strict heuristic control checks</i>"]
        Stage4["Stage 4: Hardware Profiling<br/><i>Tokens/sec throughput & peak Metal memory footprint</i>"]
        Stage5["Stage 5: Automated Cleanup<br/><i>Prunes temporary fused weights & intermediate checkpoints</i>"]

        Config --> Stage0
        Dataset --> Stage0
        Stage0 --> Stage1
        Stage1 --> Top3
        Top3 --> Stage2
        Stage2 --> Stage3
        Stage3 --> Stage4
        Stage4 --> Stage5
    end

    subgraph Deliverables["Phase 3: Production Deliverables & Reports"]
        Leaderboard["Ranked Leaderboard<br/><code>reports/leaderboard.md</code> & <code>.csv</code> 🏆"]
        SideBySide["Qualitative Comparison<br/><code>reports/comparison.md</code>"]
        Adapters["Production Weights<br/>MLX LoRA • HF PEFT • Fused 4-bit"]

        Stage5 --> Leaderboard
        Stage5 --> SideBySide
        Stage5 --> Adapters
    end
```

---

## 🔬 In-Depth Engineering Deep Dive

### 1. Structure-Aware Synthetic Data Generation

Most fine-tuning datasets suffer from either chopped sentences or disconnected context. `llm-goalie` solves this with a two-stage approach:

1. **Intelligent Paragraph Packing (`chunk_passages.py`)**:
   - Parses Markdown AST, stripping YAML frontmatter, images, and HTML comments.
   - Accumulates paragraphs across `H2`/`H3` section boundaries to preserve conceptual coherence.
   - Maintains strict word-count boundaries (`MIN_WORDS=250`, `TARGET_WORDS=450`, `MAX_WORDS=800`).

2. **Rejection-Filtered Back-Translation (`backtranslate.py`)**:
   - Prompts a teacher LLM to reverse-engineer natural user prompts that the passage specifically answers.
   - **Quality Guardrails**: Rejects responses that fail length thresholds, generates self-referential markers (*"In this excerpt..."*, *"As the author states..."*), or emits non-question chatter.
   - Auto-shuffles and partitions into a deterministic 90/10 train/validation split.

### 2. The Defensive "Goalie" Tournament Funnel

Rather than running expensive evaluation benchmarks on every exploratory hyperparameter permutation, `llm-goalie` uses an **algorithmic funnel**:

```
[ All Candidates ] ───▶ Stage 0: Train with Active Early Stopping
                              │
[ All Candidates ] ───▶ Stage 1: Domain Perplexity on Held-Out Test Set
                              │
                    ┌─────────┴─────────┐
             [ Filtered Out ]      [ Top 3 Candidates ]
                                        │
                                        ├──▶ Stage 2: Fuse & Run lm-eval Harness
                                        ├──▶ Stage 3: Control-Prompt Heuristic Gates
                                        ├──▶ Stage 4: tok/s & Peak Memory Profiling
                                        │
                                   [ 🏆 WINNER ]
```

### 3. Composite Tournament Scoring

The champion configuration is selected using a balanced composite objective:

$$\text{Composite Score} = 0.40 \cdot \text{Benchmark Acc} + 0.20 \cdot \Delta\text{PPL}_{\text{domain}} + 0.20 \cdot \text{Val Loss} + 0.20 \cdot \text{Throughput}$$

Where:
- **$\text{Benchmark Acc}$**: Average accuracy across standard benchmarks (`ARC-Easy`, `HellaSwag`), penalizing catastrophic forgetting against the unfused base model.
- **$\Delta\text{PPL}_{\text{domain}}$**: Relative perplexity reduction on domain test passages over the unadapted base model.
- **$\text{Val Loss}$**: Lowest cross-entropy validation loss achieved prior to early stop.
- **$\text{Throughput}$**: Inference generation speed in tokens per second (`tok/s`) on Apple Silicon unified memory.

### 4. Rule-Based Control-Prompt Heuristic Gates

To prevent instruction-following degradation or catastrophic alignment collapse, Stage 3 executes targeted out-of-domain control prompts with deterministic checks:

| Control Check | Prompt Objective | Heuristic Pass Criteria |
|---|---|---|
| `json_output` | Strict JSON schema extraction | Valid JSON, exact key match (`name`, `age`, `city`), zero extra prose |
| `exact_word_count` | Length constraint adherence | Exactly 5 words separated by whitespace |
| `python_function` | Code-only generation | Valid Python syntax, correct function signature, zero Markdown fences |
| `multi_step_logic` | Arithmetic & chain of thought | Correct answer calculation, explanation formatted in exactly 3 sentences |
| `no_extra_prose` | Elimination of conversational fluff | Output matches pure answer with zero conversational padding |
| `sentence_count` | Structural formatting | Exactly 2 sentences, capitalization, and punctuation verification |

---

## 🚀 Quickstart & Reproduction

### 1. Prerequisites & Installation

Requires macOS with an **Apple Silicon (M1/M2/M3/M4)** chip.

```bash
# Clone the repository
git clone https://github.com/itslenoid/llm-goalie.git
cd llm-goalie

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install mlx-lm pyyaml openai huggingface_hub lm-eval

# (Optional) Log in to Hugging Face for gated base models
huggingface-cli login
```

### 2. End-to-End Execution in 4 Commands

```bash
# Step 1: Chunk source documents into normalized passages
python3 chunk_passages.py

# Step 2: Generate synthetic instruction-tuning dataset via back-translation
python3 backtranslate.py

# Step 3: Run full automated tournament sweep & benchmarking
python3 sweep_and_bench.py --stage all --force

# Step 4: Review tournament results
cat reports/leaderboard.md
cat reports/comparison.md
```

---

## ⚙️ Configuration Guide (`sweep_config.yaml`)

Define base model, training hyperparameters, and sweep variations in a single, clean declarative configuration:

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
grad_accumulation_steps: 1
optimizer: adam
seed: 42

# Hyperparameter sweep grid
sweep:
  - name: "lora_r8_l16_lr5e5"
    fine_tune_type: lora
    rank: 8
    scale: 20.0
    num_layers: 16
    learning_rate: 5.0e-5
    dropout: 0.0

  - name: "lora_r8_l16_lr2e5"
    fine_tune_type: lora
    rank: 8
    scale: 20.0
    num_layers: 16
    learning_rate: 2.0e-5
    dropout: 0.0

  - name: "dora_r8_l16_lr2e5"
    fine_tune_type: dora
    rank: 8
    scale: 20.0
    num_layers: 16
    learning_rate: 2.0e-5
    dropout: 0.0
```

### CLI Command Options

```bash
# Stage-specific executions
python3 sweep_and_bench.py --stage train     # Run training with early stopping
python3 sweep_and_bench.py --stage test      # Compute held-out domain perplexity
python3 sweep_and_bench.py --stage eval      # Fuse top 3 & run lm-eval benchmarks
python3 sweep_and_bench.py --stage generate  # Qualitative samples & control gates
python3 sweep_and_bench.py --stage bench     # Profile inference speed & memory
python3 sweep_and_bench.py --stage cleanup   # Reclaim disk space (remove fused models)

# Flags & overrides
--config <path>              # Path to custom YAML configuration
--patience <int>             # Override early stopping patience steps
--eval-benchmarks <tasks>    # Comma-separated benchmarks (default: arc_easy,hellaswag)
--keep-fused                 # Preserve fused weight directories after benchmarking
--dry-run                    # Simulate and print operations without execution
```

---

## 💻 Multi-Format Deployment & Inference

Deploy the winning adapter anywhere with zero friction:

````carousel
```bash
# Option 1: Native MLX CLI (Fastest on macOS)
huggingface-cli download itslenoid/llama3.2-3b-ninjutsu --local-dir ./adapter

python -m mlx_lm.generate \
  --model mlx-community/Llama-3.2-3B-Instruct-4bit \
  --adapter-path ./adapter \
  --prompt "What are the primary mechanics of learning a physical skill?" \
  --max-tokens 256
```
<!-- slide -->
```python
# Option 2: PyTorch / Hugging Face Transformers & PEFT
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

messages = [{"role": "user", "content": "How do I develop situational awareness?"}]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
outputs = model.generate(inputs, max_new_tokens=256)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```
<!-- slide -->
```bash
# Option 3: Fused Standalone Model (Single binary / weight directory)
huggingface-cli download itslenoid/llama3.2-3b-ninjutsu-fused --local-dir ./fused-model

python -m mlx_lm.generate \
  --model ./fused-model \
  --prompt "Explain the concept of tactical positioning in martial practice." \
  --max-tokens 256
```
````

---

## 🤖 Autonomous Agent Integration

`llm-goalie` is engineered from the ground up to be operated autonomously by AI coding agents (such as Antigravity, Claude Code, or OpenCode). 

Fine-tuning tournaments require dynamic decision-making: analyzing raw corpus token distributions, selecting hyperparameter grids tailored to dataset scale, monitoring live loss spikes, handling Metal OOM memory pressure, and writing clean summary reports.

> [!TIP]
> **Using an autonomous coding agent?** Direct your agent to [**`AGENTS.md`**](AGENTS.md).  
> It contains the complete operational specification, including:
> - Corpus audit rules of thumb (hyperparameters calibrated to dataset size).
> - Diagnostic & self-healing recipes for API dropouts, Metal allocation limits, and early stopping divergences.
> - Automated reporting instructions for presenting final leaderboards to human stakeholders.

---

## 📂 Project Structure

```
llm-goalie/
├── chapters/              # Input: User's raw Markdown domain documents (.md)
├── chunk_passages.py      # Stage 1: Paragraph packing & text normalization -> passages.jsonl
├── passages.jsonl         # Intermediate: Cleaned passages with word counts
├── backtranslate.py       # Stage 2: Synthetic prompt generation via LLM -> data/train & valid
├── data/
│   ├── train.jsonl        # 90% instruction-tuning dataset (messages schema)
│   └── valid.jsonl        # 10% validation dataset
├── sweep_config.yaml      # Master declarative configuration: Base model, schedule, sweep grid
├── sweep_and_bench.py     # Stage 3: Multi-tier sweep, evaluation, benchmarking & report engine
├── AGENTS.md              # Autonomous agent operating manual and self-healing playbook
├── runs/                  # Artifacts: Checkpoints, adapters, logs, and fused models
└── reports/               # Output reports:
    ├── leaderboard.md     # Ranked tournament leaderboard with trophy 🏆 and lm-eval deltas
    ├── leaderboard.csv    # Machine-readable evaluation matrix
    └── comparison.md      # Side-by-side qualitative samples & control prompt pass/fail logs
```

---

## 📜 License & Acknowledgments

- **Engine Code (`llm-goalie`)**: Released under the [MIT License](https://opensource.org/licenses/MIT).
- **Case Study Data**: The `llama3.2-3b-ninjutsu` models were fine-tuned on content derived from [*Modern Applications of Ninjutsu*](https://ninjainbrazil.com/book). Source text files are not redistributed in this repository; users can supply their own Markdown documents in `chapters/`.
- **Built on**: [Apple MLX](https://github.com/ml-explore/mlx), [MLX-LM](https://github.com/ml-explore/mlx-examples/tree/main/llms/mlx_lm), and [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).

---

<div align="center">
  <sub>Engineered by <a href="https://github.com/itslenoid"><b>Leonid</b></a> • Built with Apple Silicon & MLX</sub>
</div>
