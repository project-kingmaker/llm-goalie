# AGENTS.md — Agent Operating Guide for `llm-goalie`

Welcome, AI Agent! This operational guide instructs you on how to autonomously operate, configure, supervise, and troubleshoot the `llm-goalie` toolkit on behalf of your user.

---

## 1. Agent Mission & Mindset

Your goal is to take raw domain text (e.g. books, research papers, documentation) and deliver a thoroughly benchmarked, high-performing, fine-tuned LoRA/DoRA model with minimal human intervention.

As an autonomous ML engineer operating `llm-goalie`:
1. **Analyze First**: Inspect the corpus size, style, and structure before touching configs.
2. **Hypothesize**: Formulate rational hyperparameter exploration grids based on dataset size.
3. **Design Tests**: Synthesize domain-specific test scenarios to evaluate real utility alongside perplexity.
4. **Anticipate Failure & Self-Heal**: Expect API rate limits, timeouts, Metal memory spikes, or broken dependencies. Catch them from stdout/logs, apply corrective actions, and resume.
5. **Report Clearly**: Summarize the final leaderboard, highlight the winning adapter, and provide exact deployment snippets.

---

## 2. Architecture & Toolkit Map

The toolkit consists of two primary subsystems:

```
llm-goalie/
├── chapters/              # Input: User's raw Markdown files (.md)
├── chunk_passages.py      # Stage 1: Paragraph packing & text normalization -> passages.jsonl
├── passages.jsonl         # Intermediate: Cleaned passages with word counts
├── backtranslate.py       # Stage 2: Synthetic prompt generation via LLM -> data/train.jsonl & valid.jsonl
├── data/
│   ├── train.jsonl        # 90% instruction-tuning dataset (messages schema)
│   └── valid.jsonl        # 10% validation dataset
├── sweep_config.yaml      # Master configuration: Base model, training schedule, and sweep list
├── sweep_and_bench.py     # Stage 3: Multi-stage sweep, evaluation, benchmarking & report generation
├── runs/                  # Artifacts: Per-run checkpoints, adapters, and logs
└── reports/               # Outputs: leaderboard.md, comparison.md, leaderboard.csv
```

---

## 3. Step-by-Step Autonomous Workflow

### Phase 1: Corpus Audit & Data Preparation

1. **Check `chapters/`**:
   - Inspect files in `chapters/`:
     ```bash
     ls -lh chapters/*.md
     ```
   - If files exist, analyze line counts and content. If empty, prompt the user for their source Markdown documents.

2. **Run Passage Chunking**:
   - Execute `chunk_passages.py`:
     ```bash
     python3 chunk_passages.py
     ```
   - Inspect the output word count distribution. The default target is ~450 words (`MIN_WORDS=250`, `MAX_WORDS=800`).
   - If chunks are consistently too short or too long, edit the thresholds at the top of `chunk_passages.py` and re-run.

3. **Run Back-Translation**:
   - Check `backtranslate.py`: Ensure `API_URL` and `MODEL` point to an accessible OpenAI-compatible endpoint.
   - Adjust `SYSTEM_PROMPT` in `backtranslate.py` to match the target persona (e.g. technical Q&A, skill coaching, creative synthesis).
   - Run back-translation:
     ```bash
     python3 backtranslate.py
     ```
   - Verify that `data/train.jsonl` and `data/valid.jsonl` are populated and non-empty.

---

### Phase 2: Generating `sweep_config.yaml`

Do not guess configs blindly. Use the dataset scale from Phase 1 to design `sweep_config.yaml`:

#### Sizing Rules of Thumb:
- **Small Datasets (<100 examples)**:
  - Prone to rapid overfitting: keep `iters` lower (50–150), `early_stop_patience` at 2 or 3.
  - Dropout: Test `0.0` vs `0.05` (dropout often hurts very small datasets).
  - Learning Rate: Test `1e-5`, `2e-5`, `5e-5`.
  - LoRA Scale: Test `16.0` vs `20.0` (higher scale often reinforces subtle domain signals).
- **Medium/Large Datasets (>500 examples)**:
  - Increase `iters` (300–600), `batch_size: 2` or `4` with `grad_accumulation_steps: 2`.
  - LoRA Rank: Test `rank: 8` vs `rank: 16`.
  - Layers: Default `16`, test full layers (`32` for 3B/8B models) if deep domain shift is needed.

#### Configuration Structure:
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

# Experiments to sweep
sweep:
  - name: "lora_r8_lr1e5_s20"
    fine_tune_type: lora
    rank: 8
    scale: 20.0
    num_layers: 16
    learning_rate: 1.0e-5
    dropout: 0.0

  - name: "lora_r8_lr5e5_s20"
    fine_tune_type: lora
    rank: 8
    scale: 20.0
    num_layers: 16
    learning_rate: 5.0e-5
    dropout: 0.0

  - name: "lora_r8_lr1e5_s16"
    fine_tune_type: lora
    rank: 8
    scale: 16.0
    num_layers: 16
    learning_rate: 1.0e-5
    dropout: 0.0
```

---

### Phase 3: Synthesizing Testing Scenarios & Evaluation Prompts

Before launching the sweep, inspect `CONTROL_PROMPTS` in `sweep_and_bench.py`:
- The default control prompts test general instruction-following (e.g. JSON format compliance, reasoning, constraints).
- If the domain demands specific behavior (e.g. strict citations, tone, persona), you may add targeted control prompts or custom test samples to assess whether domain adaptation broke foundational capabilities.

---

### Phase 4: Stage-by-Stage Execution & Monitoring

Run stages progressively to catch issues early:

```bash
# 1. Test training on first run or small iteration
python3 sweep_and_bench.py --stage train --patience 2

# 2. Check held-out perplexity across all models
python3 sweep_and_bench.py --stage test

# 3. Fuse top 3 and evaluate general capability benchmarks
python3 sweep_and_bench.py --stage eval --keep-fused

# 4. Generate qualitative test samples and check control gates
python3 sweep_and_bench.py --stage generate

# 5. Measure inference speed (tok/s) and memory footprint
python3 sweep_and_bench.py --stage bench

# 6. Reclaim disk space
python3 sweep_and_bench.py --stage cleanup
```

Or execute the complete automated tournament in one pass:
```bash
python3 sweep_and_bench.py --stage all --force
```

---

## 4. Autonomous Error Triage & Self-Healing Playbook

When something fails during execution, **do not quit or ask the user for trivial fixes**. Follow these recovery recipes:

### Issue A: Back-translation API Failures / Timeouts / Connection Drops
- **Symptom**: `[Err] API error (attempt X/3): Connection refused` or `ReadTimeout`.
- **Diagnostic**: Check if the local or remote endpoint is alive (e.g. `curl -s <API_URL>/models`).
- **Recovery**:
  1. If the endpoint port or host changed, update `API_URL` in `backtranslate.py`.
  2. Increase `MAX_RETRIES` and `RETRY_DELAY` in `backtranslate.py`.
  3. If rate-limited, introduce a short sleep (`time.sleep(1.0)`) between requests.

### Issue B: Metal Out-of-Memory (OOM) or Process Killed (Signal 9)
- **Symptom**: Process terminates abruptly with `Killed: 9` or Metal allocation failure during training or fusion.
- **Diagnostic**: Run memory is exceeding the unified memory limit of the Mac.
- **Recovery**:
  1. Reduce `max_seq_length` (e.g. from `2048` to `1024` or `512`) in `sweep_config.yaml`.
  2. Ensure `batch_size: 1` and compensate with `grad_accumulation_steps: 2` or `4`.
  3. Enable `grad_checkpoint: true` in `sweep_config.yaml`.
  4. Ensure `cleanup` removes lingering fused models in `runs/*/fused/`.

### Issue C: Overfitting or Diverging Loss (Early Stopping)
- **Symptom**: Validation loss climbs early, triggering early stop after 25 or 50 steps.
- **Diagnostic**: Learning rate may be too high or dataset has label noise.
- **Recovery**:
  1. Inspect `runs/<run_name>/train.log`.
  2. If all runs stop prematurely, lower the learning rate range in `sweep_config.yaml` (e.g. to `5e-6`–`2e-5`) and increase `early_stop_patience` to `3` or `4`.

### Issue D: `lm-eval` Import or Task Failures
- **Symptom**: `lm_eval` not found or task download times out in Stage 2 (`eval`).
- **Diagnostic**: Check if `lm_eval` is installed (`pip show lm-eval`).
- **Recovery**:
  1. Install via `pip install lm-eval`.
  2. If tasks like `hellaswag` or `arc_easy` hang on network downloads, run with `--eval-limit 50` or override tasks via `--eval-benchmarks arc_easy`.
  3. If offline, the script gracefully logs warnings and proceeds with test perplexity and validation loss.

### Issue E: Disk Space Depletion
- **Symptom**: `No space left on device` during adapter fusion or evaluation.
- **Diagnostic**: Check disk with `df -h .`. Multiple fused models (~1.8GB each) plus checkpoints consume space.
- **Recovery**:
  1. Run `python3 sweep_and_bench.py --stage cleanup`.
  2. Pass `--keep-fused` only when actively benchmarking; let default cleanup delete fused weights after eval.

---

## 5. Completing the Run & Reporting Results

Once the sweep finishes:
1. **Read Reports**:
   - `cat reports/leaderboard.md`
   - `cat reports/comparison.md`
2. **Identify Winner**: Locate the run marked with `🏆` (highest composite score balancing val loss, test perplexity, benchmark retention, and generation speed).
3. **Present Summary to User**:
   - Explain which hyperparameter combination won and why (e.g. impact of learning rate vs. scale vs. dropout).
   - Provide copy-paste snippets for running the winner via `mlx_lm.generate` or pushing the adapter to HuggingFace Hub.
