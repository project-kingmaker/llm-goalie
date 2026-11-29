#!/usr/bin/env python3
"""
sweep_and_bench.py — LoRA/DoRA adapter training sweep with active early stopping,
checkpoint evaluation, catastrophic forgetting checks, automated benchmarking,
and disk cleanup — all via MLX-LM on Apple Silicon.

Flow:
  0  train      — LoRA/DoRA training with active early stopping (all runs)
  1  test       — Domain perplexity on held-out test set (all runs)
  1.5  top3     — Pre-select top 3 by composite val_ppl score
  2  eval       — Fuse + lm-eval harness on top 3 only (plus one-time base eval)
  2.5  winner   — Final winner selection (composite of all four dimensions)
  3  generate   — Qualitative generation on all adapters (no fuse needed)
  4  bench      — Speed/memory profiling on top 3 only
  5  cleanup    — Remove fused models, intermediate checkpoints, temp files
  all          — Run all stages

Usage:
  python sweep_and_bench.py --stage all
  python sweep_and_bench.py --stage train --force
  python sweep_and_bench.py --stage cleanup
  python sweep_and_bench.py --stage all --num-test-samples 20 --patience 2
"""

from __future__ import annotations

import argparse
import csv
import datetime
import gc
import json
import math
import os
import pathlib
import random
import re
import shutil
import signal
import subprocess
import sys
import textwrap

# ---------------------------------------------------------------------------
# Optional imports
# ---------------------------------------------------------------------------

try:
    import mlx.core as mx
except ImportError:
    mx = None  # type: ignore[misc,assignment]

try:
    import yaml
except ImportError:
    print("[FATAL] pyyaml is required:  pip install pyyaml", file=sys.stderr)
    sys.exit(1)

_LMEVAL_AVAILABLE = False
try:
    import lm_eval  # noqa: F401
    _LMEVAL_AVAILABLE = True
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "mlx-community/Llama-3.2-3B-Instruct-4bit"
DEFAULT_DATA_DIR = "./data"
DEFAULT_RUNS_DIR = "./runs"
DEFAULT_REPORTS_DIR = "./reports"
DEFAULT_SWEEP_CONFIG = "sweep_config.yaml"
DEFAULT_SEED = 42

# Regex patterns for MLX training output (ANSI codes stripped)
# MLX UI output:
#   iter   train_loss     tok/s     tokens
#      0      4.548 ▼     1,024      1.0k
#      0    val  4.521       0.05s
#      0   save  0000000_adapters.safetensors
_RE_TRAIN_LOSS = re.compile(r"^\s*(\d+)\s+(\d+\.\d+)\s+[▼▲]")
_RE_VAL_STEP = re.compile(r"^\s*(\d+)\s+.*?val\s+(\d+\.\d+)")
_RE_SAVE_STEP = re.compile(r"^\s*(\d+)\s+.*?save\s+(.*?_adapters\.safetensors)")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def ensure_dir(p: pathlib.Path) -> pathlib.Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def clear_mlx_state() -> None:
    """Memory cleanup between stages."""
    gc.collect()
    if mx is not None:
        try:
            mx.metal.clear_cache()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def load_sweep_config(path: pathlib.Path | str) -> dict:
    p = pathlib.Path(path) if isinstance(path, str) else path
    if not p.exists():
        print(f"[WARN] Sweep config not found at {p}. Using defaults.", file=sys.stderr)
        return _default_sweep_config()
    with open(p, "r") as f:
        cfg = yaml.safe_load(f) or {}
    # Fill in missing top-level keys from defaults
    defaults = _default_sweep_config()
    for k, v in defaults.items():
        cfg.setdefault(k, v)
    return cfg


def _default_sweep_config() -> dict:
    return {
        "model": DEFAULT_MODEL,
        "data_dir": DEFAULT_DATA_DIR,
        "runs_dir": DEFAULT_RUNS_DIR,
        "reports_dir": DEFAULT_REPORTS_DIR,
        "iters": 400,
        "steps_per_eval": 50,
        "save_every": 50,
        "early_stop_patience": 1,
        "max_seq_length": 1024,
        "batch_size": 1,
        "val_batches": -1,
        "grad_accumulation_steps": 4,
        "grad_checkpoint": False,
        "optimizer": "adamw",
        "seed": DEFAULT_SEED,
        "sweep": [],  # populated by user config
    }


def save_run_config(run_dir: pathlib.Path, cfg: dict) -> pathlib.Path:
    p = run_dir / "lora_config.yaml"
    with open(p, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)
    return p


# ---------------------------------------------------------------------------
# Stage 0 — Training with active early stopping
# ---------------------------------------------------------------------------


def _write_train_config(config: dict) -> str:
    """
    Write a per-run YAML config file in the format MLX expects.
    LoRA hyperparameters go inside the 'lora_parameters' nested dict.
    Returns the path so the caller can log it (optional).
    """
    path = pathlib.Path(config["adapter_path"]).parent / "_mlx_train_config.yaml"
    train_cfg = {
        "model": config["model"],
        "data": config["data_dir"],
        "adapter_path": config["adapter_path"],
        "iters": config["iters"],
        "steps_per_eval": config["steps_per_eval"],
        "save_every": config["save_every"],
        "num_layers": config["num_layers"],
        "batch_size": config["batch_size"],
        "learning_rate": config["learning_rate"],
        "max_seq_length": config["max_seq_length"],
        "val_batches": config.get("val_batches", -1),
        "optimizer": config.get("optimizer", "adamw"),
        "seed": config.get("seed", DEFAULT_SEED),
        "grad_accumulation_steps": config.get("grad_accumulation_steps", 1),
        "grad_checkpoint": config.get("grad_checkpoint", False),
        "mask_prompt": config.get("mask_prompt", False),
        "steps_per_report": config.get("steps_per_report", 10),
    }
    # LoRA/DoRA parameters must be nested under lora_parameters
    if config["fine_tune_type"] in ("lora", "dora"):
        train_cfg["lora_parameters"] = {
            "rank": config.get("rank", 8),
            "scale": config.get("scale", 20.0),
            "dropout": config.get("dropout", 0.0),
        }
    with open(path, "w") as f:
        yaml.dump(train_cfg, f, default_flow_style=False)
    return str(path)


def _build_lora_train_cmd(config: dict) -> list[str]:
    """Build the CLI command for mlx_lm.lora --train via YAML config."""
    config_path = _write_train_config(config)
    return [
        sys.executable, "-m", "mlx_lm.lora",
        "--train", "-c", config_path,
    ]


def _parse_training_line(line: str):
    """Parse a stripped training-output line.
    Returns (step, event_type, value) or None.
    event_type: 'train', 'val', 'save'
    value: float (loss) or str (filename)
    """
    stripped = line.strip()
    if not stripped:
        return None

    m = _RE_VAL_STEP.match(line)
    if m:
        return int(m.group(1)), "val", float(m.group(2))

    m = _RE_SAVE_STEP.match(line)
    if m:
        return int(m.group(1)), "save", m.group(2).strip()

    m = _RE_TRAIN_LOSS.match(line)
    if m:
        return int(m.group(1)), "train", float(m.group(2))

    return None


def _load_existing_results(experiments: list[dict]) -> list[dict]:
    """Parse existing train.log files to extract best_val_loss and related metrics."""
    all_results: list[dict] = []
    for exp in experiments:
        run_name = exp.get("run_name", "unnamed")
        run_dir = pathlib.Path(exp["adapter_path"]).parent
        log_path = run_dir / "train.log"

        result = {
            "run_name": run_name,
            "best_step": None,
            "best_val_loss": None,
            "stopped_early": False,
            "final_status": "unknown",
            "test_loss": None,
            "test_ppl": None,
            "base_ppl": None,
            "control_pass_rate": None,
            "generation_tps": None,
            "peak_memory_mb": None,
        }

        if log_path.exists():
            best_val_loss = float("inf")
            best_step = 0
            climb_count = 0
            early_stop_step = None

            for line in log_path.read_text().splitlines():
                clean = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", line)
                parsed = _parse_training_line(clean)
                if parsed is None:
                    continue
                step, event, value = parsed

                if event == "val":
                    if value < best_val_loss:
                        best_val_loss = value
                        best_step = step
                        climb_count = 0
                    else:
                        climb_count += 1
                        if climb_count >= 2:  # patience heuristic
                            early_stop_step = step

            if early_stop_step is not None and best_val_loss < float("inf"):
                result["best_step"] = best_step
                result["best_val_loss"] = best_val_loss
                result["stopped_early"] = True
                result["final_status"] = "early_stop"
            elif best_val_loss < float("inf"):
                result["best_step"] = best_step
                result["best_val_loss"] = best_val_loss
                result["stopped_early"] = False
                result["final_status"] = "completed"
        else:
            print(f"  [WARN] No train.log for {run_name}, skipping.")

        all_results.append(result)
    return all_results


# ---------------------------------------------------------------------------
# Eval results persistence (shared across stages)
# ---------------------------------------------------------------------------

_EVAL_RESULTS_PATH = "eval_results.json"
_GEN_RESULTS_PATH = "generation_results.jsonl"


def _save_eval_results(results: dict, reports_dir: str) -> None:
    """Persist eval results to disk so bench stage can read them."""
    path = pathlib.Path(reports_dir) / _EVAL_RESULTS_PATH
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)


def _load_eval_results(reports_dir: str) -> dict:
    """Load cached eval results from disk, or return empty dict."""
    path = pathlib.Path(reports_dir) / _EVAL_RESULTS_PATH
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass
    return {"base_scores": {}, "top3_scores": {}, "deltas": {}}


def _save_generation_results(generations: list[dict], reports_dir: str) -> None:
    """Persist generation results so bench stage can read them."""
    path = pathlib.Path(reports_dir) / _GEN_RESULTS_PATH
    with open(path, "w") as f:
        for entry in generations:
            f.write(json.dumps(entry) + "\n")


def _load_generation_metrics(gen_path: pathlib.Path, config: dict) -> None:
    """Parse a run's generations.jsonl for control_pass_rate and gen TPS."""
    try:
        lines = gen_path.read_text().strip().splitlines()
        if not lines:
            return
        entries = [json.loads(l) for l in lines if l.strip()]
        # Find the last control check entry (it has 'passed' key)
        for entry in reversed(entries):
            if "passed" in entry:
                pass_count = sum(1 for e in entries if "passed" in e and e["passed"])
                total = sum(1 for e in entries if "passed" in e)
                config["control_pass_rate"] = f"{pass_count}/{total}"
                break
        # Try to extract generation_tps from a control entry that has it
        for entry in entries:
            if "generation_tps" in entry:
                config["generation_tps"] = entry["generation_tps"]
                break
    except Exception:
        pass


def stage_train(config: dict, dry_run: bool, force: bool, patience: int = 1) -> dict:
    """Run MLX LoRA training with active early stopping."""
    run_name = config.get("run_name", "unnamed")
    run_dir = pathlib.Path(config["adapter_path"]).parent
    log_path = run_dir / "train.log"
    completed_marker = run_dir / ".completed"

    if completed_marker.exists() and not force:
        print(f"  [SKIP] {run_name} already completed. Pass --force to re-run.")
        return {
            "best_step": None, "best_val_loss": None,
            "stopped_early": False, "final_status": "skipped",
            "train_log_path": str(log_path),
        }

    print(f"\n{'='*60}")
    print(f"  STAGE 0 — Training: {run_name}")
    print(f"{'='*60}")

    cmd = _build_lora_train_cmd(config)

    if dry_run:
        print(f"  [DRY-RUN] Would execute:\n    {' '.join(cmd)}")
        completed_marker.touch()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("")
        return {
            "best_step": 0, "best_val_loss": 0.0,
            "stopped_early": False, "final_status": "dry_run",
            "train_log_path": str(log_path),
        }

    log_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    best_step = 0
    best_adapter_file: str | None = None
    climb_count = 0
    saver_step_map: dict[int, str] = {}  # step -> filename

    with open(log_path, "w", buffering=1) as log_fh:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
            universal_newlines=True,
        )

        try:
            while True:
                raw = proc.stdout.readline()
                if not raw:
                    break
                line = raw.rstrip("\n\r")

                log_fh.write(line + "\n")
                log_fh.flush()
                clean = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", line)
                print(f"  {clean}")

                parsed = _parse_training_line(clean)
                if parsed is None:
                    continue

                step, event, value = parsed

                if event == "val":
                    if value < best_val_loss:
                        best_val_loss = value
                        best_step = step
                        climb_count = 0
                        # Find latest saved adapter up to this step
                        for ss in sorted(saver_step_map.keys()):
                            if ss <= step:
                                best_adapter_file = saver_step_map[ss]
                    else:
                        climb_count += 1
                        print(f"  [EARLY-STOP CANDIDATE] Val loss {value:.4f} >= "
                              f"best {best_val_loss:.4f} "
                              f"(patience {patience}, {climb_count}/{patience})")
                        if climb_count >= patience:
                            print(f"  [EARLY STOP] Terminating at iter {step}. "
                                  f"Best val loss {best_val_loss:.4f} at step {best_step}.")
                            proc.terminate()
                            try:
                                proc.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                                proc.wait()
                            break

                elif event == "save":
                    saver_step_map[step] = value.strip()

        except KeyboardInterrupt:
            print("\n  [INTERRUPT] User pressed Ctrl+C.")
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

        proc.wait()

    # Promote best checkpoint to adapters.safetensors
    adapters_target = run_dir / "adapters.safetensors"
    if best_adapter_file and best_step > 0:
        src = run_dir / best_adapter_file
        if src.exists():
            shutil.copy2(src, adapters_target)
            print(f"  [CHECKPOINT] Promoted {best_adapter_file} -> adapters.safetensors")
        else:
            step_str = f"{best_step:07d}_adapters.safetensors"
            src2 = run_dir / step_str
            if src2.exists():
                shutil.copy2(src2, adapters_target)
                print(f"  [CHECKPOINT] Promoted {step_str} -> adapters.safetensors")
            else:
                print(f"  [WARN] Best checkpoint file not found: {src}")

    completed_marker.touch()

    iters = config.get("iters", 999999)
    result = {
        "best_step": best_step,
        "best_val_loss": best_val_loss,
        "stopped_early": best_step != iters,
        "final_status": "early_stop" if best_step != iters else "complete",
        "train_log_path": str(log_path),
    }
    return result


# ---------------------------------------------------------------------------
# Stage 1 — Domain perplexity (custom local implementation)
# ---------------------------------------------------------------------------


def _compute_perplexity_local(model_path: str, adapter_path: str | None,
                              test_path: str, max_seq_length: int,
                              seed: int, num_samples: int) -> dict[str, float]:
    """
    Compute perplexity locally by loading the model, tokenizing samples,
    and averaging cross-entropy loss.  Returns {loss, ppl}.
    """
    if mx is None:
        print("  [WARN] mlx.core not available. Skipping local perplexity.")
        return {}

    import numpy as np

    try:
        import mlx_lm
        model, tokenizer = mlx_lm.load(
            model_path,
            adapter_path=adapter_path,
            tokenizer_config={"trust_remote_code": True},
        )
    except Exception as e:
        print(f"  [WARN] Could not load model for perplexity: {e}")
        return {}

    # Load test data
    entries: list[dict] = []
    with open(test_path) as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))

    rng = random.Random(seed)
    sampled = rng.sample(entries, min(num_samples, len(entries)))

    losses: list[float] = []
    total_tokens = 0

    try:
        from mlx.nn import losses as nn_losses
    except ImportError:
        import mlx.nn.losses as nn_losses

    for entry in sampled:
        messages = entry.get("messages", [])
        if len(messages) < 2:
            continue
        # Build prompt from user messages, target is assistant response
        prompt_parts = [m["content"] for m in messages if m.get("role") == "user"]
        response_text = next(
            (m.get("content", "") for m in messages if m.get("role") == "assistant"), ""
        )
        if not response_text:
            continue

        text = "\n".join(prompt_parts) + response_text
        tokens = tokenizer.encode(text, max_tokens=max_seq_length)
        if len(tokens) < 2:
            continue

        # Forward pass with logits for every position
        inp = mx.array(tokens[:-1]).reshape(1, -1)
        target = mx.array(tokens[1:]).reshape(1, -1)

        logits = model(inp)
        # Cross-entropy loss via mlx.nn.losses (returns per-token losses, mean them)
        loss_arr = nn_losses.cross_entropy(logits, target)
        losses.append(float(loss_arr.mean()))
        total_tokens += len(tokens) - 1

    if losses:
        avg_loss = float(np.mean(losses))
        return {"loss": round(avg_loss, 4), "ppl": round(math.exp(avg_loss), 4)}
    return {}


def _generate_test_data(data_dir: str) -> pathlib.Path:
    """Create a held-out test.jsonl if it doesn't exist."""
    p = pathlib.Path(data_dir)
    test_path = p / "test.jsonl"
    if test_path.exists():
        return test_path

    lines: list[dict] = []
    for src in [p / "valid.jsonl", p / "train.jsonl"]:
        if src.exists():
            with open(src) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        lines.append(json.loads(line))

    if not lines:
        print("  [WARN] No data files found. Creating synthetic test.jsonl.")
        for i in range(5):
            lines.append({
                "messages": [
                    {"role": "user", "content": f"Test prompt {i}"},
                    {"role": "assistant", "content": f"Test response {i}"},
                ]
            })

    # Last 10% as test (or first 10% if small)
    split_idx = max(1, len(lines) // 10)
    test_lines = lines[-split_idx:] if split_idx < len(lines) else lines[:split_idx]

    with open(test_path, "w") as f:
        for entry in test_lines:
            f.write(json.dumps(entry) + "\n")

    print(f"  [INFO] Created {test_path} with {len(test_lines)} samples.")
    return test_path


def stage_test(config: dict, dry_run: bool, num_test_samples: int = 50) -> dict:
    """Run domain perplexity on base and adapter (local computation)."""
    run_name = config.get("run_name", "unnamed")
    adapters_file = config["adapter_path"]
    run_dir = pathlib.Path(adapters_file).parent
    test_data = _generate_test_data(config["data_dir"])

    if dry_run:
        print(f"  [DRY-RUN] Would test perplexity for {run_name}")
        return {
            "run_name": run_name, "test_loss": None, "test_ppl": None,
            "base_loss": None, "base_ppl": None,
        }

    if not pathlib.Path(adapters_file).exists():
        print(f"  [ERROR] {adapters_file} not found. Run stage train first.")
        return {"run_name": run_name, "test_loss": None, "test_ppl": None}

    model_path = config["model"]
    max_seq = config.get("max_seq_length", 1024)
    seed = config.get("seed", DEFAULT_SEED)
    results: dict = {"run_name": run_name}

    for label, apath in [("base", None), ("adapter", adapters_file)]:
        print(f"\n  STAGE 1 — {label} perplexity")
        metrics = _compute_perplexity_local(model_path, apath, str(test_data),
                                            max_seq, seed, num_test_samples)
        if metrics:
            results[f"{label}_loss"] = metrics["loss"]
            results[f"{label}_ppl"] = metrics["ppl"]
            print(f"  {label}: loss={metrics['loss']:.4f}, perplexity={metrics['ppl']:.4f}")
        else:
            results[f"{label}_loss"] = None
            results[f"{label}_ppl"] = None
            print(f"  [WARN] Could not compute {label} perplexity.")

    return results


# ---------------------------------------------------------------------------
# Stage 2 — Fuse + lm-eval (top 3 only)
# ---------------------------------------------------------------------------


def _build_fuse_cmd(model_path: str, adapter_path: str, save_path: str) -> list[str]:
    return [
        sys.executable, "-m", "mlx_lm.fuse",
        "--model", model_path,
        "--adapter-path", adapter_path,
        "--save-path", save_path,
    ]


def _parse_lmeval_output(output: str) -> dict[str, float]:
    """Parse lm-eval harness output (JSON or text table) for benchmark scores.

    Returns a flat dict like {"arc_easy_acc": 0.7, "arc_easy_acc_norm": 0.75,
                              "hellaswag_acc": 0.4}.
    """
    import json as _json

    scores: dict[str, float] = {}

    # 1) Try to extract JSON objects from output — mlx_lm.evaluate prints
    #    "Results:" followed by one or more JSON objects (one per task).
    for block in output.split("Results:"):
        block_text = block.strip()
        # Extract the task name if present
        task_name = None
        for i in range(len(block_text), 0, -1):
            try:
                obj = _json.loads(block_text[:i])
                if isinstance(obj, dict):
                    task_name = obj.get("name")
                _extract_scores_from_obj(obj, task_name, scores)
                break
            except _json.JSONDecodeError:
                continue

    # 2) If JSON found nothing, fall back to text table parsing
    if not scores:
        for line in output.splitlines():
            clean = line.strip()
            if not clean:
                continue

            # Pattern: "  task_name     value"  (tabular)
            m = re.match(r"\S+\s+(\w+)\s+([\d.]+)%?", clean)
            if m:
                try:
                    val = float(m.group(2))
                    scores[m.group(1)] = val / 100 if val > 1 else val
                except ValueError:
                    pass

            # Pattern: {"task": {"key": val}}
            m2 = re.search(r"\{['\"]?(\w+)['\"]?\s*:\s*\{[^}]*(['\"]?)(\w+)\2\s*:\s*([\d.]+)\}", clean)
            if m2:
                val = float(m2.group(4))
                if m2.group(1) not in scores:
                    scores[m2.group(1)] = val

        # Final fallback: any key: value pattern
        if not scores:
            for line in output.splitlines():
                m3 = re.match(r"(\w+(?:_\w+)*):\s*([\d.]+)", line.strip())
                if m3:
                    try:
                        val = float(m3.group(2))
                        if 0 <= val <= 100:
                            scores[m3.group(1)] = val / 100 if val > 1 else val
                    except ValueError:
                        pass

    return scores


def _extract_scores_from_obj(obj: dict, task_name: str | None, scores: dict[str, float]) -> None:
    """Extract metric scores from an lm-eval result dict (recursively).

    Keys are prefixed with the task name to avoid collisions across tasks.
    """
    prefix = f"{task_name}_" if task_name else ""
    if isinstance(obj, dict):
        for key, val in obj.items():
            if isinstance(val, (int, float)):
                key_base = key.split(",none")[0] if ",none" in key else key
                if key_base not in ("name", "alias", "sample_len"):
                    full_key = f"{prefix}{key_base}" if prefix else key_base
                    if 0 <= val <= 1:
                        scores[full_key] = val
            elif isinstance(val, dict):
                _extract_scores_from_obj(val, task_name, scores)


def _run_eval(model_path: str, benchmarks: list[str], limit: int, seed: int) -> dict[str, float]:
    """Run lm-eval on a model and return dict of task -> score."""
    if not _LMEVAL_AVAILABLE:
        print(f"  [WARN] lm-eval not available. Skipping evaluation.")
        return {}

    # Use mlx_lm CLI dispatch: "python -m mlx_lm evaluate --tasks ..."
    # (note: space between mlx_lm and evaluate, NOT a dot)
    cmd = [
        sys.executable, "-m", "mlx_lm", "evaluate",
        "--model", model_path,
    ]
    # Each task is a separate argument (--tasks takes nargs="+")
    cmd.extend(["--tasks", *benchmarks])
    cmd.extend(["--limit", str(limit), "--seed", str(seed)])

    print(f"  Running: {' '.join(cmd)}")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        print(f"  [ERROR] Evaluation timed out.")
        return {}

    if proc.returncode != 0:
        err_msg = proc.stderr[:500] if proc.stderr else "(no stderr)"
        print(f"  [ERROR] Evaluation failed with exit code {proc.returncode}: {err_msg}")
        return {}

    output = proc.stdout + proc.stderr
    scores = _parse_lmeval_output(output)
    if not scores:
        print(f"  [WARN] Could not parse evaluation output (first 300 chars: {repr(output[:300])})")
    for task, score in scores.items():
        print(f"    {task}: {score:.4f}")
    return scores


def stage_eval_top3(
    top3_configs: list[dict], base_model: str,
    benchmarks: list[str], limit: int, dry_run: bool,
) -> dict:
    """Fuse and evaluate the top 3 adapters (plus one-time base eval)."""
    if not top3_configs:
        print("  [SKIP] No top 3 to evaluate.")
        return {"base_scores": {}, "top3_scores": {}, "deltas": {}}

    print(f"\n{'='*60}")
    print(f"  STAGE 2 — Fuse & Evaluate (top 3)")
    print(f"{'='*60}")

    results: dict = {"base_scores": {}, "top3_scores": {}, "deltas": {}}

    # One-time base evaluation
    if dry_run:
        print(f"  [DRY-RUN] Would evaluate base model: {base_model}")
        for c in top3_configs:
            fused = pathlib.Path(c["adapter_path"]).parent / "fused"
            print(f"  [DRY-RUN] Would fuse {c['adapter_path']} -> {fused}")
        return results

    print(f"\n  Evaluating base model ({base_model})...")
    base_scores = _run_eval(base_model, benchmarks, limit, seed=42)
    results["base_scores"] = base_scores

    if not base_scores:
        print("  [WARN] Could not get base scores. Skipping delta calculation.")
        return results

    # Evaluate each top-3 adapter
    for cfg in top3_configs:
        run_name = cfg.get("run_name", "unknown")
        adapter_path = cfg["adapter_path"]
        fused_dir = pathlib.Path(adapter_path).parent / "fused"

        print(f"\n  Fusing {run_name} into {fused_dir}...")
        fuse_cmd = _build_fuse_cmd(base_model, adapter_path, str(fused_dir))
        print(f"  {' '.join(fuse_cmd)}")
        try:
            proc = subprocess.run(fuse_cmd, capture_output=True, text=True, timeout=600)
            if proc.returncode != 0:
                print(f"  [ERROR] Fuse failed for {run_name}: {proc.stderr[:200]}")
                continue
            print(f"  [OK] Fused.")
        except subprocess.TimeoutExpired:
            print(f"  [ERROR] Fuse timed out for {run_name}.")
            continue

        clear_mlx_state()

        print(f"  Evaluating fused {run_name}...")
        scores = _run_eval(str(fused_dir), benchmarks, limit, seed=42)
        results["top3_scores"][run_name] = scores

        # Compute deltas
        deltas = {}
        for task in scores:
            if task in base_scores:
                delta = scores[task] - base_scores[task]
                deltas[task] = round(delta, 4)
                flag = " ⚠️  CATASTROPHIC FORGETTING" if delta < -0.03 else ""
                print(f"    {task}: {delta:+.4f}{flag}")
        results["deltas"][run_name] = deltas

    return results


# ---------------------------------------------------------------------------
# Stage 3 — Qualitative generation (all adapters, no fuse needed)
# ---------------------------------------------------------------------------

CONTROL_PROMPTS = [
    {
        "name": "json_output",
        "description": "Valid JSON with specific keys",
        "prompt": "Respond ONLY with a valid JSON object containing exactly these keys: 'name', 'age', and 'city'. The name must be a string, age an integer, and city a string. No other text outside the JSON.",
        "checks": ["valid_json"],
    },
    {
        "name": "exact_word_count",
        "description": "Exactly 5 words",
        "prompt": "Write exactly 5 words. Nothing else. No greeting, no explanation, just the five words separated by spaces.",
        "checks": ["word_count_5"],
    },
    {
        "name": "python_function",
        "description": "Python function with no extra prose",
        "prompt": "Write a Python function called 'add' that takes two numbers and returns their sum. Output ONLY the function definition. No markdown, no comments, no extra text.",
        "checks": ["python_func"],
    },
    {
        "name": "multi_step_logic",
        "description": "Multi-step reasoning",
        "prompt": "I have 3 apples. I buy 2 more. Then I eat 1. How many apples do I have now? Explain your reasoning in exactly 3 sentences.",
        "checks": ["reasoning_3_sentences"],
    },
    {
        "name": "no_extra_prose",
        "description": "No conversational filler",
        "prompt": "What is 2 + 2? Answer with just the number.",
        "checks": ["just_number"],
    },
    {
        "name": "sentence_count",
        "description": "Exactly 2 sentences",
        "prompt": "Write exactly 2 sentences about the importance of sleep. Start with a capital letter and end with a period.",
        "checks": ["sentence_count_2"],
    },
]


def _generate_deterministic(
    model_path: str, prompt: str, adapter_path: str | None,
    max_tokens: int = 256, seed: int = 42,
) -> str | None:
    """Generate a response using mlx_lm.generate with temp=0 for determinism."""
    cmd = [
        sys.executable, "-m", "mlx_lm.generate",
        "--model", model_path,
        "--prompt", prompt,
        "--max-tokens", str(max_tokens),
        "--temp", "0.0",
        "--seed", str(seed),
        "--verbose",
    ]
    if adapter_path:
        cmd.extend(["--adapter-path", adapter_path])

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        output = proc.stdout + proc.stderr
        # Extract generated text after the prompt echo
        lines = output.splitlines()
        for i, line in enumerate(lines):
            if line.strip() in ("[Prompt]", "Prompt:"):
                for j in range(i + 1, len(lines)):
                    rest = lines[j].strip()
                    if rest.startswith("  model:") or rest.startswith("  adapter"):
                        continue
                    return rest
        # Fallback: last non-empty line
        for line in reversed(lines):
            if line.strip():
                return line.strip()
        return None
    except subprocess.TimeoutExpired:
        return None


def _generate_from_test_data(
    model_path: str, data_path: str, adapter_path: str | None,
    num_samples: int = 10, seed: int = 42,
) -> list[dict]:
    """Sample held-out prompts from test.jsonl and generate responses."""
    test_path = pathlib.Path(data_path) / "test.jsonl"
    if not test_path.exists():
        return []

    entries: list[dict] = []
    with open(test_path) as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))

    rng = random.Random(seed)
    sampled = rng.sample(entries, min(num_samples, len(entries)))

    results: list[dict] = []
    for i, entry in enumerate(sampled):
        messages = entry.get("messages", [])
        prompt_parts: list[str] = []
        reference = ""

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "assistant":
                reference = content
            if role == "user":
                prompt_parts.append(content)

        if not prompt_parts:
            prompt_parts = [messages[0]["content"]] if messages else [""]
            reference = messages[1]["content"] if len(messages) > 1 else ""

        prompt_str = "\n".join(prompt_parts)
        gen = _generate_deterministic(model_path, prompt_str, adapter_path, 512, seed)

        results.append({
            "index": i,
            "prompt": prompt_str,
            "reference": reference,
            "generated": gen or "(generation failed or timed out)",
        })

    return results


def _run_heuristic_checks(text: str | None, check_types: list[str]) -> dict[str, bool]:
    results: dict[str, bool] = {}
    if text is None:
        for ct in check_types:
            results[ct] = False
        return results

    for ct in check_types:
        if ct == "valid_json":
            results["valid_json"] = _check_json(text)
        elif ct == "word_count_5":
            results["word_count_5"] = _check_word_count(text, 5)
        elif ct == "python_func":
            results["python_func"] = _check_python_func(text)
        elif ct == "reasoning_3_sentences":
            results["reasoning_3_sentences"] = _check_sentence_count(text, 3) and _check_reasoning(text)
        elif ct == "just_number":
            results["just_number"] = _check_only_number(text)
        elif ct == "sentence_count_2":
            results["sentence_count_2"] = _check_sentence_count(text, 2)
        else:
            results[ct] = False
    return results


def _check_json(text: str) -> bool:
    try:
        obj = json.loads(text)
        return isinstance(obj, dict)
    except (json.JSONDecodeError, TypeError):
        return False


def _check_word_count(text: str, target: int) -> bool:
    return len(text.strip().split()) == target


def _check_python_func(text: str) -> bool:
    return "def " in text and "return" in text


def _check_sentence_count(text: str, target: int) -> bool:
    sentences = [s.strip() for s in re.split(r'[.!?]+', text.strip()) if s.strip()]
    return len(sentences) == target


def _check_reasoning(text: str) -> bool:
    reasoning_words = ["because", "so", "therefore", "since", "reason", "step", "first", "then"]
    return any(rw in text.lower() for rw in reasoning_words)


def _check_only_number(text: str) -> bool:
    return bool(re.match(r"^\d+(\.\d+)?$|^(two|four|two)$", text.strip().lower()))


def stage_generate(config: dict, dry_run: bool, num_test_samples: int = 10) -> dict:
    """Generate responses from test prompts and control prompts."""
    run_name = config.get("run_name", "unnamed")
    adapters_file = config["adapter_path"]
    run_dir = pathlib.Path(adapters_path := adapters_file).parent
    model_path = config["model"]
    data_dir = config.get("data_dir", DEFAULT_DATA_DIR)

    adapters_file_p = pathlib.Path(adapters_path)

    print(f"\n{'='*60}")
    print(f"  STAGE 3 — Qualitative Generation: {run_name}")
    print(f"{'='*60}")

    results: dict = {
        "run_name": run_name,
        "test_generations": [],
        "control_generations": [],
        "control_pass_rate": None,
    }

    if dry_run:
        print(f"  [DRY-RUN] Would generate {num_test_samples} test + {len(CONTROL_PROMPTS)} control responses.")
        return results

    generations: list[dict] = []

    if adapters_file_p.exists():
        # Test prompts
        print("\n  [TEST PROMPTS] Sampling from test data...")
        test_gens = _generate_from_test_data(model_path, data_dir, adapters_path, num_test_samples, DEFAULT_SEED)
        generations.extend(test_gens)
        print(f"    Generated {len(test_gens)} test responses.")

        # Control prompts with heuristic checks
        print("\n  [CONTROL PROMPTS] Running heuristic checks...")
        control_gens: list[dict] = []
        pass_count = 0
        for ctrl in CONTROL_PROMPTS:
            gen = _generate_deterministic(model_path, ctrl["prompt"], adapters_path, 256, DEFAULT_SEED)
            checks = _run_heuristic_checks(gen, ctrl["checks"])
            passed = all(checks.values())
            if passed:
                pass_count += 1
            gen_entry = {
                "control": ctrl["name"],
                "description": ctrl["description"],
                "prompt": ctrl["prompt"],
                "generated": gen or "(failed)",
                "checks": checks,
                "passed": passed,
            }
            control_gens.append(gen_entry)
            status = "PASS" if passed else "FAIL"
            print(f"    [{ctrl['name']}] {status} -> {checks}")
            generations.append(gen_entry)

        results["control_generations"] = control_gens
        results["control_pass_rate"] = f"{pass_count}/{len(CONTROL_PROMPTS)}"

    # Also generate from unfused base model for comparison
    print("\n  [BASELINE] Generating from unfused model...")
    base_gens = _generate_from_test_data(model_path, data_dir, None, num_test_samples, DEFAULT_SEED)
    for bg in base_gens:
        bg["model"] = "base"
    results["base_test_generations"] = base_gens
    results["test_generations"] = generations

    # Save generations
    gen_path = run_dir / "generations.jsonl"
    with open(gen_path, "w") as f:
        for g in generations:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    print(f"  [SAVED] {len(generations)} generations -> {gen_path}")

    return results


# ---------------------------------------------------------------------------
# Stage 4 — Benchmark (top 3 only)
# ---------------------------------------------------------------------------


def _build_benchmark_cmd(model_path: str, prompt_tokens: int = 256,
                         gen_tokens: int = 256, trials: int = 3) -> list[str]:
    return [
        sys.executable, "-m", "mlx_lm.benchmark",
        "--model", model_path,
        "--prompt-tokens", str(prompt_tokens),
        "--generation-tokens", str(gen_tokens),
        "--num-trials", str(trials),
        "--batch-size", "1",
    ]


def _parse_benchmark_output(output: str) -> dict[str, float]:
    """Parse mlx_lm.benchmark output for key metrics."""
    metrics: dict[str, float] = {}
    patterns = [
        (r"Prompt\s*tps\s*[=:]\s*([\d.]+)", "prompt_tps"),
        (r"Generation\s*tps\s*[=:]\s*([\d.]+)", "generation_tps"),
        (r"Peak\s*memory\s*[=:]\s*([\d.]+)\s*(MB|GB|TB)", "peak_memory"),
        (r"avg_prompt_tps\s*[:=]\s*([\d.]+)", "prompt_tps"),
        (r"avg_generate_tps\s*[:=]\s*([\d.]+)", "generation_tps"),
        (r"peak_memory_usage\s*[:=]\s*([\d.]+)", "peak_memory"),
    ]
    for pat, key in patterns:
        m = re.search(pat, output, re.IGNORECASE)
        if m:
            val = float(m.group(1))
            if "peak_memory" in key:
                # Check for GB suffix in the line
                if "GB" in output[max(0, m.end()-10):m.end()]:
                    val *= 1024
            if key not in metrics:  # keep first match (Averages line is last)
                metrics[key] = val

    # Handle the mlx_lm.benchmark actual output format:
    #   "Averages: prompt_tps=576.900, generation_tps=XXX, peak_memory=XXX"
    avg_match = re.search(r"Averages:\s+(.+)", output)
    if avg_match:
        avg_line = avg_match.group(1)
        for kv in avg_line.split(", "):
            m = re.match(r"(\w+)=(\d+\.?\d*)", kv.strip())
            if m:
                key, val = m.group(1), float(m.group(2))
                if key not in metrics:  # only fill if parser didn't find it
                    metrics[key] = val

    # Handle individual trial output: "Trial 1:  prompt_tps=576.900, ..."
    for m in re.finditer(r"Trial \d+:\s+(.+)", output):
        trial_line = m.group(1)
        for kv in trial_line.split(", "):
            m2 = re.match(r"(\w+)=(\d+\.?\d*)", kv.strip())
            if m2:
                key, val = m2.group(1), float(m2.group(2))
                if key not in metrics:
                    metrics[key] = val

    return metrics


def stage_bench_top3(
    top3_configs: list[dict], base_model: str, dry_run: bool,
) -> dict:
    """Benchmark the top 3 adapters (fused) only."""
    if not top3_configs:
        print("  [SKIP] No top 3 to benchmark.")
        return {"top3_bench": {}}

    print(f"\n{'='*60}")
    print(f"  STAGE 4 — Benchmark (top 3)")
    print(f"{'='*60}")

    results: dict = {"top3_bench": {}}

    if dry_run:
        for c in top3_configs:
            fused = pathlib.Path(c["adapter_path"]).parent / "fused"
            cmd = _build_benchmark_cmd(str(fused))
            print(f"  [DRY-RUN] Would benchmark {c['run_name']}: {' '.join(cmd)}")
        return results

    for cfg in top3_configs:
        run_name = cfg.get("run_name", "unknown")
        fused_dir = pathlib.Path(cfg["adapter_path"]).parent / "fused"

        if not fused_dir.exists():
            print(f"  [SKIP] {fused_dir} not found for {run_name}.")
            continue

        print(f"\n  Benchmarking {run_name} (fused)...")
        cmd = _build_benchmark_cmd(str(fused_dir))
        print(f"  {' '.join(cmd)}")

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            print(f"  [ERROR] Benchmark timed out for {run_name}.")
            continue

        metrics = _parse_benchmark_output(proc.stdout)
        results["top3_bench"][run_name] = metrics
        for key, val in metrics.items():
            if "memory" in key:
                print(f"    {key}: {val:.1f} MB")
            else:
                print(f"    {key}: {val:.1f}")
        # Also update the experiment config so leaderboard can pick it up.
        cfg["generation_tps"] = metrics.get("generation_tps")
        cfg["peak_memory_mb"] = metrics.get("peak_memory")

    return results


# ---------------------------------------------------------------------------
# Stage 5 — Cleanup
# ---------------------------------------------------------------------------


def _dir_size(path: pathlib.Path) -> int:
    total = 0
    try:
        for f in path.rglob("*"):
            if f.is_file():
                total += f.stat().st_size
    except (PermissionError, OSError):
        pass
    return total


def prune_checkpoints(run_dir: pathlib.Path, keep_all: bool = False) -> None:
    """Delete intermediate checkpoint files, keeping only adapters.safetensors."""
    if keep_all:
        return
    for f in run_dir.glob("*_adapters.safetensors"):
        if f.name == "adapters.safetensors":
            continue
        f.unlink()
        print(f"  [PRUNE] Deleted {f.name}")


def stage_cleanup(runs_dir: str, keep_fused: bool = False, keep_all_checkpoints: bool = False) -> dict:
    """Scan runs directory and remove fused models, intermediate checkpoints, cache."""
    runs_path = pathlib.Path(runs_dir)
    if not runs_path.exists():
        print(f"[INFO] Runs directory {runs_path} does not exist.")
        return {"total_bytes_reclaimed": 0, "details": []}

    print(f"\n{'='*60}")
    print(f"  STAGE 5 — Cleanup")
    print(f"{'='*60}")

    total_reclaimed = 0
    details: list[str] = []

    for run_dir in sorted(runs_path.iterdir()):
        if not run_dir.is_dir():
            continue

        print(f"\n  Processing: {run_dir.name}")
        deleted_count = 0

        # Delete fused/ directory (unless --keep-fused)
        fused_dir = run_dir / "fused"
        if fused_dir.exists():
            if keep_fused:
                details.append(f"  [KEEP] {fused_dir}/")
            else:
                size = _dir_size(fused_dir)
                shutil.rmtree(fused_dir)
                total_reclaimed += size
                details.append(f"  [DELETE] {fused_dir}/ ({size / 1e6:.1f} MB)")
                deleted_count += 1

        # Delete intermediate checkpoint files
        if not keep_all_checkpoints:
            for f in run_dir.glob("*_adapters.safetensors"):
                if f.name == "adapters.safetensors":
                    continue
                size = f.stat().st_size
                f.unlink()
                total_reclaimed += size
                details.append(f"  [DELETE] {f.name} ({size / 1e3:.1f} KB)")
                deleted_count += 1

        print(f"    Deleted {deleted_count} item(s).")

    # Reclaim MLX system cache
    cache_dir = pathlib.Path.home() / ".cache" / "mlx"
    if cache_dir.exists():
        size = _dir_size(cache_dir)
        shutil.rmtree(cache_dir, ignore_errors=True)
        total_reclaimed += size
        details.append(f"  [DELETE] {cache_dir}/ ({size / 1e6:.1f} MB)")
        print(f"    Cleared MLX cache: {size / 1e6:.1f} MB")

    reclaimed_mb = total_reclaimed / (1024 * 1024)
    reclaimed_gb = reclaimed_mb / 1024

    print(f"\n{'='*60}")
    if reclaimed_gb > 0:
        print(f"  CLEANUP COMPLETE — Reclaimed {reclaimed_gb:.2f} GB ({reclaimed_mb:.0f} MB)")
    else:
        print("  CLEANUP COMPLETE — Nothing to reclaim.")
    print(f"{'='*60}")

    return {"total_bytes_reclaimed": total_reclaimed, "details": details,
            "reclaimed_gb": round(reclaimed_gb, 2), "reclaimed_mb": round(reclaimed_mb, 0)}


# ---------------------------------------------------------------------------
# Winner selection helpers
# ---------------------------------------------------------------------------


def _preselect_top3(all_results: list[dict], n: int = 3) -> list[dict]:
    """Pre-select top N by composite of best_val_loss + test_ppl."""
    ranked: list[tuple[float, dict]] = []
    for r in all_results:
        val_loss = r.get("best_val_loss")
        test_ppl = r.get("test_ppl")
        if val_loss is not None and test_ppl is not None:
            # Normalize: val_loss (0-3) and ppl (1-50)
            score = val_loss + (test_ppl / 50)
            ranked.append((score, r))
        else:
            # No metrics yet — put at end
            ranked.append((float("inf"), r))

    ranked.sort(key=lambda x: x[0])
    top3 = [r for _, r in ranked[:n]]

    has_real = any(math.isfinite(x[0]) for x in ranked)
    if has_real:
        print(f"\n  [TOP {n}] Pre-selected by val_loss + test_ppl:")
        for i, (score, r) in enumerate(ranked[:n]):
            print(f"    #{i+1} {r.get('run_name', '?')}: composite={score:.4f}")
    return top3


def _final_winner(all_results: list[dict], eval_results: dict, bench_results: dict) -> str | None:
    """Final winner selection: composite of val_loss, test_ppl, eval accuracy, gen TPS."""
    top3 = eval_results.get("top3_scores", {})
    if not top3:
        # Fallback: pre-select
        return _preselect_top3(all_results, 1)[0].get("run_name") if all_results else None

    candidates: list[tuple[float, str]] = []
    for run_name, scores in top3.items():
        # Average accuracy across tasks — only acc/acc_norm, not stderr
        acc_vals = [v for k, v in scores.items()
                    if isinstance(v, (int, float))
                    and 0 <= v <= 1
                    and ("_acc" in k or "_acc_norm" in k)]
        avg_acc = sum(acc_vals) / len(acc_vals) if acc_vals else 0

        # Find corresponding run in all_results
        run_data = None
        for r in all_results:
            if r.get("run_name") == run_name:
                run_data = r
                break

        if not run_data:
            continue

        val_loss = run_data.get("best_val_loss") or 2.0
        test_ppl = run_data.get("test_ppl") or 10.0
        bench = bench_results.get("top3_bench", {}).get(run_name, {})
        gen_tps = bench.get("generation_tps", 0) or 100

        # Composite: lower is better for loss/ppl, higher is better for acc/tps
        # Normalize to 0-1 range, then invert for loss/ppl
        acc_score = avg_acc  # 0-1, higher is better
        loss_score = 1 - min(val_loss / 3, 1)  # normalize to 0-1, higher is better
        ppl_score = 1 - min(test_ppl / 50, 1)  # normalize to 0-1, higher is better
        tps_score = min(gen_tps / 300, 1)  # normalize to 0-1, higher is better

        composite = acc_score * 0.40 + loss_score * 0.20 + ppl_score * 0.20 + tps_score * 0.20
        candidates.append((composite, run_name))

    if not candidates:
        return _preselect_top3(all_results, 1)[0].get("run_name") if all_results else None

    candidates.sort(key=lambda x: x[0], reverse=True)
    winner = candidates[0][1]
    print(f"\n{'='*60}")
    print(f"  [WINNER] {winner}")
    print(f"{'='*60}")
    return winner


# ---------------------------------------------------------------------------
# Leaderboard generation
# ---------------------------------------------------------------------------


def compile_leaderboard(all_results: list[dict], eval_results: dict,
                        bench_results: dict, winner: str | None,
                        reports_dir: str) -> list[dict]:
    """Compile all metrics into CSV and Markdown leaderboard."""
    ensure_dir(pathlib.Path(reports_dir))

    rows: list[dict] = []
    base_scores = eval_results.get("base_scores", {})

    for r in all_results:
        run_name = r.get("run_name", "unknown")

        # Training metrics
        best_step = r.get("best_step")
        best_val_loss = r.get("best_val_loss")
        stopped_early = r.get("stopped_early", False)

        # Test metrics
        test_ppl = r.get("test_ppl")
        test_loss = r.get("test_loss")
        base_ppl = r.get("base_ppl")

        # Evaluation metrics (only top 3)
        top3_scores = eval_results.get("top3_scores", {})
        eval_scores = top3_scores.get(run_name, {})
        deltas = eval_results.get("deltas", {}).get(run_name, {})

        # Control metrics
        control_pass_rate = r.get("control_pass_rate")

        # Benchmark metrics (only top 3)
        top3_bench = bench_results.get("top3_bench", {})
        bench_metrics = top3_bench.get(run_name, {})
        gen_tps = bench_metrics.get("generation_tps", 0)
        peak_mem = bench_metrics.get("peak_memory", 0)

        # Composite score (for ranking)
        composite = _compute_composite(test_ppl, eval_scores, gen_tps, best_val_loss)

        row = {
            "run_name": run_name,
            "best_step": best_step if isinstance(best_step, int) else (int(best_step) if best_step else "N/A"),
            "stopped_early": stopped_early,
            "best_val_loss": round(best_val_loss, 4) if best_val_loss else "N/A",
            "test_ppl": round(test_ppl, 4) if test_ppl else "N/A",
            "test_loss": round(test_loss, 4) if test_loss else "N/A",
            "base_ppl": round(base_ppl, 4) if base_ppl else "N/A",
            "control_pass_rate": control_pass_rate or "N/A",
            "generation_tps": round(gen_tps, 1) if gen_tps else "N/A",
            "peak_memory_mb": round(peak_mem, 0) if peak_mem else "N/A",
            "composite_score": round(composite, 2),
            "_eval_scores": eval_scores,
            "_deltas": deltas,
            "_is_winner": run_name == winner,
        }
        rows.append(row)

    # Sort by composite score descending
    rows.sort(key=lambda x: x["composite_score"] if isinstance(x["composite_score"], (int, float)) else 0, reverse=True)

    # Write CSV
    csv_path = pathlib.Path(reports_dir) / "leaderboard.csv"
    csv_fields = [
        "run_name", "best_step", "stopped_early", "best_val_loss",
        "test_ppl", "test_loss", "base_ppl", "control_pass_rate",
        "generation_tps", "peak_memory_mb", "composite_score",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"\n  [REPORT] CSV -> {csv_path}")

    # Write Markdown leaderboard
    md_path = pathlib.Path(reports_dir) / "leaderboard.md"
    md_lines = [
        "# Sweep Leaderboard\n",
        f"*Generated {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n",
        "",
        "| Rank | Run | Best Step | Val Loss | Test PPL | Control Pass | Gen TPS | Peak Mem | Composite |",
        "|-----:|:----|----------:|---------:|---------:|-------------:|--------:|---------:|----------:|",
    ]

    for i, row in enumerate(rows, 1):
        star = " 🏆" if row.get("_is_winner") else ""
        md_lines.append(
            f"| {i} | `{row['run_name']}`{star} | {row['best_step']} | "
            f"{row['best_val_loss']} | {row['test_ppl']} | {row['control_pass_rate']} | "
            f"{row['generation_tps']} | {row['peak_memory_mb']} MB | {row['composite_score']} |"
        )

    # Evaluation deltas section
    md_lines.extend(["\n## Evaluation Deltas (Fused vs Baseline)\n", ""])
    md_lines.append("| Run | Task | Score | Baseline | Delta |")
    md_lines.append("|-----|:-----|------:|---------:|------:|")

    for row in rows:
        deltas = row.get("_deltas", {})
        for task, delta in sorted(deltas.items()):
            score_val = row.get("_eval_scores", {}).get(task, "N/A")
            base_val = base_scores.get(task, "N/A")
            delta_str = f"{delta:+.4f}" if isinstance(delta, float) else str(delta)
            flag = " ⚠️" if isinstance(delta, float) and delta < -0.03 else ""
            md_lines.append(
                f"| `{row['run_name']}` | {task} | {score_val} | {base_val} | {delta_str}{flag} |"
            )

    md_lines.append("")

    with open(md_path, "w") as f:
        f.write("\n".join(md_lines))
    print(f"  [REPORT] Markdown leaderboard -> {md_path}")

    # Generate side-by-side comparison report
    _generate_comparison_report(all_results, reports_dir)

    return rows


def _generate_comparison_report(all_results: list[dict], reports_dir: str) -> None:
    """Generate a side-by-side Markdown comparison of generations."""
    md_path = pathlib.Path(reports_dir) / "comparison.md"

    md_lines = [
        "# Generation Comparison Report\n",
        f"*Generated {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n",
        "",
    ]

    for r in all_results:
        run_name = r.get("run_name", "unknown")
        generations = r.get("test_generations", [])
        base_gens = r.get("base_test_generations", [])
        control_gens = r.get("control_generations", [])

        md_lines.append(f"\n## {run_name}\n")

        if control_gens:
            md_lines.append("### Control Prompts\n")
            for cg in control_gens:
                md_lines.append(f"#### `{cg.get('control', '')}` — {cg.get('description', '')}\n")
                prompt = cg.get('prompt', '')[:100]
                md_lines.append(f"- **Prompt:** {prompt}...\n")
                md_lines.append(f"- **Generated:** {cg.get('generated', '(none)')[:200]}...\n")
                checks = cg.get("checks", {})
                check_str = " | ".join(f"{k}: {'✓' if v else '✗'}" for k, v in checks.items())
                all_pass = all(checks.values()) if checks else False
                md_lines.append(f"- **Checks:** {check_str}\n")
                md_lines.append(f"- **Status:** {'✅ PASS' if all_pass else '❌ FAIL'}\n")

        if generations and base_gens:
            md_lines.append("\n### Test Prompts — Side-by-Side\n")
            for i, bg in enumerate(base_gens):
                test_gen = None
                for tg in generations:
                    if tg.get("index") == i:
                        test_gen = tg
                        break
                if not test_gen:
                    continue

                md_lines.append(f"#### Prompt {i+1}\n")
                md_lines.append(f"- **Prompt:** {test_gen.get('prompt', '')[:200]}\n")
                md_lines.append(f"- **Reference:** {test_gen.get('reference', '')[:200]}...\n")
                md_lines.append(f"- **Base model:** {bg.get('generated', '(none)')[:200]}...\n")
                md_lines.append(f"- **Adapted:** {test_gen.get('generated', '(none)')[:200]}...\n")
                md_lines.append("")

    md_lines.append("")

    with open(md_path, "w") as f:
        f.write("\n".join(md_lines))
    print(f"  [REPORT] Comparison -> {md_path}")


def _compute_composite(test_ppl: float | None, eval_scores: dict, gen_tps: float,
                       best_val_loss: float | None) -> float:
    """Compute composite score (higher = better)."""
    # Eval accuracy
    acc_vals = [v for v in eval_scores.values() if isinstance(v, (int, float)) and 0 <= v <= 1]
    eval_acc = (sum(acc_vals) / len(acc_vals) * 100) if acc_vals else 0

    # Gen TPS normalized
    gen_score = min(gen_tps / 300 * 100, 100) if gen_tps and gen_tps > 0 else 0

    # Inverse perplexity
    ppl_score = max(0, (1 - (test_ppl - 1) / 49) * 100) if test_ppl and test_ppl > 0 else 0

    # Inverse val loss
    loss_score = max(0, (1 - (best_val_loss or 3) / 3) * 100) if best_val_loss is not None else 0

    return eval_acc * 0.40 + gen_score * 0.20 + ppl_score * 0.20 + loss_score * 0.20


# ---------------------------------------------------------------------------
# Experiment builder
# ---------------------------------------------------------------------------


def build_experiments(sweep_cfg: dict, runs_dir: str, force: bool) -> list[dict]:
    """Build experiment configs from the sweep manifest."""
    experiments: list[dict] = []
    runs_path = pathlib.Path(runs_dir)

    model = sweep_cfg.get("model", DEFAULT_MODEL)
    data_dir = sweep_cfg.get("data_dir", DEFAULT_DATA_DIR)
    iters = sweep_cfg.get("iters", 400)
    steps_per_eval = sweep_cfg.get("steps_per_eval", 50)
    save_every = sweep_cfg.get("save_every", 50)
    max_seq_length = sweep_cfg.get("max_seq_length", 1024)
    batch_size = sweep_cfg.get("batch_size", 1)
    val_batches = sweep_cfg.get("val_batches", -1)
    grad_accumulation_steps = sweep_cfg.get("grad_accumulation_steps", 4)
    grad_checkpoint = sweep_cfg.get("grad_checkpoint", False)
    optimizer = sweep_cfg.get("optimizer", "adamw")
    seed = sweep_cfg.get("seed", DEFAULT_SEED)
    steps_per_report = sweep_cfg.get("steps_per_report", 10)
    mask_prompt = sweep_cfg.get("mask_prompt", False)

    for exp in sweep_cfg.get("sweep", []):
        name = exp.get("name", f"{exp.get('fine_tune_type', 'lora')}_r{exp.get('rank', 8)}")
        adapter_path = str(runs_path / name / "adapters")

        config = {
            "run_name": name,
            "model": model,
            "data_dir": data_dir,
            "adapter_path": adapter_path,
            "iters": iters,
            "steps_per_eval": steps_per_eval,
            "steps_per_report": steps_per_report,
            "save_every": save_every,
            "max_seq_length": max_seq_length,
            "batch_size": batch_size,
            "val_batches": val_batches,
            "grad_accumulation_steps": grad_accumulation_steps,
            "grad_checkpoint": grad_checkpoint,
            "optimizer": optimizer,
            "seed": seed,
            "mask_prompt": mask_prompt,
            "fine_tune_type": exp.get("fine_tune_type", "lora"),
            "num_layers": exp.get("num_layers", 16),
            "learning_rate": exp.get("learning_rate", 1e-5),
            "rank": exp.get("rank"),
            "scale": exp.get("scale"),
            "dropout": exp.get("dropout"),
        }

        run_dir = pathlib.Path(adapter_path).parent
        ensure_dir(run_dir)
        save_run_config(run_dir, config)

        completed_marker = run_dir / ".completed"
        config["already_completed"] = completed_marker.exists() and not force

        if config["already_completed"]:
            print(f"[SKIP] Experiment '{name}' already completed. Pass --force to re-run.")

        experiments.append(config)

    return experiments


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LoRA/DoRA sweep with early stopping, benchmarking, and cleanup.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              %(prog)s --stage all                  # Full sweep
              %(prog)s --stage train --force         # Re-run training only
              %(prog)s --stage cleanup               # Clean up old runs
              %(prog)s --stage all --num-test-samples 20 --patience 2
              %(prog)s --dry-run                     # Print commands without executing
        """),
    )

    parser.add_argument("--stage", type=str, default="all",
                        choices=["train", "test", "eval", "generate", "bench", "cleanup", "all"],
                        help="Stage to run (default: all)")
    parser.add_argument("--config", type=str, default=DEFAULT_SWEEP_CONFIG,
                        help="Path to sweep configuration YAML")
    parser.add_argument("--runs-dir", type=str, default=DEFAULT_RUNS_DIR,
                        help="Root directory for run artifacts")
    parser.add_argument("--reports-dir", type=str, default=DEFAULT_REPORTS_DIR,
                        help="Directory for reports")
    parser.add_argument("--model", type=str, default=None,
                        help="Override model path")
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR,
                        help="Directory with train/valid/test.jsonl")
    parser.add_argument("--iters", type=int, default=None,
                        help="Override training iterations")
    parser.add_argument("--steps-per-eval", type=int, default=None,
                        help="Override steps per evaluation")
    parser.add_argument("--save-every", type=int, default=None,
                        help="Override save interval")
    parser.add_argument("--num-test-samples", type=int, default=10,
                        help="Number of test prompts for qualitative eval")
    parser.add_argument("--patience", type=int, default=1,
                        help="Early stopping patience (default: 1)")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override batch size")
    parser.add_argument("--max-seq-length", type=int, default=None,
                        help="Override max sequence length")
    parser.add_argument("--bench-prompt-tokens", type=int, default=256,
                        help="Prompt token length for benchmark")
    parser.add_argument("--eval-benchmarks", type=str, default=None,
                        help="Comma-separated lm-eval tasks")
    parser.add_argument("--eval-limit", type=int, default=200,
                        help="Max samples per lm-eval benchmark")
    parser.add_argument("--keep-all-checkpoints", action="store_true",
                        help="Preserve intermediate checkpoint files")
    parser.add_argument("--keep-fused", action="store_true",
                        help="Preserve fused model directories")
    parser.add_argument("--force", action="store_true",
                        help="Force re-run even if previous run completed")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands without executing")
    parser.add_argument("--bench-trials", type=int, default=3,
                        help="Number of benchmark trials")

    args = parser.parse_args()

    # Load sweep config
    sweep_cfg = load_sweep_config(args.config)

    # CLI overrides
    if args.model:
        sweep_cfg["model"] = args.model
    if args.data_dir != DEFAULT_DATA_DIR:
        sweep_cfg["data_dir"] = args.data_dir
    if args.iters is not None:
        sweep_cfg["iters"] = args.iters
    if args.steps_per_eval is not None:
        sweep_cfg["steps_per_eval"] = args.steps_per_eval
    if args.save_every is not None:
        sweep_cfg["save_every"] = args.save_every
    if args.batch_size is not None:
        sweep_cfg["batch_size"] = args.batch_size
    if args.max_seq_length is not None:
        sweep_cfg["max_seq_length"] = args.max_seq_length
    if args.eval_benchmarks:
        sweep_cfg["eval_benchmarks"] = [s.strip() for s in args.eval_benchmarks.split(",")]
    if args.bench_trials is not None:
        sweep_cfg["bench_trials"] = args.bench_trials

    runs_dir = args.runs_dir
    reports_dir = args.reports_dir
    ensure_dir(pathlib.Path(runs_dir))
    ensure_dir(pathlib.Path(reports_dir))

    print(f"\n{'='*60}")
    print(f"  MLX LoRA/DoRA Sweep")
    print(f"  Config: {args.config}")
    print(f"  Stage: {args.stage}")
    print(f"  Model: {sweep_cfg['model']}")
    print(f"  Runs: {runs_dir}")
    print(f"  Reports: {reports_dir}")
    print(f"  Dry run: {args.dry_run}")
    print(f"{'='*60}\n")

    # Special case: cleanup-only stage
    if args.stage == "cleanup":
        result = stage_cleanup(runs_dir, keep_fused=args.keep_fused,
                               keep_all_checkpoints=args.keep_all_checkpoints)
        print(f"\nDone. Reclaimed: {result.get('reclaimed_gb', 0):.2f} GB")
        return

    # Build experiment list
    experiments = build_experiments(sweep_cfg, runs_dir, args.force)
    if not experiments:
        print("[ERROR] No experiments defined in sweep config.")
        sys.exit(1)

    # Benchmark parameters
    bench_trials = sweep_cfg.get("bench_trials", 3)
    bench_prompt_tokens = args.bench_prompt_tokens
    eval_benchmarks = sweep_cfg.get("eval_benchmarks", ["arc_easy", "hellaswag"])
    eval_limit = args.eval_limit

    all_results: list[dict] = []

    # -------------------------------------------------------------------
    # Phase 1: Train all -> Test perplexity all -> Select top 3
    # -------------------------------------------------------------------
    if args.stage in ("train", "test", "generate", "all"):
        # ---- Stage 0: Train all ----
        if args.stage in ("train", "all"):
            for exp in experiments:
                result = stage_train(exp, args.dry_run, args.force, patience=args.patience)
                exp["stage_train"] = result

                # Prune intermediate checkpoints
                if not args.dry_run:
                    prune_checkpoints(pathlib.Path(exp["adapter_path"]).parent,
                                      keep_all=args.keep_all_checkpoints)

        # ---- Stage 1: Test perplexity all ----
        if args.stage in ("test", "all"):
            for exp in experiments:
                result = stage_test(exp, args.dry_run, num_test_samples=50)
                exp["stage_test"] = result

        # ---- Pre-select top 3 ----
        # Merge stage results back into experiment dicts for _preselect_top3.
        for exp in experiments:
            st = exp.get("stage_train") or {}
            stest = exp.get("stage_test") or {}
            exp["best_val_loss"] = st.get("best_val_loss")
            exp["best_step"] = st.get("best_step")
            exp["stopped_early"] = st.get("stopped_early")
            exp["final_status"] = st.get("final_status")
            exp["test_ppl"] = stest.get("test_ppl")
            exp["test_loss"] = stest.get("test_loss")
            exp["base_ppl"] = stest.get("base_ppl")

        top3 = _preselect_top3(experiments, n=3)

        top3_names = {c.get("run_name") for c in top3}
        print(f"\n  Top 3 adapters for fusion/evaluation: {top3_names}")

    else:
        # Stage eval (or bench/generate) without train/test:
        # Load existing results from train logs and run test perplexity.
        print(f"\n{'='*60}")
        print(f"  Loading existing results from train logs")
        print(f"{'='*60}")
        existing = _load_existing_results(experiments)
        for exp, res in zip(experiments, existing):
            exp["best_val_loss"] = res["best_val_loss"]
            exp["best_step"] = res["best_step"]
            exp["stopped_early"] = res["stopped_early"]
            exp["final_status"] = res["final_status"]

        # Run test perplexity for any run that hasn't been tested yet.
        print(f"\n{'='*60}")
        print(f"  Running test perplexity on existing runs")
        print(f"{'='*60}")
        for exp in experiments:
            if exp.get("test_ppl") is None:
                result = stage_test(exp, args.dry_run, num_test_samples=50)
                exp["test_ppl"] = result.get("test_ppl")
                exp["test_loss"] = result.get("test_loss")
                exp["base_ppl"] = result.get("base_ppl")

        # Pre-select top 3 based on loaded + test results.
        top3 = _preselect_top3(experiments, n=3)

        top3_names = {c.get("run_name") for c in top3}
        print(f"\n  Top 3 adapters for fusion/evaluation: {top3_names}")

    # -------------------------------------------------------------------
    # Phase 2: Fuse + eval top 3 (plus one-time base eval)
    # -------------------------------------------------------------------
    eval_results: dict = {"base_scores": {}, "top3_scores": {}, "deltas": {}}
    winner: str | None = None

    if args.stage in ("eval", "all"):
        eval_results = stage_eval_top3(top3, sweep_cfg["model"], eval_benchmarks,
                                       eval_limit, args.dry_run)
        # Final winner selection
        bench_results_temp: dict = {"top3_bench": {}}
        if not args.dry_run:
            winner = _final_winner(experiments, eval_results, bench_results_temp)
        else:
            if top3:
                winner = top3[0].get("run_name")

        # Persist eval results so bench/generate stages can read them.
        if not args.dry_run:
            _save_eval_results(eval_results, reports_dir)

    # -------------------------------------------------------------------
    # Phase 3: Qualitative generation all
    # -------------------------------------------------------------------
    if args.stage in ("generate", "all"):
        for exp in experiments:
            if exp.get("already_completed") and not args.force:
                continue
            result = stage_generate(exp, args.dry_run, args.num_test_samples)
            exp["stage_generate"] = result

    # -------------------------------------------------------------------
    # Phase 4: Benchmark top 3
    # -------------------------------------------------------------------
    bench_results: dict = {"top3_bench": {}}
    if args.stage in ("bench", "all"):
        # Load cached eval results so the final leaderboard is complete.
        if not args.dry_run:
            eval_results = _load_eval_results(reports_dir)
            # Also load generation metrics from each run's generations.jsonl.
            for exp in experiments:
                gen_path = pathlib.Path(exp["adapter_path"]).parent / "generations.jsonl"
                if gen_path.exists():
                    _load_generation_metrics(gen_path, exp)
        bench_results = stage_bench_top3(top3, sweep_cfg["model"], args.dry_run)

        # Re-evaluate final winner now that we have bench data
        if not args.dry_run and winner and top3:
            winner = _final_winner(experiments, eval_results, bench_results)

    # -------------------------------------------------------------------
    # Phase 5: Cleanup (remove fused dirs unless --keep-fused)
    # -------------------------------------------------------------------
    if args.stage not in ("cleanup",) and not args.keep_fused and not args.dry_run:
        for cfg in top3:
            fused_dir = pathlib.Path(cfg["adapter_path"]).parent / "fused"
            if fused_dir.exists():
                print(f"  [CLEANUP] Removing {fused_dir}/")
                shutil.rmtree(fused_dir, ignore_errors=True)

    # -------------------------------------------------------------------
    # Phase 6: Leaderboard
    # -------------------------------------------------------------------
    if args.stage in ("eval", "bench", "all") and not args.dry_run:
        compile_leaderboard(experiments, eval_results, bench_results, winner, reports_dir)

    # Final cleanup run
    if args.stage == "all" and not args.dry_run:
        stage_cleanup(runs_dir, keep_fused=args.keep_fused,
                      keep_all_checkpoints=args.keep_all_checkpoints)

    print(f"\n{'='*60}")
    print(f"  DONE. Reports in {reports_dir}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
