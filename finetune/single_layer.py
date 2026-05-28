"""
finetune/single_layer.py
========================
Single-layer FFN sweep experiment (RQ2, Section 3.5.2).

For each layer L in SWEEP_LAYERS:
  1. Load fresh base model
  2. Freeze all parameters
  3. Unfreeze FFN (gate/up/down) at layer L only
  4. Train n_samples × 5 epochs
  5. Evaluate on held-out set
  6. Save delta (Δθ^L) as compressed .pt.gz
  7. Record score in sweep_results.json

Output structure:
  outputs/task_sweep/<model>_<task>_<lang>_n<N>/
    sweep_results.json
    delta_L<layer>.pt.gz    (one per sweep layer)
    sweep_figure.png

Usage (via CLI entry point):
  python scripts/run_task_sweep.py --model pangea --task xm3600 --lang id --n 500 --device cuda:0
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

from configs.settings import (
    SWEEP_LAYERS, OUT_TASK_SWEEP, TASKS, LANG_NAMES,
)
from models.loader import load_model, freeze_all, unfreeze_ffn_layer
from models.delta import save_delta, extract_ffn_state
from finetune.trainer import train
from evaluate.metrics import evaluate_items


# =============================================================================
# SWEEP RUNNER
# =============================================================================

def run_single_layer_sweep(
    model_type: str,
    task: str,
    lang: str,
    n: int = 500,
    device: str = "cuda",
    layers: Optional[List[int]] = None,
    eval_only: bool = False,
    out_dir: Optional[Path] = None,
    max_steps: Optional[int] = None,
) -> Dict:
    """
    Execute the single-layer FFN sweep for one (model, task, lang, n) setting.

    Args:
      model_type: "pangea" | "qwen"
      task:       task name key (see configs/settings.py TASKS)
      lang:       language code
      n:          training sample count
      layers:     override sweep layers (default: SWEEP_LAYERS)
      eval_only:  skip training, load existing deltas and re-evaluate
      out_dir:    override output directory
      max_steps:  cap training steps (smoke-test)

    Returns:
      dict with "base", "L0", "L2", ... entries containing scores
    """
    if layers is None:
        layers = SWEEP_LAYERS

    tag = f"{model_type}_{task}_{lang}_n{n}"
    if out_dir is None:
        out_dir = OUT_TASK_SWEEP / tag
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results_file = out_dir / "sweep_results.json"
    results: Dict = {}
    if results_file.exists():
        results = json.load(open(results_file))

    # ── Load data ──────────────────────────────────────────────────────────────
    train_items, eval_items = _load_task_data(task, lang, n)
    print(f"\n  Data: {len(train_items)} train | {len(eval_items)} eval")

    task_cfg = TASKS[task]

    # ── Base model evaluation ──────────────────────────────────────────────────
    if "base" not in results:
        print("\n  Evaluating base model …")
        proc, model, lm, tok = load_model(model_type, device)
        base_score = evaluate_items(model, proc, tok, model_type, eval_items,
                                    task_cfg.metric, device)
        del model; torch.cuda.empty_cache()
        results["base"] = {"score": base_score, "model": model_type,
                           "task": task, "lang": lang}
        _save_results(results, results_file)
        print(f"  Base score: {base_score:.4f}")
    else:
        base_score = results["base"]["score"]
        print(f"  Base score (cached): {base_score:.4f}")

    # ── Layer sweep ────────────────────────────────────────────────────────────
    print(f"\n  Sweeping {len(layers)} layers …")
    for L in layers:
        key = f"L{L}"
        if key in results and not eval_only:
            print(f"    L{L:2d} [skip — cached]")
            continue

        delta_file = out_dir / f"delta_L{L}.pt.gz"

        if not eval_only:
            t0 = time.time()
            print(f"\n    ── Layer {L} ──")
            proc, model, lm, tok = load_model(model_type, device)
            freeze_all(model)
            n_params = unfreeze_ffn_layer(model, L)
            print(f"    Trainable params: {n_params:,} (~"
                  f"{100 * n_params / sum(p.numel() for p in model.parameters()):.2f}%)")

            # Save base FFN state before training
            base_ffn = extract_ffn_state(model, [L])

            # Train
            losses = train(model, proc, tok, model_type, train_items, device,
                           max_steps=max_steps)

            # Compute and save delta
            trained_ffn = extract_ffn_state(model, [L])
            save_delta(base_ffn, trained_ffn, delta_file,
                       meta={"model": model_type, "task": task, "lang": lang,
                             "layer": L, "n": n})

            score = evaluate_items(model, proc, tok, model_type, eval_items,
                                   task_cfg.metric, device)
            elapsed = time.time() - t0
            del model; torch.cuda.empty_cache()

        else:
            # eval_only: load delta, apply to fresh model, evaluate
            if not delta_file.exists():
                print(f"    L{L:2d} [skip — no delta]"); continue
            proc, model, lm, tok = load_model(model_type, device)
            from models.delta import load_and_apply_delta
            load_and_apply_delta(model, delta_file)
            score = evaluate_items(model, proc, tok, model_type, eval_items,
                                   task_cfg.metric, device)
            elapsed = 0
            del model; torch.cuda.empty_cache()

        delta_gain = score - base_score
        results[key] = {
            "layer": L,
            "score": score,
            "delta_gain": delta_gain,
            "train_losses": losses if not eval_only else [],
            "elapsed_s": elapsed,
        }
        _save_results(results, results_file)
        print(f"    L{L:2d}  score={score:.4f}  Δ={delta_gain:+.4f}")

    # ── Summary ────────────────────────────────────────────────────────────────
    _print_summary(results, base_score, task, lang, model_type)
    _make_figure(results, out_dir, tag)
    return results


# =============================================================================
# DATA LOADER DISPATCHER
# =============================================================================

def _load_task_data(task: str, lang: str, n: int):
    """Dispatch to the appropriate loader and return (train_items, eval_items)."""
    cfg = TASKS[task]
    if task == "xm3600":
        from data.xm3600 import load_xm3600
        train_items = load_xm3600(lang, split="train", train_n=n, seed=42)
        eval_items  = load_xm3600(lang, split="eval",  train_n=n, eval_n=cfg.eval_n, seed=42)
    elif task == "xgqa":
        from data.xgqa import load_xgqa
        train_items = load_xgqa(lang, split="train", train_n=n, seed=42)
        eval_items  = load_xgqa(lang, split="eval",  train_n=n, eval_n=cfg.eval_n, seed=42)
    elif task == "marvl":
        from data.marvl import load_marvl
        train_items = load_marvl(lang, split="train", train_n=n, seed=42)
        eval_items  = load_marvl(lang, split="eval",  train_n=n, eval_n=cfg.eval_n, seed=42)
    elif task == "pope_ml":
        from data.pope_ml import load_pope_multilingual
        train_items = load_pope_multilingual(lang, split="train", train_n=n, seed=42)
        eval_items  = load_pope_multilingual(lang, split="eval",  train_n=n, eval_n=cfg.eval_n, seed=42)
    else:
        raise ValueError(f"Unknown task: {task!r}")
    return train_items, eval_items


# =============================================================================
# HELPERS
# =============================================================================

def _save_results(results: Dict, path: Path) -> None:
    with open(path, "w") as f:
        json.dump(results, f, indent=2)


def _print_summary(results: Dict, base_score: float, task: str, lang: str,
                   model: str) -> None:
    lname = LANG_NAMES.get(lang, lang)
    print(f"\n{'='*60}")
    print(f"  SWEEP SUMMARY | {model.upper()} × {task.upper()} × {lname}")
    print(f"  Base score: {base_score:.4f}")
    print(f"{'─'*60}")
    scored = [(k, v) for k, v in results.items() if k.startswith("L")]
    scored.sort(key=lambda x: int(x[0][1:]))
    for k, v in scored:
        bar = "█" * int(max(0, v.get("delta_gain", 0)) * 200)
        print(f"  L{int(k[1:]):2d}  {v.get('score', 0):.4f}  "
              f"Δ={v.get('delta_gain', 0):+.4f}  {bar}")
    best = max(scored, key=lambda x: x[1].get("score", 0), default=None)
    if best:
        print(f"\n  Best layer: {best[0]} (score={best[1]['score']:.4f}, "
              f"Δ={best[1]['delta_gain']:+.4f})")
    print(f"{'='*60}")


def _make_figure(results: Dict, out_dir: Path, tag: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        layers = sorted([int(k[1:]) for k in results if k.startswith("L")])
        scores = [results[f"L{L}"].get("score", 0) for L in layers]
        gains  = [results[f"L{L}"].get("delta_gain", 0) for L in layers]
        base   = results.get("base", {}).get("score", 0)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

        ax1.plot(layers, scores, "o-", color="#2196F3", lw=2, ms=7, label="FT score")
        ax1.axhline(base, color="gray", ls="--", lw=1.5, label=f"Base ({base:.4f})")
        ax1.set_ylabel("Task Score"); ax1.legend(fontsize=9); ax1.grid(alpha=0.3)
        ax1.set_title(f"Single-Layer FFN Sweep | {tag}", fontweight="bold")

        colors = ["#4CAF50" if g > 0 else "#f44336" for g in gains]
        ax2.bar(layers, gains, color=colors, width=1.6)
        ax2.axhline(0, color="black", lw=0.8)
        ax2.set_xlabel("Layer"); ax2.set_ylabel("Δ (FT − base)")
        ax2.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        out = out_dir / "sweep_figure.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Figure → {out}")
    except Exception as e:
        print(f"  [figure skipped: {e}]")
