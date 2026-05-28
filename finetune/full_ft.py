"""
finetune/full_ft.py
===================
Full model fine-tuning (RQ2, Section 3.5.3).

Unfreezes all 28 language decoder layers while keeping the vision encoder
and multimodal projector frozen. Used as the upper-bound performance baseline.

Key design choices (matching single-layer setup for fair comparison):
  - Same LR (5e-6) — prevents catastrophic forgetting
  - Gradient checkpointing enabled — manages GPU memory
  - Same 5 epochs, cosine LR schedule

Output:
  outputs/full_ft/n<N>/<model>_<task>_<lang>/results.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Optional

import torch

from configs.settings import OUT_FULL_FT, TASKS
from models.loader import load_model, freeze_all, unfreeze_all_lm_layers
from finetune.trainer import train
from evaluate.metrics import evaluate_items
from finetune.single_layer import _load_task_data, _save_results


def run_full_ft(
    model_type: str,
    task: str,
    lang: str,
    n: int = 500,
    device: str = "cuda",
    out_dir: Optional[Path] = None,
    max_steps: Optional[int] = None,
    skip_if_done: bool = True,
) -> Dict:
    """
    Full model fine-tuning for one (model, task, lang, n) setting.

    Returns results dict with base_score, ft_score, delta, training metadata.
    """
    tag = f"{model_type}_{task}_{lang}"
    if out_dir is None:
        out_dir = OUT_FULL_FT / f"n{n}" / tag
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results_file = out_dir / "results.json"
    if results_file.exists() and skip_if_done:
        r = json.load(open(results_file))
        if r.get("pipeline_done"):
            print(f"  [cached] {results_file}")
            return r

    # ── Load data ──────────────────────────────────────────────────────────────
    train_items, eval_items = _load_task_data(task, lang, n)
    print(f"  Data: {len(train_items)} train | {len(eval_items)} eval")
    task_cfg = TASKS[task]

    # ── Base evaluation ────────────────────────────────────────────────────────
    print("\n  Evaluating base model …")
    proc, model, lm, tok = load_model(model_type, device)
    base_score = evaluate_items(model, proc, tok, model_type, eval_items,
                                task_cfg.metric, device)
    print(f"  Base score: {base_score:.4f}")

    # ── Fine-tune ──────────────────────────────────────────────────────────────
    print("\n  Starting full fine-tuning …")
    freeze_all(model)
    n_params = unfreeze_all_lm_layers(model)
    print(f"  Trainable params: {n_params:,}")

    # Enable gradient checkpointing to manage memory
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    t0 = time.time()
    losses = train(model, proc, tok, model_type, train_items, device,
                   max_steps=max_steps)
    elapsed = time.time() - t0

    # ── Evaluate fine-tuned model ──────────────────────────────────────────────
    ft_score = evaluate_items(model, proc, tok, model_type, eval_items,
                              task_cfg.metric, device)
    delta = ft_score - base_score
    print(f"\n  FT score: {ft_score:.4f}  (Δ={delta:+.4f}  base={base_score:.4f})")

    results = {
        "model": model_type,
        "task": task,
        "lang": lang,
        "n": n,
        "base_score": base_score,
        "ft_score": ft_score,
        "delta": delta,
        "train_losses": losses,
        "elapsed_s": elapsed,
        "n_params": n_params,
        "pipeline_done": False,   # set True after E1/E2/E3 complete
    }
    _save_results(results, results_file)

    del model; torch.cuda.empty_cache()
    return results, proc   # return proc so caller can save HF model


def save_hf_model(model, proc, out_dir: Path) -> None:
    """Save model in HuggingFace format for lmms-eval (E1)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Saving HF model → {out_dir}")
    proc.save_pretrained(str(out_dir))
    model.config.save_pretrained(str(out_dir))
    if hasattr(model, "generation_config"):
        model.generation_config.save_pretrained(str(out_dir))
    model.save_pretrained(str(out_dir), safe_serialization=True, max_shard_size="10GB")
    print(f"  Saved.")
