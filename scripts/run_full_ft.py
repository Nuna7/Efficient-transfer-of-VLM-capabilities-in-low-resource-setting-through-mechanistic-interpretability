#!/usr/bin/env python
"""
scripts/run_full_ft.py
======================
CLI entry-point for the full model fine-tuning pipeline (RQ2, Section 3.5.3).

Pipeline for each (model, task, lang, n):
  1. Train all 28 LM decoder layers (vision encoder frozen)
  2. Evaluate on target task (FT score + delta vs base)
  3. Save temporary HF model for lmms-eval
  4. Run E1 (English capability preservation via lmms-eval)
  5. Run E2 (cross-task transfer specificity)
  6. Run E3 (language specificity)
  7. Delete temp HF model

Usage examples:
  python scripts/run_full_ft.py --model pangea --task xm3600 --lang id --n 500

  # Skip E1 (if lmms-eval not installed)
  python scripts/run_full_ft.py --model pangea --task xm3600 --lang id --n 500 --skip_e1

  # Summary across all completed runs
  python scripts/run_full_ft.py --summary

  # Smoke test
  python scripts/run_full_ft.py --model pangea --task xm3600 --lang id --n 250 --max_steps 5
"""

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.settings import (
    TRAIN_SEED, VALID_N_VALUES, TASKS, TASK_LANGS, OUT_FULL_FT,
    TMP_MODEL_DIR, OUT_E2_E3, OUT_E1_LOGS,
)


def run_pipeline(
    model_type: str,
    task: str,
    lang: str,
    n: int,
    device: str,
    device_idx: int = 0,
    skip_e1: bool = False,
    skip_e2: bool = False,
    skip_e3: bool = False,
    keep_tmp: bool = False,
    max_steps: int | None = None,
) -> None:
    """Full pipeline: train → task eval → E1 → E2 → E3."""
    from finetune.full_ft import run_full_ft, save_hf_model
    from evaluate.e1_preservation import run_e1_lmms_eval
    from evaluate.e2_e3 import run_e2, run_e3

    tag         = f"{model_type}_{task}_{lang}_n{n}"
    result_dir  = OUT_FULL_FT / f"n{n}" / f"{model_type}_{task}_{lang}"
    results_file = result_dir / "results.json"
    tmp_hf_dir  = TMP_MODEL_DIR / tag

    # ── 1+2. Train and task-eval ───────────────────────────────────────────────
    results_and_proc = run_full_ft(
        model_type=model_type,
        task=task,
        lang=lang,
        n=n,
        device=device,
        out_dir=result_dir,
        max_steps=max_steps,
        skip_if_done=True,
    )
    if isinstance(results_and_proc, dict):
        # Already done (cached path returns plain dict)
        results = results_and_proc
        proc    = None
        need_save = not tmp_hf_dir.exists()
    else:
        results, proc = results_and_proc
        need_save = True

    # ── 3. Save temp HF model for lmms-eval ───────────────────────────────────
    if not skip_e1 and need_save and proc is not None:
        # Re-load trained model for HF save
        from models.loader import load_model
        from models.loader import freeze_all, unfreeze_all_lm_layers
        from finetune.trainer import train as _train

        train_items, _ = _load_task_data(task, lang, n)
        proc2, model, _, tok = load_model(model_type, device)
        freeze_all(model)
        unfreeze_all_lm_layers(model)
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        _train(model, proc2, tok, model_type, train_items, device,
               max_steps=max_steps)
        save_hf_model(model, proc2, tmp_hf_dir)
        del model; torch.cuda.empty_cache()

    # ── 4. E1 ─────────────────────────────────────────────────────────────────
    if not skip_e1 and tmp_hf_dir.exists():
        print(f"\n  E1: lmms-eval for {tag} …")
        run_e1_lmms_eval(model_type, tmp_hf_dir, tag, device_idx=device_idx)

    # ── 5. E2 ─────────────────────────────────────────────────────────────────
    if not skip_e2:
        print(f"\n  E2: cross-task transfer for {tag} …")
        run_e2(
            model_type=model_type,
            src_task=task,
            src_lang=lang,
            n=n,
            delta_path=tmp_hf_dir if tmp_hf_dir.exists() else result_dir,
            device=device,
            out_file=OUT_E2_E3 / f"e2_{tag}.json",
        )

    # ── 6. E3 ─────────────────────────────────────────────────────────────────
    if not skip_e3:
        print(f"\n  E3: language specificity for {tag} …")
        run_e3(
            model_type=model_type,
            src_task=task,
            src_lang=lang,
            n=n,
            delta_path=tmp_hf_dir if tmp_hf_dir.exists() else result_dir,
            device=device,
            out_file=OUT_E2_E3 / f"e3_{tag}.json",
        )

    # ── 7. Cleanup ────────────────────────────────────────────────────────────
    if not keep_tmp and tmp_hf_dir.exists():
        shutil.rmtree(tmp_hf_dir, ignore_errors=True)
        print(f"  Deleted temp model dir: {tmp_hf_dir}")

    # Mark pipeline done
    results_file = OUT_FULL_FT / f"n{n}" / f"{model_type}_{task}_{lang}" / "results.json"
    if results_file.exists():
        r = json.load(open(results_file))
        r["pipeline_done"] = True
        json.dump(r, open(results_file, "w"), indent=2)

    print(f"\n  ✅ Pipeline done: {tag}")


def _load_task_data(task: str, lang: str, n: int):
    from finetune.single_layer import _load_task_data as _l
    return _l(task, lang, n)


# =============================================================================
# SUMMARY
# =============================================================================

def print_summary() -> None:
    import glob
    print(f"\n{'='*70}")
    print(f"  FULL FT PIPELINE SUMMARY")
    print(f"  {'Setting':<35} {'Base':>7} {'FT':>7} {'Delta':>7} {'Done':>5}")
    print(f"  {'─'*65}")

    result_files = sorted(Path(OUT_FULL_FT).rglob("results.json"))
    for rf in result_files:
        r = json.load(open(rf))
        tag  = f"{r.get('model','?')}_{r.get('task','?')}_{r.get('lang','?')}_n{r.get('n','?')}"
        base = r.get("base_score", 0)
        ft   = r.get("ft_score",   0)
        d    = r.get("delta",      0)
        done = "✓" if r.get("pipeline_done") else "…"
        print(f"  {tag:<35} {base:7.4f} {ft:7.4f} {d:+7.4f} {done:>5}")

    print(f"  {'='*70}")
    print(f"  Total: {len(result_files)} completed runs")


# =============================================================================
# MAIN
# =============================================================================

def main():
    ap = argparse.ArgumentParser(
        description="Full model fine-tuning pipeline (RQ2)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--model",   choices=["pangea", "qwen"])
    ap.add_argument("--task",    choices=list(TASKS.keys()))
    ap.add_argument("--lang")
    ap.add_argument("--n",       type=int, choices=VALID_N_VALUES, default=500)
    ap.add_argument("--n_all",   action="store_true",
                    help="Run all n values")
    ap.add_argument("--device",  default="cuda")
    ap.add_argument("--device_idx", type=int, default=0)
    ap.add_argument("--skip_e1", action="store_true")
    ap.add_argument("--skip_e2", action="store_true")
    ap.add_argument("--skip_e3", action="store_true")
    ap.add_argument("--keep_tmp", action="store_true")
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--summary",  action="store_true",
                    help="Print summary of all completed runs and exit")
    args = ap.parse_args()

    if args.summary:
        print_summary()
        return

    if not args.model or not args.task or not args.lang:
        ap.error("--model, --task, --lang are required (unless --summary)")

    random.seed(TRAIN_SEED); np.random.seed(TRAIN_SEED)
    torch.manual_seed(TRAIN_SEED)

    n_values = VALID_N_VALUES if args.n_all else [args.n]

    for n in n_values:
        run_pipeline(
            model_type=args.model,
            task=args.task,
            lang=args.lang,
            n=n,
            device=args.device,
            device_idx=args.device_idx,
            skip_e1=args.skip_e1,
            skip_e2=args.skip_e2,
            skip_e3=args.skip_e3,
            keep_tmp=args.keep_tmp,
            max_steps=args.max_steps,
        )

    print("\n✅ Full FT pipeline complete.")


if __name__ == "__main__":
    main()
