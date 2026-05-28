#!/usr/bin/env python
"""
scripts/run_combo_sweep.py
==========================
CLI entry-point for the K-layer combination sweep (RQ2, Section 3.5.4).

Prerequisites:
  - Single-layer sweep must have been run first for the same (model, task, lang, n).
    Results must exist at: outputs/task_sweep/<model>_<task>_<lang>_n<N>/sweep_results.json

Usage examples:
  python scripts/run_combo_sweep.py --model pangea --task xm3600 --lang id --n 500 --K 2

  # Run both K=2 and K=3
  python scripts/run_combo_sweep.py --model pangea --task xm3600 --lang id --n 500 --K_all

  # Apply a specific saved combo delta and run E1/E2/E3
  python scripts/run_combo_sweep.py --model pangea --task xm3600 --lang id --n 500 --K 2 \
      --run_e1e2e3 --combo C1_in_K2_s0_L10_L14
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.settings import TRAIN_SEED, VALID_N_VALUES, COMBO_K_VALUES, TASKS


def main():
    ap = argparse.ArgumentParser(
        description="K-layer combination sweep (RQ2)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--model",  required=True, choices=["pangea", "qwen"])
    ap.add_argument("--task",   required=True, choices=list(TASKS.keys()))
    ap.add_argument("--lang",   required=True)
    ap.add_argument("--n",      type=int, default=500, choices=VALID_N_VALUES)
    ap.add_argument("--K",      type=int, default=2, choices=COMBO_K_VALUES)
    ap.add_argument("--K_all",  action="store_true",
                    help="Run all K values (2 and 3)")
    ap.add_argument("--n_all",  action="store_true",
                    help="Run all n values (250, 500)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max_steps", type=int, default=None)

    # E1/E2/E3 for a specific combo
    ap.add_argument("--run_e1e2e3", action="store_true",
                    help="After sweep, run E1+E2+E3 on the best C1 combo")
    ap.add_argument("--combo",  default=None,
                    help="Specific combo_str to apply for E1/E2/E3 evaluation")
    ap.add_argument("--skip_e1", action="store_true")
    ap.add_argument("--skip_e2", action="store_true")
    ap.add_argument("--skip_e3", action="store_true")
    ap.add_argument("--device_idx", type=int, default=0)
    ap.add_argument("--keep_tmp", action="store_true")
    args = ap.parse_args()

    random.seed(TRAIN_SEED); np.random.seed(TRAIN_SEED)
    torch.manual_seed(TRAIN_SEED)

    k_values = COMBO_K_VALUES if args.K_all else [args.K]
    n_values = [250, 500]     if args.n_all else [args.n]

    from finetune.combo_sweep import run_combo_sweep

    for n in n_values:
        for K in k_values:
            print(f"\n{'='*60}")
            print(f"  Combo | {args.model.upper()} × {args.task.upper()} "
                  f"× {args.lang} | n={n} | K={K}")
            print(f"{'='*60}")
            summary = run_combo_sweep(
                model_type=args.model,
                task=args.task,
                lang=args.lang,
                n=n,
                K=K,
                device=args.device,
                max_steps=args.max_steps,
            )

            # Optionally run E1/E2/E3 on best combo
            if args.run_e1e2e3:
                combo_str = args.combo
                if combo_str is None:
                    # Auto-select best C1 combo
                    from configs.settings import OUT_COMBO
                    combo_dir = (OUT_COMBO /
                                 f"{args.model}_{args.task}_{args.lang}" /
                                 f"n{n}" / f"K{K}")
                    c1_scores = [
                        (f, __import__("json").load(open(f)))
                        for f in combo_dir.glob("C1_in_*_score.json")
                    ]
                    if c1_scores:
                        best_f, best_r = max(c1_scores,
                                             key=lambda x: x[1].get("score", 0))
                        combo_str = best_r.get("combo_str", "")

                if combo_str:
                    _run_e1e2e3_on_combo(args, combo_str, n, K)

    print("\n✅ Combo sweep complete.")


def _run_e1e2e3_on_combo(args, combo_str: str, n: int, K: int) -> None:
    """Apply a combo delta and run E1+E2+E3."""
    import json, shutil
    import torch
    from configs.settings import OUT_COMBO, TMP_MODEL_DIR, OUT_E2_E3, OUT_E1_LOGS
    from models.loader import load_model
    from models.delta import load_delta, apply_delta
    from finetune.full_ft import save_hf_model
    from evaluate.e1_preservation import run_e1_lmms_eval
    from evaluate.e2_e3 import run_e2, run_e3

    combo_dir  = (OUT_COMBO /
                  f"{args.model}_{args.task}_{args.lang}" /
                  f"n{n}" / f"K{K}")
    delta_path = combo_dir / f"{combo_str}.pt.gz"
    if not delta_path.exists():
        print(f"  [warn] delta not found: {delta_path}")
        return

    tag          = f"{args.model}_{args.task}_{args.lang}_n{n}_{combo_str}"
    tmp_hf_dir   = TMP_MODEL_DIR / tag

    if not tmp_hf_dir.exists():
        print(f"\n  Saving temp HF model for {tag} …")
        device = args.device
        proc, model, _, tok = load_model(args.model, device)
        delta = load_delta(delta_path)
        apply_delta(model, delta)
        save_hf_model(model, proc, tmp_hf_dir)
        del model; torch.cuda.empty_cache()

    if not args.skip_e1:
        print(f"\n  E1: lmms-eval on {tag} …")
        run_e1_lmms_eval(args.model, tmp_hf_dir, tag,
                         device_idx=args.device_idx)

    if not args.skip_e2:
        print(f"\n  E2: cross-task transfer on {tag} …")
        run_e2(args.model, args.task, args.lang, n,
               delta_path=delta_path, device=args.device,
               out_file=OUT_E2_E3 / f"e2_{tag}.json")

    if not args.skip_e3:
        print(f"\n  E3: language specificity on {tag} …")
        run_e3(args.model, args.task, args.lang, n,
               delta_path=delta_path, device=args.device,
               out_file=OUT_E2_E3 / f"e3_{tag}.json")

    if not args.keep_tmp and tmp_hf_dir.exists():
        shutil.rmtree(tmp_hf_dir, ignore_errors=True)
        print(f"  Deleted temp model dir: {tmp_hf_dir}")


if __name__ == "__main__":
    main()
