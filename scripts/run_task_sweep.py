#!/usr/bin/env python
"""
scripts/run_task_sweep.py
=========================
CLI entry-point for the single-layer FFN sweep (RQ2, Section 3.5.2).

Usage examples:
  # Single (model, task, lang, n) run
  python scripts/run_task_sweep.py --model pangea --task xm3600 --lang id --n 500

  # Run all n values for one setting
  python scripts/run_task_sweep.py --model pangea --task xm3600 --lang id --n_all

  # Eval-only (re-evaluate from saved deltas without re-training)
  python scripts/run_task_sweep.py --model pangea --task xm3600 --lang id --n 500 --eval_only

  # Smoke test (5 steps)
  python scripts/run_task_sweep.py --model pangea --task xm3600 --lang id --n 250 --max_steps 5
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.settings import (
    TRAIN_SEED, VALID_N_VALUES, TASK_LANGS, TASKS,
)


def main():
    ap = argparse.ArgumentParser(
        description="Single-layer FFN sweep (RQ2)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--model",    required=True, choices=["pangea", "qwen"])
    ap.add_argument("--task",     required=True, choices=list(TASKS.keys()))
    ap.add_argument("--lang",     required=True)
    ap.add_argument("--n",        type=int, default=500,
                    choices=VALID_N_VALUES,
                    help="Training sample count (default: 500)")
    ap.add_argument("--n_all",    action="store_true",
                    help="Run all n values (250, 500, 1000)")
    ap.add_argument("--device",   default="cuda")
    ap.add_argument("--eval_only", action="store_true",
                    help="Skip training; only re-evaluate from saved deltas")
    ap.add_argument("--max_steps", type=int, default=None,
                    help="Cap training steps (for smoke-testing)")
    ap.add_argument("--layers",   type=int, nargs="+", default=None,
                    help="Override sweep layers (default: all SWEEP_LAYERS)")
    args = ap.parse_args()

    # Validate lang
    valid_langs = TASK_LANGS.get(args.task, [])
    if args.lang not in valid_langs:
        print(f"[warn] '{args.lang}' not in configured langs for {args.task}: "
              f"{valid_langs}")

    random.seed(TRAIN_SEED); np.random.seed(TRAIN_SEED)
    torch.manual_seed(TRAIN_SEED)

    n_values = VALID_N_VALUES if args.n_all else [args.n]

    from finetune.single_layer import run_single_layer_sweep

    for n in n_values:
        print(f"\n{'='*60}")
        print(f"  Sweep | {args.model.upper()} × {args.task.upper()} "
              f"× {args.lang} | n={n}")
        print(f"{'='*60}")
        run_single_layer_sweep(
            model_type=args.model,
            task=args.task,
            lang=args.lang,
            n=n,
            device=args.device,
            layers=args.layers,
            eval_only=args.eval_only,
            max_steps=args.max_steps,
        )

    print("\n✅ Sweep complete.")


if __name__ == "__main__":
    main()
