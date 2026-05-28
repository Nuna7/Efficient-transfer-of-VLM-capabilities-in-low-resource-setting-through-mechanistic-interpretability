#!/usr/bin/env python
"""
scripts/run_lang_probe.py
=========================
CLI entry-point for all RQ1 mechanistic probing experiments.

Usage examples:
  # LIP + CLRA + FALD for Pangea
  python scripts/run_lang_probe.py --model pangea --probe lip_clra_fald --n 150

  # LJN + IDP-T proxy for xGQA
  python scripts/run_lang_probe.py --model pangea --probe mech --task xgqa --n 120

  # Binary LDP probe
  python scripts/run_lang_probe.py --model pangea --probe ldp --n 300

  # All probes, both models
  python scripts/run_lang_probe.py --model all --probe all
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

# Project root on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.settings import TRAIN_SEED, PROBE_LANGS


def main():
    ap = argparse.ArgumentParser(
        description="RQ1 Mechanistic Layer Probing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--model", default="pangea",
                    choices=["pangea", "qwen", "all"],
                    help="Model to probe (default: pangea)")
    ap.add_argument("--probe", default="lip_clra_fald",
                    choices=["lip_clra_fald", "mech", "ldp", "all"],
                    help="Which probe(s) to run (default: lip_clra_fald)")
    ap.add_argument("--task", default="xm3600",
                    choices=["xm3600", "xgqa"],
                    help="Task for mechanistic proxy (LJN+IDP-T) (default: xm3600)")
    ap.add_argument("--n",  type=int, default=150,
                    help="Number of probe images / items (default: 150)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true",
                    help="Re-run even if cached results exist")
    args = ap.parse_args()

    # Seed
    random.seed(TRAIN_SEED); np.random.seed(TRAIN_SEED)
    torch.manual_seed(TRAIN_SEED)

    models = ["pangea", "qwen"] if args.model == "all" else [args.model]
    probes = (["lip_clra_fald", "mech", "ldp"]
              if args.probe == "all" else [args.probe])

    for model_type in models:
        print(f"\n{'#'*60}")
        print(f"# Model: {model_type.upper()}")
        print(f"{'#'*60}")

        if "lip_clra_fald" in probes:
            from probes.lang_layer_probe import run_lang_probe
            run_lang_probe(
                model_type=model_type,
                langs=PROBE_LANGS,
                n=args.n,
                device=args.device,
                force=args.force,
            )

        if "mech" in probes:
            from probes.mech_probes import run_mech_probes
            run_mech_probes(
                model_type=model_type,
                task=args.task,
                n=args.n,
                device=args.device,
                force=args.force,
            )

        if "ldp" in probes:
            from probes.binary_ldp import run_ldp_probe
            run_ldp_probe(
                model_type=model_type,
                n=args.n,
                device=args.device,
                force=args.force,
            )

    print("\n✅ All probing experiments complete.")


if __name__ == "__main__":
    main()
