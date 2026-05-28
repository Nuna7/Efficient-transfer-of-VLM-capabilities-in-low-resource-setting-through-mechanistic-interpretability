"""
evaluate/e1_preservation.py
===========================
E1: English Capability Preservation (Section 3.6.1).

Runs lmms-eval (Zhang et al., 2025) on three English benchmarks:
  - GQA:  exact match, 600 samples — compositional VQA
  - MME:  perception + cognition scores — diverse visual reasoning
  - POPE: accuracy + F1, 600 samples, adversarial split — hallucination

The model must be saved as a HuggingFace directory first (for lmms-eval).
A delta can be applied to the base model and saved to a temp directory,
or a fully fine-tuned model saved directly.

E1 delta: ΔE1(b) = Score_FT(b) - Score_base(b)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional

from configs.settings import (
    LMMS_TASKS, LMMS_LIMIT, LMMS_PYTHON, LMMS_PYPATH,
    OUT_E1_LOGS, MODEL_IDS,
)


# =============================================================================
# BASE MODEL E1 SCORES (run once, cache)
# =============================================================================

def run_e1_lmms_eval(
    model_type: str,
    model_dir: str | Path,
    label: str,
    device_idx: int = 0,
    tasks: str = LMMS_TASKS,
    limit: int = LMMS_LIMIT,
    log_dir: Optional[Path] = None,
) -> Path:
    """
    Run lmms-eval on a saved HF model directory and write results to log_dir/label/.

    Returns:
      Path to the output directory.
    """
    if log_dir is None:
        log_dir = OUT_E1_LOGS
    out = Path(log_dir) / label
    out.mkdir(parents=True, exist_ok=True)

    # Skip if already done
    if any(out.glob("*results*")):
        print(f"  [E1 cached] {label}")
        return out

    model_args = f"pretrained={model_dir},trust_remote_code=True"

    cmd = [
        LMMS_PYTHON, "-m", "lmms_eval", "eval",
        "--model", "huggingface",
        "--model_args", model_args,
        "--device", f"cuda:{device_idx}",
        "--tasks", tasks,
        "--batch_size", "1",
        "--limit", str(limit),
        "--output_path", str(out),
        "--log_samples",
    ]

    env = os.environ.copy()
    env["PYTHONPATH"] = LMMS_PYPATH
    env["CUDA_VISIBLE_DEVICES"] = str(device_idx)

    log_file = Path(log_dir) / f"{label}.log"
    print(f"  [E1] Running lmms-eval for {label} on GPU {device_idx} …")
    print(f"  Log → {log_file}")

    with open(log_file, "w") as lf:
        proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)

    if proc.returncode != 0:
        print(f"  [E1 WARN] lmms-eval exited with code {proc.returncode} for {label}")
    else:
        print(f"  [E1 done] {label}")

    return out


# =============================================================================
# PARSE lmms-eval RESULTS
# =============================================================================

def parse_e1_results(result_dir: Path) -> Dict[str, float]:
    """
    Parse lmms-eval output directory and extract benchmark scores.

    Returns dict with keys: gqa_acc, mme_perception, mme_cognition,
                             pope_acc, pope_f1
    """
    scores = {}

    for jf in result_dir.rglob("*.json"):
        try:
            data = json.load(open(jf))
        except Exception:
            continue

        # lmms-eval writes results inside "results" key
        results = data.get("results", data)

        for key, val in results.items():
            k_low = key.lower()
            if "gqa" in k_low:
                acc = _extract_metric(val, ["exact_match", "accuracy", "acc"])
                if acc is not None:
                    scores["gqa_acc"] = acc
            elif "mme" in k_low:
                p = _extract_metric(val, ["perception", "mme_perception_score"])
                c = _extract_metric(val, ["cognition", "mme_cognition_score"])
                if p is not None: scores["mme_perception"] = p
                if c is not None: scores["mme_cognition"]  = c
            elif "pope" in k_low:
                acc = _extract_metric(val, ["accuracy", "acc"])
                f1  = _extract_metric(val, ["f1", "f1_score"])
                if acc is not None: scores["pope_acc"] = acc
                if f1  is not None: scores["pope_f1"]  = f1

    return scores


def _extract_metric(val, keys: list) -> Optional[float]:
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, dict):
        for k in keys:
            if k in val:
                return float(val[k])
    return None


# =============================================================================
# E1 DELTA COMPUTATION
# =============================================================================

def compute_e1_delta(
    ft_scores: Dict[str, float],
    base_scores: Dict[str, float],
) -> Dict[str, float]:
    """
    Compute ΔE1(b) = Score_FT(b) - Score_base(b) for each benchmark b.
    Negative values indicate degradation.
    """
    delta = {}
    for k in set(ft_scores) | set(base_scores):
        ft   = ft_scores.get(k, 0.0)
        base = base_scores.get(k, 0.0)
        delta[f"delta_{k}"] = ft - base
    return delta


# =============================================================================
# CONVENIENCE: apply delta + save tmp + run E1
# =============================================================================

def run_e1_for_delta(
    model_type: str,
    delta_path: str | Path,
    label: str,
    device_idx: int = 0,
    tmp_dir: Optional[Path] = None,
    keep_tmp: bool = False,
) -> Dict[str, float]:
    """
    Apply a delta to the base model, save to a temp HF directory,
    run lmms-eval E1, and optionally delete the temp directory.
    """
    import shutil
    import torch
    from models.loader import load_model
    from models.delta import load_and_apply_delta
    from finetune.full_ft import save_hf_model

    device = f"cuda:{device_idx}"

    if tmp_dir is None:
        from configs.settings import TMP_MODEL_DIR
        tmp_dir = TMP_MODEL_DIR / label
    tmp_dir = Path(tmp_dir)

    if not tmp_dir.exists():
        print(f"  Saving temp HF model for {label} …")
        proc, model, lm, tok = load_model(model_type, device)
        load_and_apply_delta(model, delta_path)
        save_hf_model(model, proc, tmp_dir)
        del model; torch.cuda.empty_cache()

    result_dir = run_e1_lmms_eval(model_type, tmp_dir, label, device_idx)
    scores     = parse_e1_results(result_dir)

    if not keep_tmp and tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return scores
