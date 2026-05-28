"""
evaluate/e2_transfer.py  +  evaluate/e3_language.py
====================================================
E2: Cross-Task Transfer Specificity (Section 3.6.2)
E3: Language Specificity (Section 3.6.3)

Both experiments:
  1. Load the base model
  2. Apply a fine-tuned delta (single-layer OR full FT saved model)
  3. Evaluate on the transfer target (different task / different language)
  4. Compare to base model score on the same transfer target

ΔE2 = Score_FT(tgt_task) - Score_base(tgt_task)
ΔE3 = Score_FT(tgt_lang)  - Score_base(tgt_lang)

Expected:
  E2 near zero → adaptation is task-specific
  E3 near zero → adaptation is language-specific
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from configs.settings import OUT_E2_E3, E2_TRANSFER_PAIRS, E3_LANG_PAIRS, TASKS
from models.loader import load_model
from models.delta import load_and_apply_delta
from evaluate.metrics import evaluate_items
from finetune.single_layer import _load_task_data


# =============================================================================
# SHARED HELPER: evaluate a model on a task/lang pair
# =============================================================================

def _eval_on(
    model,
    proc,
    tok,
    model_type: str,
    task: str,
    lang: str,
    device: str,
    n_eval: Optional[int] = None,
) -> float:
    """Evaluate model on (task, lang) and return scalar score."""
    cfg = TASKS[task]
    _, eval_items = _load_task_data(task, lang, n=n_eval or 500)
    return evaluate_items(model, proc, tok, model_type, eval_items,
                          cfg.metric, device)


# =============================================================================
# E2: Cross-Task Transfer
# =============================================================================

def run_e2(
    model_type: str,
    src_task: str,
    src_lang: str,
    n: int,
    delta_path: str | Path,
    device: str,
    out_file: Optional[Path] = None,
    transfer_pairs: Optional[List[Tuple]] = None,
) -> Dict:
    """
    E2: evaluate an adapted model on cross-task transfer targets.

    Args:
      delta_path: path to .pt.gz delta file (single-layer or combo)
                  OR a HF model directory (full FT)
      transfer_pairs: list of (src_task, src_lang, tgt_task, tgt_lang, note)
                      If None, uses all pairs where src matches.
    """
    if out_file is None:
        tag = f"{model_type}_{src_task}_{src_lang}_n{n}"
        out_file = OUT_E2_E3 / f"e2_{tag}.json"
    out_file = Path(out_file)

    if out_file.exists():
        print(f"  [E2 cached] {out_file}")
        return json.load(open(out_file))

    if transfer_pairs is None:
        transfer_pairs = [
            p for p in E2_TRANSFER_PAIRS
            if p[0] == src_task and p[1] == src_lang
        ]

    if not transfer_pairs:
        return {}

    results = {
        "model": model_type, "src_task": src_task, "src_lang": src_lang, "n": n,
    }

    for (st, sl, tgt_task, tgt_lang, note) in transfer_pairs:
        if st != src_task or sl != src_lang:
            continue

        key = f"{tgt_task}_{tgt_lang}"
        print(f"\n  E2: {src_task}/{src_lang} → {tgt_task}/{tgt_lang}  ({note})")

        # Base model score on transfer target
        proc, model, _, tok = load_model(model_type, device)
        base_score = _eval_on(model, proc, tok, model_type,
                               tgt_task, tgt_lang, device)
        del model; torch.cuda.empty_cache()

        # Adapted model score on transfer target
        proc, model, _, tok = load_model(model_type, device)
        _apply_weights(model, delta_path)
        ft_score = _eval_on(model, proc, tok, model_type,
                             tgt_task, tgt_lang, device)
        del model; torch.cuda.empty_cache()

        delta = ft_score - base_score
        results[key] = {
            "note":       note,
            "base_score": base_score,
            "ft_score":   ft_score,
            "delta_e2":   delta,
            "task_specific": abs(delta) < 0.02,
        }
        print(f"    base={base_score:.4f}  ft={ft_score:.4f}  ΔE2={delta:+.4f}")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(out_file, "w"), indent=2)
    return results


# =============================================================================
# E3: Language Specificity
# =============================================================================

def run_e3(
    model_type: str,
    src_task: str,
    src_lang: str,
    n: int,
    delta_path: str | Path,
    device: str,
    out_file: Optional[Path] = None,
    lang_pairs: Optional[List[Tuple]] = None,
) -> Dict:
    """
    E3: evaluate an adapted model on different languages for the same task.

    Args:
      delta_path: path to delta .pt.gz or HF model directory
      lang_pairs: list of (task, src_lang, tgt_lang, note)
                  If None, uses all pairs matching src_task/src_lang.
    """
    if out_file is None:
        tag = f"{model_type}_{src_task}_{src_lang}_n{n}"
        out_file = OUT_E2_E3 / f"e3_{tag}.json"
    out_file = Path(out_file)

    if out_file.exists():
        print(f"  [E3 cached] {out_file}")
        return json.load(open(out_file))

    if lang_pairs is None:
        lang_pairs = [
            p for p in E3_LANG_PAIRS
            if p[0] == src_task and p[1] == src_lang
        ]

    if not lang_pairs:
        return {}

    results = {
        "model": model_type, "src_task": src_task, "src_lang": src_lang, "n": n,
    }

    for (task, sl, tgt_lang, note) in lang_pairs:
        if task != src_task or sl != src_lang:
            continue

        key = f"{task}_{tgt_lang}"
        print(f"\n  E3: {src_task}/{src_lang} FT → eval {task}/{tgt_lang}  ({note})")

        # Base model score on target language
        proc, model, _, tok = load_model(model_type, device)
        base_score = _eval_on(model, proc, tok, model_type, task, tgt_lang, device)
        del model; torch.cuda.empty_cache()

        # Adapted model score on target language
        proc, model, _, tok = load_model(model_type, device)
        _apply_weights(model, delta_path)
        ft_score = _eval_on(model, proc, tok, model_type, task, tgt_lang, device)
        del model; torch.cuda.empty_cache()

        delta = ft_score - base_score
        results[key] = {
            "note":          note,
            "tgt_lang":      tgt_lang,
            "base_score":    base_score,
            "ft_score":      ft_score,
            "delta_e3":      delta,
            "lang_specific": abs(delta) < 0.02,
        }
        print(f"    base={base_score:.4f}  ft={ft_score:.4f}  ΔE3={delta:+.4f}")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(out_file, "w"), indent=2)
    return results


# =============================================================================
# WEIGHT APPLICATION: delta file OR HF model directory
# =============================================================================

def _apply_weights(model, path: str | Path) -> None:
    """Apply either a delta (.pt/.pt.gz) or load from an HF saved directory."""
    p = Path(path)
    if p.is_dir():
        # Full FT saved as HF model — load weights directly
        from transformers import AutoModelForVision2Seq
        import torch
        saved = AutoModelForVision2Seq.from_pretrained(
            str(p), torch_dtype=torch.bfloat16, device_map=None
        )
        model.load_state_dict(saved.state_dict(), strict=True)
        del saved
        torch.cuda.empty_cache()
    else:
        load_and_apply_delta(model, p)
