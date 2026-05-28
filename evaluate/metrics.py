"""
evaluate/metrics.py
===================
Task evaluation metrics and the main evaluate_items() dispatcher.

Metrics:
  - CIDEr:         for XM3600 (multilingual captioning)
  - exact_match:   for xGQA (lenient, handles prefix / substring)
  - binary_acc:    for MaRVL (True/False) and POPE-ML (Yes/No)

All functions take a model in eval mode and return a float in [0, 1]
(CIDEr is already in a reasonable range but not bounded at 1).
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from tqdm import tqdm

from models.inputs import make_inputs


# =============================================================================
# GENERATION HELPER
# =============================================================================

@torch.no_grad()
def generate_answer(
    model,
    proc,
    tok,
    model_type: str,
    item: Dict,
    device: str,
    max_new_tokens: int = 64,
) -> str:
    """Generate a text answer for one item."""
    inp = make_inputs(proc, model_type, item["image"], item["question"], device)
    if inp is None:
        return ""
    try:
        out_ids = model.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )
        new_ids = out_ids[0][inp["input_ids"].shape[1]:]
        return tok.decode(new_ids, skip_special_tokens=True).strip()
    except Exception:
        return ""


@torch.no_grad()
def get_first_token_logits(
    model,
    proc,
    model_type: str,
    item: Dict,
    device: str,
) -> Optional[torch.Tensor]:
    """Run forward pass and return logits over the first generated token."""
    inp = make_inputs(proc, model_type, item["image"], item["question"], device)
    if inp is None:
        return None
    try:
        out = model(**inp)
        return out.logits[0, -1, :]   # [vocab_size]
    except Exception:
        return None


# =============================================================================
# CIDEr (XM3600)
# =============================================================================

def eval_captioning(
    model,
    proc,
    tok,
    model_type: str,
    items: List[Dict],
    device: str,
    max_new_tokens: int = 64,
) -> float:
    """
    Evaluate captioning with CIDEr score.
    Requires pycocoevalcap: pip install pycocoevalcap
    """
    try:
        from pycocoevalcap.cider.cider import Cider
    except ImportError:
        print("  [warn] pycocoevalcap not installed — returning 0.0 for CIDEr")
        return 0.0

    gts  = {}   # image_id -> [ref1, ref2, ...]
    res  = {}   # image_id -> [prediction]

    for i, it in enumerate(tqdm(items, desc="  CIDEr eval")):
        pred = generate_answer(model, proc, tok, model_type, it, device,
                               max_new_tokens=max_new_tokens)
        refs = it.get("refs") or [it.get("answer", "")]
        gts[i] = [{"caption": r} for r in refs]
        res[i] = [{"caption": pred}]

    scorer = Cider()
    score, _ = scorer.compute_score(gts, res)
    return float(score)


# =============================================================================
# EXACT MATCH (xGQA)
# =============================================================================

def _lenient_match(prediction: str, answer: str, window: int = 5) -> bool:
    """
    Lenient exact match:
      - prediction == answer
      - prediction starts with answer
      - answer appears within the first `window` characters of prediction
    """
    pred = prediction.strip().lower()
    ans  = answer.strip().lower()
    if pred == ans:
        return True
    if pred.startswith(ans):
        return True
    if ans in pred[:max(len(ans) + window, len(pred))]:
        return True
    return False


def eval_exact_match(
    model,
    proc,
    tok,
    model_type: str,
    items: List[Dict],
    device: str,
) -> float:
    correct = 0
    for it in tqdm(items, desc="  Exact-match eval"):
        pred = generate_answer(model, proc, tok, model_type, it, device,
                               max_new_tokens=16)
        if _lenient_match(pred, it.get("answer", "")):
            correct += 1
    return correct / max(1, len(items))


# =============================================================================
# BINARY ACCURACY — first-token logit matching (MaRVL + POPE-ML)
# =============================================================================

# Token sets for binary decisions
_BINARY_TOKENS: Dict[str, Dict[int, List[str]]] = {
    "marvl":   {1: ["True",  "true"],  0: ["False", "false"]},
    "pope_ml": {1: ["Yes",   "yes"],   0: ["No",    "no"]},
}


def _binary_pred_from_logits(logits: torch.Tensor, tok, task: str) -> int:
    """
    Compare the sum of log-probabilities of positive-class tokens vs
    negative-class tokens at the first generated token position.
    Returns 1 (positive) or 0 (negative).
    """
    token_sets = _BINARY_TOKENS.get(task, _BINARY_TOKENS["pope_ml"])
    log_probs  = F.log_softmax(logits.float(), dim=-1)

    def score_tokens(token_list: List[str]) -> float:
        total = -1e9
        for t in token_list:
            ids = tok.encode(t, add_special_tokens=False)
            if ids:
                total = max(total, log_probs[ids[0]].item())
            ids_space = tok.encode(" " + t, add_special_tokens=False)
            if ids_space:
                total = max(total, log_probs[ids_space[0]].item())
        return total

    score_pos = score_tokens(token_sets[1])
    score_neg = score_tokens(token_sets[0])
    return 1 if score_pos >= score_neg else 0


def eval_binary(
    model,
    proc,
    tok,
    model_type: str,
    items: List[Dict],
    device: str,
    task: str = "pope_ml",
) -> Dict[str, float]:
    """
    Evaluate binary classification accuracy and yes-ratio.

    Returns dict with "accuracy" and "yes_ratio".
    """
    correct = 0
    n_pos   = 0
    total   = 0

    for it in tqdm(items, desc=f"  Binary eval ({task})"):
        logits = get_first_token_logits(model, proc, model_type, it, device)
        if logits is None:
            continue
        pred  = _binary_pred_from_logits(logits, tok, task)
        label = it.get("label", 0)
        if pred == label:
            correct += 1
        if pred == 1:
            n_pos += 1
        total += 1

    acc = correct / max(1, total)
    yes_ratio = n_pos / max(1, total)
    return {"accuracy": acc, "yes_ratio": yes_ratio}


def eval_marvl(model, proc, tok, model_type, items, device):
    return eval_binary(model, proc, tok, model_type, items, device, task="marvl")


def eval_pope_ml(model, proc, tok, model_type, items, device):
    return eval_binary(model, proc, tok, model_type, items, device, task="pope_ml")


# =============================================================================
# UNIFIED DISPATCHER
# =============================================================================

def evaluate_items(
    model,
    proc,
    tok,
    model_type: str,
    items: List[Dict],
    metric: str,
    device: str,
) -> float:
    """
    Evaluate a model on `items` using the appropriate metric.
    Returns a scalar score in [0, 1] (or CIDEr range for captioning).
    """
    if not items:
        return 0.0

    if metric == "cider":
        return eval_captioning(model, proc, tok, model_type, items, device)
    elif metric == "exact_match":
        return eval_exact_match(model, proc, tok, model_type, items, device)
    elif metric == "binary_acc":
        # Infer task from first item
        task = "marvl" if "hypothesis" in items[0] else "pope_ml"
        result = eval_binary(model, proc, tok, model_type, items, device, task=task)
        return result["accuracy"]
    else:
        raise ValueError(f"Unknown metric: {metric!r}")
