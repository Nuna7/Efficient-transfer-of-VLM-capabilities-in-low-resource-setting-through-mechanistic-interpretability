"""
finetune/combo_sweep.py
=======================
K-layer combination fine-tuning experiment (RQ2, Section 3.5.4).

Hypothesis: C1_in > C3_mix > C2_out
  C1 — top-K layers from the task region (informed upper bound)
  C2 — K layers randomly from non-task region (3 seeds, lower bound)
  C3 — mix of task and non-task layers

Task region defined from sweep_results.json:
  layers where delta_gain >= COMBO_THRESHOLD × max_delta_gain

Output:
  outputs/combo_sweep/<model>_<task>_<lang>/n<N>/K<K>/
    <combo_str>.pt.gz    (delta for this combo)
    combo_summary.json
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from configs.settings import (
    OUT_COMBO, OUT_TASK_SWEEP, TASKS, LANG_NAMES,
    COMBO_THRESHOLD, COMBO_FLAT_THR, COMBO_N_SEEDS,
)
from models.loader import load_model, freeze_all, unfreeze_ffn_layers
from models.delta import save_delta, extract_ffn_state
from finetune.trainer import train
from evaluate.metrics import evaluate_items
from finetune.single_layer import _load_task_data, _save_results


# =============================================================================
# TASK REGION DEFINITION
# =============================================================================

def define_task_region(
    sweep_json: Path,
    threshold: float = COMBO_THRESHOLD,
    flat_thr:  float = COMBO_FLAT_THR,
) -> Tuple[List[int], List[int], Dict[int, float], bool]:
    """
    Read sweep_results.json and split layers into task / non-task regions.

    Returns:
      task_layers, non_task_layers, layer_scores {int: float}, is_flat
    """
    with open(sweep_json) as f:
        data = json.load(f)

    base_score = data.get("base", {}).get("score", 0.0) or 0.0
    layer_scores: Dict[int, float] = {}
    for k, v in data.items():
        if isinstance(v, dict) and "layer" in v:
            L = int(v["layer"])
            layer_scores[L] = float(v.get("score", 0) or 0)

    if not layer_scores:
        return [], [], {}, False

    all_layers  = sorted(layer_scores.keys())
    delta_gains = {L: layer_scores[L] - base_score for L in all_layers}
    max_gain    = max(delta_gains.values())
    is_flat     = max_gain < flat_thr

    if is_flat:
        n   = len(all_layers)
        lo, hi = n // 3, 2 * n // 3
        task_layers     = all_layers[lo:hi]
        non_task_layers = all_layers[:lo] + all_layers[hi:]
    else:
        cutoff          = threshold * max_gain
        task_layers     = [L for L in all_layers if delta_gains[L] >= cutoff]
        non_task_layers = [L for L in all_layers if L not in set(task_layers)]

    return task_layers, non_task_layers, layer_scores, is_flat


# =============================================================================
# COMBINATION GENERATION
# =============================================================================

def generate_combos(
    task_layers:     List[int],
    non_task_layers: List[int],
    layer_scores:    Dict[int, float],
    K: int,
    n_seeds: int = COMBO_N_SEEDS,
) -> List[Dict]:
    """
    Generate all combination definitions for a given K.

    C1 (in):    Top-K layers from task region (by sweep score).
    C2 (out):   K layers sampled from non-task region (n_seeds realisations).
    C3 (mix):   Mixed combos — varying proportions of task vs non-task.
      K=2: 1 task + 1 non-task
      K=3: (2 task + 1 non-task) AND (1 task + 2 non-task)

    Returns list of combo dicts with keys:
      combo_type, layers, seed, label, n_task, n_non_task, combo_str
    """
    combos = []

    # ── C1: in-region (best K task layers) ────────────────────────────────────
    if len(task_layers) >= K:
        top_k = sorted(task_layers, key=lambda L: layer_scores.get(L, 0),
                       reverse=True)[:K]
        top_k_sorted = sorted(top_k)
        combos.append({
            "combo_type": "in",
            "layers":     top_k_sorted,
            "seed":       0,
            "label":      f"C1_in_K{K}_best",
            "n_task":     K,
            "n_non_task": 0,
            "combo_str":  f"C1_in_K{K}_s0_" + "_".join(f"L{L}" for L in top_k_sorted),
        })

    # ── C2: out-of-region ─────────────────────────────────────────────────────
    if len(non_task_layers) >= K:
        for s in range(n_seeds):
            rng   = random.Random(s + 100)
            drawn = sorted(rng.sample(non_task_layers, K))
            combos.append({
                "combo_type": "out",
                "layers":     drawn,
                "seed":       s,
                "label":      f"C2_out_K{K}_s{s}",
                "n_task":     0,
                "n_non_task": K,
                "combo_str":  f"C2_out_K{K}_s{s}_" + "_".join(f"L{L}" for L in drawn),
            })

    # ── C3: mixed ─────────────────────────────────────────────────────────────
    mix_splits: List[Tuple[int, int]] = []  # (n_task, n_non_task)
    if K == 2:
        mix_splits = [(1, 1)]
    elif K == 3:
        mix_splits = [(2, 1), (1, 2)]

    top_task = sorted(task_layers, key=lambda L: layer_scores.get(L, 0),
                      reverse=True)

    for n_t, n_nt in mix_splits:
        if len(top_task) < n_t or len(non_task_layers) < n_nt:
            continue
        task_sel = top_task[:n_t]
        for s in range(n_seeds):
            rng   = random.Random(s + 200)
            non_sel = sorted(rng.sample(non_task_layers, n_nt))
            layers  = sorted(task_sel + non_sel)
            combos.append({
                "combo_type": "mix",
                "layers":     layers,
                "seed":       s,
                "label":      f"C3_mix_K{K}_{n_t}t{n_nt}nt_s{s}",
                "n_task":     n_t,
                "n_non_task": n_nt,
                "combo_str":  f"C3_mix_K{K}_s{s}_" + "_".join(f"L{L}" for L in layers),
            })

    return combos


# =============================================================================
# SINGLE COMBINATION TRAINING
# =============================================================================

def run_one_combo(
    model_type: str,
    task: str,
    lang: str,
    n: int,
    K: int,
    combo: Dict,
    train_items: List,
    eval_items: List,
    base_score: float,
    out_dir: Path,
    device: str,
    max_steps: Optional[int] = None,
) -> Dict:
    """Train and evaluate one K-layer combination."""
    combo_str  = combo["combo_str"]
    delta_file = out_dir / f"{combo_str}.pt.gz"
    score_file = out_dir / f"{combo_str}_score.json"

    if score_file.exists():
        r = json.load(open(score_file))
        print(f"    [cached] {combo_str}  score={r.get('score', 0):.4f}")
        return r

    task_cfg = TASKS[task]
    layers   = combo["layers"]

    print(f"\n    Training {combo_str} (layers={layers}) …")
    proc, model, lm, tok = load_model(model_type, device)
    freeze_all(model)
    n_params = unfreeze_ffn_layers(model, layers)

    base_ffn = extract_ffn_state(model, layers)
    losses   = train(model, proc, tok, model_type, train_items, device,
                     max_steps=max_steps)
    trained_ffn = extract_ffn_state(model, layers)

    save_delta(base_ffn, trained_ffn, delta_file,
               meta={**combo, "model": model_type, "task": task,
                     "lang": lang, "n": n, "K": K})

    score = evaluate_items(model, proc, tok, model_type, eval_items,
                           task_cfg.metric, device)
    del model; torch.cuda.empty_cache()

    result = {
        **combo,
        "score":      score,
        "delta_gain": score - base_score,
        "losses":     losses,
        "n_params":   n_params,
    }
    json.dump(result, open(score_file, "w"), indent=2)
    print(f"    {combo_str}  score={score:.4f}  Δ={score-base_score:+.4f}")
    return result


# =============================================================================
# FULL COMBO SWEEP FOR ONE SETTING
# =============================================================================

def run_combo_sweep(
    model_type: str,
    task: str,
    lang: str,
    n: int,
    K: int,
    device: str = "cuda",
    sweep_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    max_steps: Optional[int] = None,
) -> Dict:
    """Run the full combo sweep for one (model, task, lang, n, K) setting."""
    if sweep_dir is None:
        sweep_dir = OUT_TASK_SWEEP
    sweep_json = Path(sweep_dir) / f"{model_type}_{task}_{lang}_n{n}" / "sweep_results.json"

    if not sweep_json.exists():
        raise FileNotFoundError(
            f"Sweep results not found: {sweep_json}\n"
            f"Run single-layer sweep first."
        )

    if out_dir is None:
        out_dir = OUT_COMBO / f"{model_type}_{task}_{lang}" / f"n{n}" / f"K{K}"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Define task region from sweep results ──────────────────────────────────
    task_layers, non_task_layers, layer_scores, is_flat = define_task_region(sweep_json)
    lname = LANG_NAMES.get(lang, lang)
    print(f"\n  Combo Sweep | {model_type.upper()} × {task.upper()} × {lname}")
    print(f"  n={n} | K={K} | {'FLAT' if is_flat else 'STRUCTURED'} sweep")
    print(f"  Task region ({len(task_layers)} layers): {task_layers}")
    print(f"  Non-task   ({len(non_task_layers)} layers): {non_task_layers}")

    # ── Generate all combinations ──────────────────────────────────────────────
    combos = generate_combos(task_layers, non_task_layers, layer_scores, K)
    print(f"  Generated {len(combos)} combinations to evaluate")

    # ── Load data and base score ───────────────────────────────────────────────
    train_items, eval_items = _load_task_data(task, lang, n)
    base_data = json.load(open(sweep_json))
    base_score = base_data.get("base", {}).get("score", 0.0) or 0.0
    best_single = max(
        (v.get("score", 0) for k, v in base_data.items() if k.startswith("L")),
        default=base_score,
    )

    # ── Train each combination ─────────────────────────────────────────────────
    all_results = []
    for combo in combos:
        r = run_one_combo(
            model_type, task, lang, n, K,
            combo, train_items, eval_items, base_score,
            out_dir, device, max_steps,
        )
        all_results.append(r)

    # ── Aggregate summary ──────────────────────────────────────────────────────
    summary = _aggregate_summary(all_results, base_score, best_single,
                                 model_type, task, lang, n, K, is_flat)
    summary_file = out_dir / "combo_summary.json"
    json.dump(summary, open(summary_file, "w"), indent=2)
    _print_combo_summary(summary)
    return summary


# =============================================================================
# SUMMARY HELPERS
# =============================================================================

def _aggregate_summary(
    all_results: List[Dict],
    base_score: float,
    best_single: float,
    model_type: str,
    task: str,
    lang: str,
    n: int,
    K: int,
    is_flat: bool,
) -> Dict:
    import numpy as np

    def group_stats(results: List[Dict]) -> Dict:
        scores = [r["score"] for r in results if "score" in r]
        if not scores:
            return {}
        return {
            "mean": float(np.mean(scores)),
            "std":  float(np.std(scores)),
            "max":  float(np.max(scores)),
            "n":    len(scores),
            "all_scores": scores,
        }

    in_results   = [r for r in all_results if r.get("combo_type") == "in"]
    out_results  = [r for r in all_results if r.get("combo_type") == "out"]
    mix_results  = [r for r in all_results if r.get("combo_type") == "mix"]

    summary = {
        "model": model_type, "task": task, "lang": lang,
        "n_samples": n, "K": K, "is_flat": is_flat,
        "base_score": base_score,
        "best_single_layer": best_single,
        "C1_in":  group_stats(in_results),
        "C2_out": group_stats(out_results),
        "C3_mix": group_stats(mix_results),
        "hypothesis_supported": False,
    }

    c1 = (summary["C1_in"]  or {}).get("mean", 0) or 0
    c2 = (summary["C2_out"] or {}).get("mean", 0) or 0
    c3 = (summary["C3_mix"] or {}).get("mean", 0) or 0
    summary["hypothesis_supported"] = bool(c1 > c3 > c2 and c1 > c2)
    summary["c1_vs_best_single"] = c1 - best_single
    return summary


def _print_combo_summary(s: Dict) -> None:
    print(f"\n  {'='*55}")
    print(f"  COMBO SUMMARY | K={s['K']} | n={s['n_samples']}")
    print(f"  {'─'*55}")
    print(f"  Base score:       {s['base_score']:.4f}")
    print(f"  Best single layer:{s['best_single_layer']:.4f}")
    for key, label in [("C1_in", "C1 (in-region)"),
                       ("C2_out", "C2 (out-region)"),
                       ("C3_mix", "C3 (mixed)")]:
        g = s.get(key) or {}
        if g:
            print(f"  {label:<18}: {g.get('mean', 0):.4f} ± {g.get('std', 0):.4f}")
    hyp = "✓ SUPPORTED" if s.get("hypothesis_supported") else "✗ NOT supported"
    print(f"  Hypothesis (C1>C3>C2): {hyp}")
    print(f"  C1 vs best single Δ:   {s.get('c1_vs_best_single', 0):+.4f}")
    print(f"  {'='*55}")
