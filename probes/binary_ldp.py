"""
probes/binary_ldp.py
====================
RQ1 — Binary Linear Decodability Profile (Section 3.4.3).

Applied to MaRVL (True/False) and Multilingual POPE (Yes/No).
Uses English POPE (adversarial) as the probe dataset since LJN and IDP-T
are not meaningful for binary tasks (see thesis Section 3.4.3).

LDP(L) = 3-fold stratified CV accuracy of LogReg(C=0.01) on balanced
         English POPE items at the last-token hidden state of layer L.

A layer is "decodable" if LDP(L) > LDP_THRESHOLD (0.55).
The proxy defines the predicted fine-tuning zone as all decodable layers.

Output: outputs/ldp/ldp_<model>.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from tqdm import tqdm

from configs.settings import (
    PROBE_LAYERS, OUT_LDP, LDP_C, LDP_THRESHOLD, LDP_CV_FOLDS,
)
from models.loader import load_model
from models.inputs import make_inputs
from data.pope_ml import load_pope_multilingual
from data.base import balanced_binary_split


# =============================================================================
# FEATURE EXTRACTION
# =============================================================================

@torch.no_grad()
def extract_features(
    model,
    proc,
    model_type: str,
    lm,
    items: List[Dict],
    device: str,
    n: int = 300,
) -> tuple:
    """
    Run forward passes and collect last-token hidden state at each probe layer.

    Returns:
      X  — {layer: List[np.ndarray]}
      y  — np.ndarray of binary labels (0/1)
    """
    X: Dict[int, List[np.ndarray]] = {L: [] for L in PROBE_LAYERS}
    y: List[int] = []

    for it in tqdm(items[:n], desc="  Extracting features"):
        inp = make_inputs(proc, model_type, it["image"], it["question"], device)
        if inp is None:
            continue

        saved: Dict[int, np.ndarray] = {}

        def hook(L):
            def fn(_, __, out):
                h = out[0] if isinstance(out, tuple) else out
                saved[L] = h[0, -1, :].cpu().float().numpy()
            return fn

        handles = [lm[L].register_forward_hook(hook(L)) for L in PROBE_LAYERS]
        try:
            model(**inp)
        finally:
            for h in handles:
                h.remove()

        for L in PROBE_LAYERS:
            if L in saved:
                X[L].append(saved[L])

        y.append(int(it.get("label", 0)))

    # Truncate X to the number of successfully processed items
    n_ok = len(y)
    X    = {L: v[:n_ok] for L, v in X.items()}
    print(f"  Extracted {n_ok} items")
    return X, np.array(y)


# =============================================================================
# LDP COMPUTATION
# =============================================================================

def compute_ldp(
    X: Dict[int, List[np.ndarray]],
    y: np.ndarray,
    cv_folds: int = LDP_CV_FOLDS,
) -> Dict:
    """
    Fit LogReg (C=LDP_C) at each probe layer and report training + CV accuracy.

    Returns dict with per-layer scores, min layer, and decodable zone.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import StratifiedKFold

    results:  Dict[int, float] = {}
    cv_scores: Dict[int, float] = {}

    print(f"\n  LDP Profile (C={LDP_C}, threshold={LDP_THRESHOLD})\n")
    print(f"  {'Layer':>5}  {'Train':>8}  {'CV':>8}   Signal")
    print(f"  {'─'*42}")

    for L in PROBE_LAYERS:
        if not X.get(L):
            results[L] = 0.0; cv_scores[L] = 0.0; continue

        Xl = np.stack(X[L])
        if len(Xl) < cv_folds * 2:
            results[L] = 0.0; cv_scores[L] = 0.0; continue

        scaler = StandardScaler()
        Xs     = scaler.fit_transform(Xl)

        clf = LogisticRegression(
            C=LDP_C, max_iter=1000, solver="lbfgs", random_state=42
        )
        clf.fit(Xs, y)
        train_acc = clf.score(Xs, y)

        skf      = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        cv_accs  = []
        for tr_idx, va_idx in skf.split(Xs, y):
            clf_cv = LogisticRegression(
                C=LDP_C, max_iter=1000, solver="lbfgs", random_state=42
            )
            clf_cv.fit(Xs[tr_idx], y[tr_idx])
            cv_accs.append(clf_cv.score(Xs[va_idx], y[va_idx]))
        cv_mean = float(np.mean(cv_accs))

        results[L]   = float(train_acc)
        cv_scores[L] = cv_mean

        if train_acc > 0.85:
            status = "✓ Strong"
        elif train_acc > LDP_THRESHOLD:
            status = "✓ Good"
        elif train_acc > 0.50:
            status = "Marginal"
        else:
            status = "Weak"

        print(f"  L{L:2d}  {train_acc:8.4f}  {cv_mean:8.4f}   {status}")

    min_L       = min(results, key=results.get)
    min_acc     = results[min_L]
    all_above   = all(v > LDP_THRESHOLD for v in results.values())
    decodable   = [L for L, v in results.items() if v > LDP_THRESHOLD]

    print(f"\n  → LDP_min = L{min_L} = {min_acc:.4f}")
    print(f"  → All above {LDP_THRESHOLD}: {'YES' if all_above else 'NO'}")
    print(f"  → Decodable layers: {decodable}")
    print(f"  → Prediction: {'layer-agnostic (all decodable)' if all_above else f'{len(decodable)}/{len(PROBE_LAYERS)} layers decodable'}")

    return {
        "acc":             {str(L): v for L, v in results.items()},
        "cv_acc":          {str(L): v for L, v in cv_scores.items()},
        "min_layer":       int(min_L),
        "min_acc":         float(min_acc),
        "all_above":       bool(all_above),
        "decodable":       [int(L) for L in decodable],
        "prediction":      "layer-agnostic" if all_above else "partial",
        "n":               int(len(y)),
    }


# =============================================================================
# MAIN RUNNER
# =============================================================================

def run_ldp_probe(
    model_type: str,
    n: int = 300,
    device: str = "cuda",
    out_dir: Optional[Path] = None,
    force: bool = False,
) -> Dict:
    """
    Run the Binary LDP probe for one model on balanced English POPE.

    Returns the full results dict.
    """
    if out_dir is None:
        out_dir = OUT_LDP
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_file = out_dir / f"ldp_{model_type}.json"
    if cache_file.exists() and not force:
        print(f"  [cached] {cache_file}")
        return json.load(open(cache_file))

    print(f"\n{'='*55}")
    print(f"  Binary LDP Probe | {model_type.upper()} | n={n}")
    print(f"{'='*55}")

    # Load balanced English POPE (adversarial)
    raw_items = load_pope_multilingual(
        lang="en", n=n * 3, split="all", seed=42
    )
    items = balanced_binary_split(raw_items, n=n, seed=42)
    print(f"  Loaded {len(items)} balanced English POPE items "
          f"(yes={sum(i['label']==1 for i in items)}, "
          f"no={sum(i['label']==0 for i in items)})")

    # Model
    proc, model, lm, tok = load_model(model_type, device)

    # Extract features
    X, y = extract_features(model, proc, model_type, lm, items, device, n=n)
    del model; torch.cuda.empty_cache()

    # Compute LDP
    ldp = compute_ldp(X, y)

    result = {
        "model":       model_type,
        "n":           n,
        "LDP_C":       LDP_C,
        "threshold":   LDP_THRESHOLD,
        **ldp,
    }

    json.dump(result, open(cache_file, "w"), indent=2)
    print(f"\n  Results → {cache_file}")
    _make_ldp_figure(ldp, out_dir, model_type)
    return result


# =============================================================================
# FIGURE
# =============================================================================

def _make_ldp_figure(ldp: Dict, out_dir: Path, model_type: str) -> None:
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        layers   = PROBE_LAYERS
        train_acc = [float(ldp["acc"].get(str(L), 0)) for L in layers]
        cv_acc    = [float(ldp["cv_acc"].get(str(L), 0)) for L in layers]

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(layers, train_acc, "o-", color="#2196F3", lw=2, ms=7,
                label="Train accuracy")
        ax.plot(layers, cv_acc,   "s--", color="#FF9800", lw=2, ms=7,
                label="CV accuracy (3-fold)")
        ax.axhline(LDP_THRESHOLD, color="red", ls=":", lw=1.5,
                   label=f"Threshold ({LDP_THRESHOLD})")
        ax.axhline(0.5, color="gray", ls="--", lw=1, label="Chance (0.5)")

        # Shade decodable region
        decodable = [int(L) for L in ldp.get("decodable", [])]
        if decodable:
            ax.fill_between(
                layers, 0, 1,
                where=[L in decodable for L in layers],
                alpha=0.12, color="green", label="Decodable zone"
            )

        ax.set_xlabel("Layer"); ax.set_ylabel("Accuracy")
        ax.set_title(f"Binary LDP Probe | {model_type.upper()}", fontweight="bold")
        ax.set_ylim(0.4, 1.02); ax.legend(fontsize=9); ax.grid(alpha=0.3)
        ax.set_xticks(layers)

        out = out_dir / f"ldp_{model_type}.png"
        plt.tight_layout()
        plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close()
        print(f"  Figure → {out}")
    except Exception as e:
        print(f"  [figure skipped: {e}]")
