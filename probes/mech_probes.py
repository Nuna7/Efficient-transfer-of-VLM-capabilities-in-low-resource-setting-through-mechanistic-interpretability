"""
probes/mech_probes.py
=====================
RQ1 Mechanistic Task Proxy Methods (Section 3.4).

LJN  — Logit-Jacobian Norm (Section 3.4.1)
       Gradient magnitude of task-relevant token log-probs w.r.t. last-token
       hidden state at each layer.  High LJN → layer is causally proximal
       to answer selection.  Applied to: xm3600 (caption nouns) and xgqa
       (first token of answer word).

IDP-T — Image Divergence Profile Threshold (Section 3.4.2)
        Per-layer cosine distance between real-image and grey-image hidden
        states at the last text token position, combined with a position
        penalty to identify the *onset* of stable cross-modal integration.
        Applied to: xm3600 and xgqa.

Both proxies are computed from English-only data.  The language-agnostic
task zone hypothesis (Section 3.4) predicts that predictions derived from
English items transfer to any target language within the same task.

Output: outputs/lang_probe/<model>/mech_proxy_<model>_<task>.json + figures
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from configs.settings import PROBE_LAYERS, OUT_LANG_PROBE, LANG_NAMES
from models.loader import load_model
from models.inputs import make_inputs
from data.base import make_grey_image


# =============================================================================
# SHARED UTILITIES
# =============================================================================

def _normalize_dict(d: Dict[int, float], name: str = "") -> Dict[int, float]:
    """Min-max normalize a layer→value dict to [0, 1]."""
    if not d:
        return d
    vals = list(d.values())
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-10:
        return {k: 0.0 for k in d}
    return {k: (v - lo) / (hi - lo) for k, v in d.items()}


# =============================================================================
# ENGLISH DATA LOADER (shared by both proxies)
# =============================================================================

def _load_en_items(task: str, n: int = 120) -> List[Dict]:
    """Load English items for the given task."""
    if task == "xm3600":
        from data.xm3600 import load_xm3600
        return load_xm3600("en", n=n * 2, split="eval", eval_n=n, seed=42)
    elif task == "xgqa":
        from data.xgqa import load_xgqa
        return load_xgqa("en", n=n * 2, split="eval", eval_n=n, seed=42)
    else:
        raise ValueError(f"LJN/IDP-T not applicable to task: {task!r}. "
                         f"Use LDP for binary tasks.")


# =============================================================================
# LJN — Logit-Jacobian Norm
# =============================================================================

def _get_target_tokens(item: Dict, task: str, tok) -> List[int]:
    """
    Extract task-relevant target token IDs from an item.

    xm3600: content words (nouns) from the English reference caption.
            Filtered with spaCy; up to 24 token IDs.
    xgqa:   first token of the ground-truth English answer word.
    """
    try:
        import spacy
        _nlp = spacy.load("en_core_web_sm")
    except Exception:
        _nlp = None

    if task == "xm3600":
        refs = item.get("refs") or [item.get("answer", "")]
        ref  = refs[0] if refs else ""
        if _nlp is not None:
            doc = _nlp(ref)
            words = [t.text for t in doc
                     if t.pos_ in {"NOUN", "PROPN"} and len(t.text) > 2]
        else:
            # Fallback: split and filter stopwords naively
            import re
            _STOP = {"the", "a", "an", "is", "are", "was", "were", "in", "on",
                     "at", "of", "and", "or", "with", "this", "that", "has"}
            words = [w for w in re.findall(r'\b\w{3,}\b', ref.lower())
                     if w not in _STOP]

        ids = []
        for w in words[:12]:
            tids = tok.encode(" " + w, add_special_tokens=False)
            if tids:
                ids.append(tids[0])
        return list(set(ids))[:24]

    elif task == "xgqa":
        ans  = item.get("answer", "")
        tids = tok.encode(" " + ans, add_special_tokens=False)
        if tids:
            return [tids[0]]
        tids = tok.encode(ans, add_special_tokens=False)
        return tids[:1]

    return []


def compute_ljn(
    model,
    proc,
    tok,
    model_type: str,
    items: List[Dict],
    task: str,
    device: str,
    n: int = 120,
) -> Dict[int, float]:
    """
    Compute Logit-Jacobian Norm at each probe layer.

    LJN(L) = mean over items of ||∇_{h_L(x)} loss(x)||_2

    where loss = -log Σ_{t ∈ T(x)} log P_θ(t|x) over the target token set T(x).

    Returns normalised dict {layer: score ∈ [0,1]}.
    """
    scores: Dict[int, List[float]] = {L: [] for L in PROBE_LAYERS}

    model.train()   # enable gradient computation through activations
    for p in model.parameters():
        p.requires_grad_(False)

    for it in tqdm(items[:n], desc="  LJN"):
        target_ids = _get_target_tokens(it, task, tok)
        if not target_ids:
            continue

        inp = make_inputs(proc, model_type, it["image"], it["question"], device)
        if inp is None:
            continue

        # Register hooks to capture and intercept hidden states with grad
        grads:  Dict[int, float] = {}
        probes: Dict[int, torch.Tensor] = {}

        def make_hook(L):
            def fn(_, __, out):
                h = out[0] if isinstance(out, tuple) else out
                probe = h[0, -1, :].detach().requires_grad_(True)
                probes[L] = probe
                # Replace output so gradient flows through our probe
                out_new = list(out) if isinstance(out, tuple) else [out]
                out_new[0] = torch.cat([
                    h[:, :-1, :],
                    probe.unsqueeze(0).unsqueeze(0),
                ], dim=1)
                return tuple(out_new) if isinstance(out, tuple) else out_new[0]
            return fn

        handles = [model.model.language_model.layers[L].register_forward_hook(
                       make_hook(L)) for L in PROBE_LAYERS]

        try:
            with torch.enable_grad():
                out = model(**inp)
                logits    = out.logits[0, -1, :]
                log_probs = F.log_softmax(logits.float(), dim=-1)
                loss = -torch.stack([log_probs[tid] for tid in target_ids
                                     if tid < len(log_probs)]).mean()
                loss.backward()

            for L in PROBE_LAYERS:
                if L in probes and probes[L].grad is not None:
                    scores[L].append(probes[L].grad.norm().item())

        except Exception as e:
            print(f"    [LJN warn] {e}")
        finally:
            for h in handles:
                h.remove()
            model.zero_grad(set_to_none=True)

    model.eval()

    raw = {L: float(np.mean(v)) if v else 0.0 for L, v in scores.items()}
    return _normalize_dict(raw, "LJN")


# =============================================================================
# IDP-T — Image Divergence Profile Threshold
# =============================================================================

@torch.no_grad()
def compute_idp_t(
    model,
    proc,
    tok,
    model_type: str,
    items: List[Dict],
    task: str,
    device: str,
    n: int = 120,
) -> Dict[int, float]:
    """
    Compute Image Divergence Profile Threshold at each probe layer.

    div(L, x) = 1 - cos(h_L(x, q), h_L(x_grey, q))   [last text token]

    IDP-T(L, x) = sqrt( div(L,x)/max_{L'} div(L',x)  ×  (1 - L/max(Φ)) )

    Returns normalised dict {layer: score ∈ [0,1]}.
    """
    grey_img = make_grey_image()
    max_L    = max(PROBE_LAYERS)

    scores: Dict[int, List[float]] = {L: [] for L in PROBE_LAYERS}

    for it in tqdm(items[:n], desc="  IDP-T"):
        question = it.get("question", "")

        inp_real = make_inputs(proc, model_type, it["image"], question, device)
        inp_grey = make_inputs(proc, model_type, grey_img,   question, device)
        if inp_real is None or inp_grey is None:
            continue

        hs_real: Dict[int, np.ndarray] = {}
        hs_grey: Dict[int, np.ndarray] = {}

        def make_hook(store):
            def fn(_, __, out):
                h = out[0] if isinstance(out, tuple) else out
                return h   # hooks registered per call below
            return fn

        # Forward pass — real image
        saved = {}
        def real_hook(L):
            def fn(_, __, out):
                h = out[0] if isinstance(out, tuple) else out
                saved[L] = h[0, -1, :].cpu().float().numpy()
            return fn
        handles = [model.model.language_model.layers[L].register_forward_hook(
                       real_hook(L)) for L in PROBE_LAYERS]
        try:
            model(**inp_real)
        finally:
            for h in handles: h.remove()
        hs_real = dict(saved)

        # Forward pass — grey image
        saved_g = {}
        def grey_hook(L):
            def fn(_, __, out):
                h = out[0] if isinstance(out, tuple) else out
                saved_g[L] = h[0, -1, :].cpu().float().numpy()
            return fn
        handles = [model.model.language_model.layers[L].register_forward_hook(
                       grey_hook(L)) for L in PROBE_LAYERS]
        try:
            model(**inp_grey)
        finally:
            for h in handles: h.remove()
        hs_grey = dict(saved_g)

        # Compute per-layer divergence
        divs = {}
        for L in PROBE_LAYERS:
            hr, hg = hs_real.get(L), hs_grey.get(L)
            if hr is None or hg is None:
                continue
            nr = np.linalg.norm(hr); ng = np.linalg.norm(hg)
            if nr < 1e-10 or ng < 1e-10:
                divs[L] = 0.0
            else:
                divs[L] = 1.0 - float(np.dot(hr, hg) / (nr * ng))

        if not divs:
            continue

        max_div = max(divs.values()) or 1e-10

        for L, div in divs.items():
            relative_div  = div / max_div
            position_pen  = 1.0 - L / max_L
            idp_score     = float(np.sqrt(relative_div * position_pen))
            scores[L].append(idp_score)

    raw = {L: float(np.mean(v)) if v else 0.0 for L, v in scores.items()}
    return _normalize_dict(raw, "IDP-T")


# =============================================================================
# MAIN RUNNER
# =============================================================================

def run_mech_probes(
    model_type: str,
    task: str,
    n: int = 120,
    device: str = "cuda",
    out_dir: Optional[Path] = None,
    force: bool = False,
) -> Dict:
    """
    Run LJN + IDP-T proxy methods for one (model, task) pair on English data.

    Returns dict with "LJN" and "IDP_T" layer score profiles.
    """
    if out_dir is None:
        out_dir = OUT_LANG_PROBE / model_type
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_file = out_dir / f"mech_proxy_{model_type}_{task}.json"
    if cache_file.exists() and not force:
        print(f"  [cached] {cache_file}")
        return json.load(open(cache_file))

    print(f"\n{'='*55}")
    print(f"  Mechanistic Proxy | {model_type.upper()} × {task.upper()} | n={n}")
    print(f"{'='*55}")

    items = _load_en_items(task, n=n)
    print(f"  Loaded {len(items)} English items")

    proc, model, lm, tok = load_model(model_type, device)

    print("\n  Computing LJN …")
    ljn = compute_ljn(model, proc, tok, model_type, items, task, device, n=n)

    print("\n  Computing IDP-T …")
    idp_t = compute_idp_t(model, proc, tok, model_type, items, task, device, n=n)

    del model; torch.cuda.empty_cache()

    # Combined: layers ranking high on both
    combo = {L: float(np.sqrt(ljn.get(L, 0) * idp_t.get(L, 0)))
             for L in PROBE_LAYERS}
    combo = _normalize_dict(combo, "combined")

    results = {
        "model": model_type,
        "task":  task,
        "n":     n,
        "LJN":   {str(k): v for k, v in ljn.items()},
        "IDP_T": {str(k): v for k, v in idp_t.items()},
        "combined": {str(k): v for k, v in combo.items()},
    }

    json.dump(results, open(cache_file, "w"), indent=2)
    print(f"\n  Results → {cache_file}")
    _print_proxy_summary(ljn, idp_t, combo, task, model_type)
    _make_proxy_figure(ljn, idp_t, combo, out_dir, model_type, task)
    return results


# =============================================================================
# SUMMARY + FIGURE
# =============================================================================

def _print_proxy_summary(ljn, idp_t, combo, task, model_type) -> None:
    print(f"\n  Proxy predictions | {model_type.upper()} × {task.upper()}")
    print(f"  {'Layer':>5}  {'LJN':>8}  {'IDP-T':>8}  {'Combined':>10}")
    print(f"  {'─'*40}")
    for L in PROBE_LAYERS:
        l = ljn.get(L, 0); i = idp_t.get(L, 0); c = combo.get(L, 0)
        mark = "◀ TOP" if c == max(combo.values()) else ""
        print(f"  L{L:2d}  {l:8.4f}  {i:8.4f}  {c:10.4f}  {mark}")
    best = max(combo, key=combo.get)
    print(f"\n  Predicted best layer: L{best} (combined={combo[best]:.4f})")


def _make_proxy_figure(ljn, idp_t, combo, out_dir, model_type, task) -> None:
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(12, 5))
        layers = PROBE_LAYERS

        ax.plot(layers, [ljn.get(L, 0)   for L in layers],
                "o-", color="#2196F3", lw=2, ms=7, label="LJN")
        ax.plot(layers, [idp_t.get(L, 0) for L in layers],
                "s-", color="#FF9800", lw=2, ms=7, label="IDP-T")
        ax.plot(layers, [combo.get(L, 0) for L in layers],
                "^--", color="#9C27B0", lw=1.5, ms=6, label="Combined (√LJN×IDP-T)")

        best = max(combo, key=combo.get)
        ax.axvline(best, color="#9C27B0", ls=":", lw=1.5,
                   label=f"Predicted layer L{best}")

        ax.set_xlabel("Layer"); ax.set_ylabel("Normalised score [0,1]")
        ax.set_title(f"Mechanistic Task Proxies | {model_type.upper()} × {task.upper()}",
                     fontweight="bold")
        ax.legend(fontsize=9); ax.grid(alpha=0.3)
        ax.set_xticks(layers)

        out = out_dir / f"mech_proxy_{model_type}_{task}.png"
        plt.tight_layout()
        plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close()
        print(f"  Figure → {out}")
    except Exception as e:
        print(f"  [figure skipped: {e}]")
