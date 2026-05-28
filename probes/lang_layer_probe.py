"""
probes/lang_layer_probe.py
==========================
RQ1 Mechanistic Analysis — Three Layer-Level Probing Experiments (Section 3.3).

E1-LIP:  Language Identity Probe
E2-CLRA: Cross-Lingual Representation Alignment
E3-FALD: FFN vs Attention Language Divergence

All three run on the same set of XM3600 images presented with prompts in
PROBE_LANGS = [en, ar, ko, id, hi], using registered forward hooks to
collect hidden states in a single pass per (image, language) pair.

Output: outputs/lang_probe/<model>/results_<model>.json + figures
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from configs.settings import (
    PROBE_LAYERS, PROBE_LANGS, LANG_NAMES, CAP_PROMPTS, OUT_LANG_PROBE,
    LIP_C, LIP_CV_FOLDS,
)
from models.loader import load_model
from models.inputs import make_inputs
from data.xm3600 import load_xm3600_multilingual


# =============================================================================
# HIDDEN STATE COLLECTION
# =============================================================================

@torch.no_grad()
def collect_all(
    model,
    proc,
    lm,
    model_type: str,
    items: List[Dict],
    langs: List[str],
    device: str,
) -> List[Dict]:
    """
    For each (image, language) pair, run one forward pass and collect:
      - last_token hidden state at each probe layer
      - FFN sub-layer output at each probe layer (last token)
      - Attention sub-layer output at each probe layer (last token)
      - Mean of image-token hidden states at each probe layer

    Returns list of records (one per image × language).
    """
    records = []

    for it in tqdm(items, desc="  Collecting hidden states"):
        image = it["image"]

        for lang in langs:
            question = CAP_PROMPTS.get(lang, CAP_PROMPTS["en"])
            inp      = make_inputs(proc, model_type, image, question, device)
            if inp is None:
                continue

            saved_block = {}
            saved_ffn   = {}
            saved_attn  = {}

            def block_hook(L):
                def fn(_, __, out):
                    h = out[0] if isinstance(out, tuple) else out
                    saved_block[L] = h[0, -1, :].cpu().float().numpy()
                return fn

            def ffn_hook(L):
                def fn(_, __, out):
                    h = out[0] if isinstance(out, tuple) else out
                    saved_ffn[L] = h[0, -1, :].cpu().float().numpy()
                return fn

            def attn_hook(L):
                def fn(_, __, out):
                    h = out[0] if isinstance(out, tuple) else out
                    saved_attn[L] = h[0, -1, :].cpu().float().numpy()
                return fn

            handles = []
            for L in PROBE_LAYERS:
                handles.append(lm[L].register_forward_hook(block_hook(L)))
                handles.append(lm[L].mlp.register_forward_hook(ffn_hook(L)))
                handles.append(lm[L].self_attn.register_forward_hook(attn_hook(L)))

            try:
                model(**inp)
            finally:
                for h in handles:
                    h.remove()

            # Collect image token positions for CLRA
            img_hidden = _collect_image_tokens(model, inp, lm, model_type,
                                               device, PROBE_LAYERS)

            rec = {
                "image_key": it.get("image_key", ""),
                "lang":      lang,
                "block":     saved_block,    # {L: np.array}
                "ffn":       saved_ffn,
                "attn":      saved_attn,
                "img":       img_hidden,     # {L: np.array} (mean over img tokens)
            }
            records.append(rec)

    return records


def _collect_image_tokens(model, inp, lm, model_type, device, layers) -> Dict[int, np.ndarray]:
    """Collect mean of image-token hidden states at each layer."""
    # Image tokens are at positions where input_ids == special image token
    ids = inp["input_ids"][0]
    if model_type == "pangea":
        img_mask = (ids == -200)
    else:
        img_mask = torch.zeros_like(ids, dtype=torch.bool)

    img_positions = img_mask.nonzero(as_tuple=True)[0].tolist()
    if not img_positions:
        return {}

    saved_img = {}
    def img_hook(L):
        def fn(_, __, out):
            h = out[0] if isinstance(out, tuple) else out
            positions = torch.tensor(img_positions, device=h.device)
            img_h = h[0, positions, :].float().mean(0).cpu().numpy()
            saved_img[L] = img_h
        return fn

    handles = [lm[L].register_forward_hook(img_hook(L)) for L in layers]
    try:
        with torch.no_grad():
            model(**inp)
    finally:
        for h in handles:
            h.remove()
    return saved_img


# =============================================================================
# E1-LIP: Language Identity Probe
# =============================================================================

def run_lip(records: List[Dict], langs: List[str]) -> Dict[int, float]:
    """
    Train a logistic regression at each probe layer to predict language
    from last-token hidden state. Return CV accuracy per layer.
    LIP(L) is reported as above-chance: raw - 1/n_langs.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import StratifiedKFold

    n_langs = len(langs)
    lang2id = {l: i for i, l in enumerate(langs)}

    results = {}
    for L in PROBE_LAYERS:
        X = np.array([r["block"][L] for r in records if L in r.get("block", {})])
        y = np.array([lang2id[r["lang"]] for r in records if L in r.get("block", {})])

        if len(X) < n_langs * 2:
            results[L] = 0.0
            continue

        scaler = StandardScaler()
        Xs     = scaler.fit_transform(X)
        skf    = StratifiedKFold(n_splits=LIP_CV_FOLDS, shuffle=True, random_state=42)

        cv_accs = []
        for train_idx, val_idx in skf.split(Xs, y):
            clf = LogisticRegression(C=LIP_C, max_iter=1000, solver="lbfgs",
                                     multi_class="multinomial", random_state=42)
            clf.fit(Xs[train_idx], y[train_idx])
            cv_accs.append(clf.score(Xs[val_idx], y[val_idx]))

        raw_acc = float(np.mean(cv_accs))
        results[L] = raw_acc - (1.0 / n_langs)   # above-chance

    return results


# =============================================================================
# E2-CLRA: Cross-Lingual Representation Alignment
# =============================================================================

def run_clra(records: List[Dict], langs: List[str]) -> Dict[str, Dict[int, float]]:
    """
    Compute mean cosine similarity between same-image different-language
    representations, separately for text tokens (last) and image tokens (mean).
    """
    from itertools import combinations

    # Group records by image_key
    by_image: Dict[str, Dict[str, Dict]] = defaultdict(dict)
    for r in records:
        by_image[r["image_key"]][r["lang"]] = r

    text_sims: Dict[int, List[float]] = defaultdict(list)
    img_sims:  Dict[int, List[float]] = defaultdict(list)

    for key, lang_recs in by_image.items():
        for la, lb in combinations(langs, 2):
            if la not in lang_recs or lb not in lang_recs:
                continue
            ra, rb = lang_recs[la], lang_recs[lb]

            for L in PROBE_LAYERS:
                ha = ra["block"].get(L)
                hb = rb["block"].get(L)
                if ha is not None and hb is not None:
                    sim = _cosine(ha, hb)
                    text_sims[L].append(sim)

                ia = ra["img"].get(L)
                ib = rb["img"].get(L)
                if ia is not None and ib is not None:
                    sim = _cosine(ia, ib)
                    img_sims[L].append(sim)

    text_mean = {L: float(np.mean(v)) for L, v in text_sims.items() if v}
    img_mean  = {L: float(np.mean(v)) for L, v in img_sims.items()  if v}
    return {"text": text_mean, "img": img_mean}


# =============================================================================
# E3-FALD: FFN vs Attention Language Divergence
# =============================================================================

def run_fald(records: List[Dict], langs: List[str]) -> Dict[str, Dict[int, float]]:
    """
    Compute cosine distance (1 - cosine_sim) between FFN and Attention outputs
    for the same image in different languages.
    Higher divergence → that component carries more language-specific signal.
    """
    from itertools import combinations

    by_image: Dict[str, Dict[str, Dict]] = defaultdict(dict)
    for r in records:
        by_image[r["image_key"]][r["lang"]] = r

    ffn_divs:  Dict[int, List[float]] = defaultdict(list)
    attn_divs: Dict[int, List[float]] = defaultdict(list)

    for key, lang_recs in by_image.items():
        for la, lb in combinations(langs, 2):
            if la not in lang_recs or lb not in lang_recs:
                continue
            ra, rb = lang_recs[la], lang_recs[lb]

            for L in PROBE_LAYERS:
                fa, fb = ra["ffn"].get(L), rb["ffn"].get(L)
                if fa is not None and fb is not None:
                    ffn_divs[L].append(1.0 - _cosine(fa, fb))

                aa, ab = ra["attn"].get(L), rb["attn"].get(L)
                if aa is not None and ab is not None:
                    attn_divs[L].append(1.0 - _cosine(aa, ab))

    ffn_mean  = {L: float(np.mean(v)) for L, v in ffn_divs.items()  if v}
    attn_mean = {L: float(np.mean(v)) for L, v in attn_divs.items() if v}
    return {"ffn": ffn_mean, "attn": attn_mean}


# =============================================================================
# HELPERS
# =============================================================================

def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-10 or nb < 1e-10:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# =============================================================================
# MAIN RUNNER
# =============================================================================

def run_lang_probe(
    model_type: str,
    langs: List[str] = PROBE_LANGS,
    n: int = 150,
    device: str = "cuda",
    out_dir: Optional[Path] = None,
    force: bool = False,
) -> Dict:
    """Run all three RQ1 probing experiments for one model."""
    if out_dir is None:
        out_dir = OUT_LANG_PROBE / model_type
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_file = out_dir / f"results_{model_type}.json"
    if cache_file.exists() and not force:
        print(f"  [cached] {cache_file}")
        return json.load(open(cache_file))

    print(f"\n{'='*60}")
    print(f"  Language Layer Probe | {model_type.upper()} | n={n}")
    print(f"  Languages: {[LANG_NAMES.get(l, l) for l in langs]}")
    print(f"{'='*60}")

    # Data
    items = load_xm3600_multilingual(langs, n=n)
    print(f"  Loaded {len(items)} multilingual images")

    # Model
    proc, model, lm, tok = load_model(model_type, device)

    # Hidden state collection
    records = collect_all(model, proc, lm, model_type, items, langs, device)
    del model; torch.cuda.empty_cache()
    print(f"  Collected {len(records)} records ({len(items)} images × {len(langs)} langs)")

    # Three experiments
    print("\n  E1-LIP: Language Identity Probe …")
    lip = run_lip(records, langs)

    print("\n  E2-CLRA: Cross-Lingual Representation Alignment …")
    clra = run_clra(records, langs)

    print("\n  E3-FALD: FFN vs Attention Divergence …")
    fald = run_fald(records, langs)

    # Save
    results = {
        "model":     model_type,
        "langs":     langs,
        "n_images":  len(items),
        "n_records": len(records),
        "E1_lip":    {str(k): v for k, v in lip.items()},
        "E2_clra":   {"text": {str(k): v for k, v in clra["text"].items()},
                      "img":  {str(k): v for k, v in clra["img"].items()}},
        "E3_fald":   {"ffn":  {str(k): v for k, v in fald["ffn"].items()},
                      "attn": {str(k): v for k, v in fald["attn"].items()}},
    }
    json.dump(results, open(cache_file, "w"), indent=2)
    print(f"\n  Results → {cache_file}")

    _print_summary(lip, clra, fald)
    _make_figures({"E1_lip": lip, "E2_clra": clra, "E3_fald": fald},
                  out_dir, model_type, langs)
    return results


# =============================================================================
# SUMMARY + FIGURES
# =============================================================================

def _print_summary(lip, clra, fald) -> None:
    if lip:
        min_L = min(lip, key=lip.get); max_L = max(lip, key=lip.get)
        print(f"\n  LIP: language-neutral zone at L{min_L} (Δacc={lip[min_L]:.3f})")
        print(f"       language-specific peak at L{max_L} (Δacc={lip[max_L]:.3f})")
    if clra:
        avg_img  = np.mean(list(clra["img"].values()))  if clra.get("img")  else 0
        avg_text = np.mean(list(clra["text"].values())) if clra.get("text") else 0
        print(f"  CLRA: avg img sim={avg_img:.3f}  avg text sim={avg_text:.3f}")
        print(f"        Visual tokens {'ARE' if avg_img > avg_text + 0.05 else 'NOT clearly'} "
              f"more language-agnostic ✓")
    if fald and fald.get("ffn") and fald.get("attn"):
        ffn_dom = [L for L in PROBE_LAYERS
                   if fald["ffn"].get(L, 0) > fald["attn"].get(L, 0)]
        print(f"  FALD: FFN dominates language routing at: {ffn_dom}")


def _make_figures(results_int: Dict, out_dir: Path, model_type: str, langs: List[str]) -> None:
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        layers = PROBE_LAYERS

        # E1-LIP
        ax = axes[0]
        lip = results_int.get("E1_lip", {})
        ax.plot(layers, [lip.get(L, 0) for L in layers], "o-", color="#2196F3", lw=2)
        ax.axhline(0, color="gray", ls="--", lw=1)
        ax.set_title(f"E1-LIP | {model_type.upper()}", fontweight="bold")
        ax.set_xlabel("Layer"); ax.set_ylabel("Above-chance accuracy"); ax.grid(alpha=0.3)

        # E2-CLRA
        ax = axes[1]
        clra = results_int.get("E2_clra", {})
        ax.plot(layers, [clra.get("text", {}).get(L, 0) for L in layers],
                "o-", color="#FF5722", lw=2, label="Text tokens")
        ax.plot(layers, [clra.get("img",  {}).get(L, 0) for L in layers],
                "s-", color="#4CAF50", lw=2, label="Image tokens")
        ax.set_title(f"E2-CLRA | {model_type.upper()}", fontweight="bold")
        ax.set_xlabel("Layer"); ax.set_ylabel("Cosine similarity"); ax.legend(); ax.grid(alpha=0.3)

        # E3-FALD
        ax = axes[2]
        fald = results_int.get("E3_fald", {})
        ax.plot(layers, [fald.get("ffn",  {}).get(L, 0) for L in layers],
                "o-", color="#9C27B0", lw=2, label="FFN")
        ax.plot(layers, [fald.get("attn", {}).get(L, 0) for L in layers],
                "s-", color="#FF9800", lw=2, label="Attention")
        ax.set_title(f"E3-FALD | {model_type.upper()}", fontweight="bold")
        ax.set_xlabel("Layer"); ax.set_ylabel("Cosine distance"); ax.legend(); ax.grid(alpha=0.3)

        plt.suptitle(f"RQ1 Mechanistic Analysis — {model_type.upper()}", fontsize=13, fontweight="bold")
        plt.tight_layout()
        fig.savefig(out_dir / f"figure_combined_{model_type}.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Figure → {out_dir / f'figure_combined_{model_type}.png'}")
    except Exception as e:
        print(f"  [figure skipped: {e}]")
