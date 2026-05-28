"""
models/delta.py
===============
Utilities for saving, loading, and applying weight deltas.

A delta is: Δθ^L = θ_trained - θ_base
saved as a gzip-compressed .pt.gz file containing:
  {"delta": {param_name: tensor, ...}, "meta": {...}}

Applying a delta to the base model at inference time allows independent
evaluation of each sweep point without storing full model copies.
"""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch


# =============================================================================
# SAVE
# =============================================================================

def save_delta(
    base_state: Dict[str, torch.Tensor],
    trained_state: Dict[str, torch.Tensor],
    path: str | Path,
    meta: Optional[Dict] = None,
) -> None:
    """
    Compute and save Δθ = trained - base for all keys in trained_state.
    Compresses with gzip; uses bfloat16 to halve disk usage.
    """
    delta = {}
    for k, v_trained in trained_state.items():
        v_base = base_state.get(k)
        if v_base is not None:
            delta[k] = (v_trained.float() - v_base.float()).to(torch.bfloat16).cpu()
        else:
            delta[k] = v_trained.to(torch.bfloat16).cpu()

    payload = {"delta": delta, "meta": meta or {}}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix != ".gz":
        path = path.with_suffix(path.suffix + ".gz")
    with gzip.open(path, "wb") as f:
        torch.save(payload, f)
    size_mb = path.stat().st_size / 1e6
    print(f"  Δθ saved → {path}  ({len(delta)} tensors, {size_mb:.1f} MB)")


# =============================================================================
# LOAD
# =============================================================================

def load_delta(path: str | Path) -> Dict[str, torch.Tensor]:
    """
    Load a delta from a .pt or .pt.gz file.
    Returns the raw state dict of delta tensors (on CPU, bfloat16).
    """
    p = Path(path)
    if p.suffix == ".gz":
        with gzip.open(p, "rb") as f:
            saved = torch.load(f, map_location="cpu", weights_only=False)
    else:
        saved = torch.load(p, map_location="cpu", weights_only=False)
    return saved.get("delta", saved)


# =============================================================================
# APPLY
# =============================================================================

def apply_delta(
    model,
    delta: Dict[str, torch.Tensor],
) -> Tuple[int, int]:
    """
    Apply a delta to model parameters in-place (strict=False).
    Adds Δθ to the corresponding parameters in `model`.

    Returns:
      (n_applied, n_unexpected) — number of tensors patched and skipped.
    """
    model_state = model.state_dict()
    n_applied   = 0
    n_unexpected = 0

    with torch.no_grad():
        for k, dv in delta.items():
            if k in model_state:
                model_state[k].add_(dv.to(model_state[k].device, model_state[k].dtype))
                n_applied += 1
            else:
                n_unexpected += 1

    print(f"  Δθ applied: {n_applied} tensors patched "
          f"(unexpected={n_unexpected})")
    return n_applied, n_unexpected


def load_and_apply_delta(model, path: str | Path) -> Tuple[int, int]:
    """Convenience: load delta file and apply to model in one call."""
    delta = load_delta(path)
    return apply_delta(model, delta)


# =============================================================================
# FFN STATE EXTRACTION
# =============================================================================

def extract_ffn_state(model, layer_indices: list) -> Dict[str, torch.Tensor]:
    """
    Extract a subset of model state — only the FFN (MLP) weights at the
    specified layer indices.  Used to compute Δθ^L after single-layer training.
    """
    prefix_map = {
        # Pangea / LLaVA-NeXT
        "model.model.language_model.layers.{L}.mlp",
        # Qwen2.5-VL
        "model.language_model.model.layers.{L}.mlp",
    }
    state = {}
    full  = model.state_dict()
    for k, v in full.items():
        for L in layer_indices:
            # Match any key that contains the layer index and mlp
            if f".{L}." in k and "mlp" in k:
                state[k] = v.clone().cpu()
    return state
