"""
data/base.py
============
Shared data utilities: image loading, train/eval splitting, grey baseline.
All dataset loaders return lists of dicts with a consistent schema.

Common item schema:
  {
      "image":    PIL.Image,          # RGB
      "question": str,                # text prompt fed to model
      "answer":   str | int | None,   # ground-truth label / string
      "label":    int | None,         # numeric label for binary tasks
      "refs":     List[str] | None,   # reference captions for CIDEr
      "lang":     str,                # language code
      "image_key": str,               # stable identifier for the image
  }
"""

from __future__ import annotations

import io
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


# =============================================================================
# GREY BASELINE IMAGE
# =============================================================================

def make_grey_image(size: Tuple[int, int] = (336, 336)) -> Image.Image:
    """Return a neutral mid-grey RGB image used as the IDP-T baseline."""
    arr = np.full((*size, 3), 128, dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


GREY_IMAGE = make_grey_image()   # singleton; re-use across calls


# =============================================================================
# IMAGE LOADING HELPERS
# =============================================================================

def load_image_from_path(path: str | Path) -> Optional[Image.Image]:
    """Load and return an RGB PIL image from disk, or None on failure."""
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None


def load_image_from_bytes(raw: bytes) -> Optional[Image.Image]:
    """Load an RGB PIL image from raw bytes (HuggingFace datasets), or None."""
    try:
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return None


def image_from_hf_field(field) -> Optional[Image.Image]:
    """
    Safely extract a PIL image from a HuggingFace dataset image field.
    Handles dict-with-bytes, PIL.Image, and path strings.
    """
    if isinstance(field, Image.Image):
        return field.convert("RGB")
    if isinstance(field, dict):
        raw = field.get("bytes") or field.get("path")
        if isinstance(raw, bytes):
            return load_image_from_bytes(raw)
        if isinstance(raw, str):
            return load_image_from_path(raw)
    if isinstance(field, (str, Path)):
        return load_image_from_path(field)
    return None


# =============================================================================
# TRAIN / EVAL SPLIT
# =============================================================================

def split_items(
    items: List[Dict],
    train_n: int,
    eval_n: Optional[int],
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Reproducible train/eval split.
    - Shuffles items with the given seed.
    - Takes first `train_n` for training, next `eval_n` for evaluation.
    - If eval_n is None, use all remaining items after train split.
    """
    rng = random.Random(seed)
    items = list(items)
    rng.shuffle(items)
    train = items[:train_n]
    rest  = items[train_n:]
    if eval_n is not None:
        rest = rest[:eval_n]
    return train, rest


def balanced_binary_split(
    items: List[Dict],
    n: int,
    label_key: str = "label",
    seed: int = 42,
) -> List[Dict]:
    """
    Return up to n items balanced across binary labels (0/1).
    Used for LDP probe to ensure 50/50 Yes/No split.
    """
    rng = random.Random(seed)
    pos = [x for x in items if x.get(label_key) == 1]
    neg = [x for x in items if x.get(label_key) == 0]
    rng.shuffle(pos); rng.shuffle(neg)
    half = min(n // 2, len(pos), len(neg))
    balanced = pos[:half] + neg[:half]
    rng.shuffle(balanced)
    return balanced
