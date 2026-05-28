"""
data/xm3600.py
==============
XM3600 (CrossModal-3600) multilingual captioning dataset loader.

Data lives at:
  DATA_ROOT/crossmodal3600/images/      — JPEG images
  DATA_ROOT/crossmodal3600/captions.jsonl — one JSON object per line

Each captions.jsonl line has the format:
  {
    "image/key": "<key>",
    "<lang>": "<caption>" | {"caption": "<str>"} | {"caption": ["<str>", ...]},
    ...
  }

Loaded items conform to the common schema in data/base.py:
  image_key, image (PIL), question (CAP_PROMPT[lang]), refs ([captions]), lang
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

from configs.settings import XM3600_IMGS, XM3600_CAPS, CAP_PROMPTS
from data.base import load_image_from_path, split_items


# =============================================================================
# CAPTION INDEX BUILDER
# =============================================================================

def _build_cap_index(langs: List[str]) -> Dict[str, Dict[str, List[str]]]:
    """
    Parse captions.jsonl and build:
      cap_index[image_key][lang] = [caption1, caption2, ...]
    Only retains entries that have at least one caption in every requested lang.
    """
    cap_index: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))

    with open(XM3600_CAPS, encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = item.get("image/key", "")
            if not key:
                continue
            for lang in langs:
                val = item.get(lang)
                if val is None:
                    continue
                if isinstance(val, str):
                    cap_index[key][lang].append(val)
                elif isinstance(val, dict):
                    cap = val.get("caption", "")
                    if isinstance(cap, list):
                        cap_index[key][lang].extend([c for c in cap if isinstance(c, str)])
                    elif isinstance(cap, str):
                        cap_index[key][lang].append(cap)
                elif isinstance(val, list):
                    for c in val:
                        if isinstance(c, str):
                            cap_index[key][lang].append(c)
                        elif isinstance(c, dict):
                            s = c.get("caption", "")
                            if isinstance(s, str):
                                cap_index[key][lang].append(s)

    # Filter: keep only keys that have captions in all requested languages
    valid = {k: v for k, v in cap_index.items()
             if all(len(v.get(l, [])) > 0 for l in langs)}
    return valid


# =============================================================================
# PUBLIC API
# =============================================================================

def load_xm3600(
    lang: str,
    n: Optional[int] = None,
    split: str = "all",        # "all" | "train" | "eval"
    train_n: int = 500,
    eval_n:  int = 500,
    seed: int = 42,
) -> List[Dict]:
    """
    Load XM3600 items for a single language.

    Returns list of dicts:
      image_key, image (PIL), question (str), refs (List[str]), lang (str)

    Args:
      lang:    target language code (e.g. "id", "ko", "en")
      n:       total items to load before splitting (None = all available)
      split:   "all" returns everything; "train"/"eval" returns the appropriate split
      train_n: size of training split
      eval_n:  size of eval split
      seed:    shuffle seed
    """
    # Build index for both the target lang and English (needed for train labels)
    needed_langs = list({lang, "en"}) if lang != "en" else ["en"]
    cap_index = _build_cap_index(needed_langs)

    keys = sorted(cap_index.keys())   # deterministic order before shuffle
    rng  = random.Random(seed)
    rng.shuffle(keys)
    if n is not None:
        keys = keys[:n]

    items = []
    for key in keys:
        img_path = XM3600_IMGS / f"{key}.jpg"
        if not img_path.exists():
            # Try .jpeg and .png extensions
            for ext in (".jpeg", ".png"):
                alt = img_path.with_suffix(ext)
                if alt.exists():
                    img_path = alt
                    break
            else:
                continue

        image = load_image_from_path(img_path)
        if image is None:
            continue

        refs = cap_index[key].get(lang, [])
        if not refs:
            continue

        items.append({
            "image_key": key,
            "image":     image,
            "question":  CAP_PROMPTS.get(lang, CAP_PROMPTS["en"]),
            "refs":      refs,
            "answer":    refs[0],    # first caption as primary answer
            "label":     None,
            "lang":      lang,
        })

    if split == "train":
        return split_items(items, train_n, None, seed)[0]
    if split == "eval":
        return split_items(items, train_n, eval_n, seed)[1]
    return items


def load_xm3600_multilingual(
    langs: List[str],
    n: int = 150,
    seed: int = 42,
) -> List[Dict]:
    """
    Load items that have captions in ALL requested languages.
    Returns list of dicts:
      image_key, image (PIL), lang_caps {lang: [captions]}

    Used by the RQ1 language probing experiments.
    """
    cap_index = _build_cap_index(langs)
    keys = sorted(cap_index.keys())
    rng  = random.Random(seed)
    rng.shuffle(keys)
    keys = keys[:n]

    items = []
    for key in keys:
        img_path = XM3600_IMGS / f"{key}.jpg"
        for ext in (".jpg", ".jpeg", ".png"):
            p = XM3600_IMGS / f"{key}{ext}"
            if p.exists():
                img_path = p
                break
        image = load_image_from_path(img_path)
        if image is None:
            continue
        items.append({
            "image_key": key,
            "image":     image,
            "lang_caps": dict(cap_index[key]),
        })

    return items
