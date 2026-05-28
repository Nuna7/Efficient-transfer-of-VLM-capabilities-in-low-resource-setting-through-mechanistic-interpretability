"""
data/xgqa.py
============
xGQA (Cross-Lingual GQA) dataset loader.

HuggingFace dataset: floschne/xgqa
  - Each row: question (multilingual), answer (English), image (bytes)
  - Answers are always single English words

Items conform to common schema in data/base.py.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional

from configs.settings import HF_CACHE_DIR
from data.base import image_from_hf_field, split_items


def load_xgqa(
    lang: str,
    n: Optional[int] = None,
    split: str = "all",
    train_n: int = 500,
    eval_n:  int = 1000,
    seed: int = 42,
) -> List[Dict]:
    """
    Load xGQA items for `lang`.

    Args:
      lang:  language code (e.g. "id", "bn", "en")
      split: "all" | "train" | "eval"
    """
    from datasets import load_dataset

    ds = load_dataset(
        "floschne/xgqa",
        name=lang,
        split="test",
        cache_dir=str(HF_CACHE_DIR / "datasets"),
    )

    items = []
    for row in ds:
        image = image_from_hf_field(row.get("image"))
        if image is None:
            continue
        question = str(row.get("question", "")).strip()
        answer   = str(row.get("answer", "")).strip().lower()
        if not question or not answer:
            continue
        items.append({
            "image_key": str(row.get("question_id", len(items))),
            "image":     image,
            "question":  question,
            "answer":    answer,
            "refs":      None,
            "label":     None,
            "lang":      lang,
        })

    rng = random.Random(seed)
    rng.shuffle(items)
    if n is not None:
        items = items[:n]

    if split == "train":
        return split_items(items, train_n, None, seed)[0]
    if split == "eval":
        return split_items(items, train_n, eval_n, seed)[1]
    return items
