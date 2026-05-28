"""
data/pope_ml.py
===============
Multilingual POPE (Object Hallucination) dataset loader.

HuggingFace dataset: lmms-lab/POPE
  - Adversarial split (hardest, statistically co-occurring objects)
  - English POPE questions are translated to target languages
  - Binary Yes/No classification

Target languages: ar, hi, pt, bg (+ en as anchor)
Items conform to common schema in data/base.py.
  label: 1 = Yes, 0 = No
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional

from configs.settings import HF_CACHE_DIR
from data.base import image_from_hf_field, split_items, balanced_binary_split

# Question suffix per language (appended to translated question)
POPE_SUFFIX: Dict[str, str] = {
    "en": " Answer yes or no.",
    "ar": " أجب بنعم أو لا.",
    "hi": " हाँ या नहीं में उत्तर दें।",
    "pt": " Responda sim ou não.",
    "bg": " Отговорете с да или не.",
}


def load_pope_multilingual(
    lang: str,
    n: Optional[int] = None,
    split: str = "all",
    train_n: int = 500,
    eval_n:  int = 500,
    seed: int = 42,
    balanced: bool = False,
    subset: str = "adversarial",
) -> List[Dict]:
    """
    Load Multilingual POPE items for `lang`.

    Args:
      lang:    "en" | "ar" | "hi" | "pt" | "bg"
      split:   "all" | "train" | "eval"
      balanced: equal Yes/No (for LDP probe)
      subset:  "adversarial" (default) | "popular" | "random"
    """
    from datasets import load_dataset

    # For English, use the standard POPE adversarial split directly.
    # For other languages, we rely on the Full config which contains translations.
    hf_config = "Full" if lang != "en" else "adversarial"

    try:
        ds = load_dataset(
            "lmms-lab/POPE",
            hf_config,
            split=subset if lang == "en" else "test",
            cache_dir=str(HF_CACHE_DIR / "datasets"),
        )
    except Exception:
        ds = load_dataset(
            "lmms-lab/POPE",
            "Full",
            split="adversarial",
            cache_dir=str(HF_CACHE_DIR / "datasets"),
        )

    suffix = POPE_SUFFIX.get(lang, POPE_SUFFIX["en"])
    items = []

    for row in ds:
        # Support both translated question field and English question
        q_field = f"question_{lang}" if lang != "en" else "question"
        question = str(row.get(q_field) or row.get("question", "")).strip()
        if not question:
            continue
        question = question + suffix

        answer_str = str(row.get("answer", "")).strip().lower()
        label = 1 if answer_str in ("yes", "true", "1") else 0

        image = image_from_hf_field(row.get("image"))
        if image is None:
            continue

        items.append({
            "image_key": str(row.get("id", len(items))),
            "image":     image,
            "question":  question,
            "answer":    "yes" if label else "no",
            "refs":      None,
            "label":     label,
            "lang":      lang,
        })

    rng = random.Random(seed)
    rng.shuffle(items)
    if n is not None:
        items = items[:n]

    if balanced:
        return balanced_binary_split(items, n or len(items), seed=seed)

    if split == "train":
        return split_items(items, train_n, None, seed)[0]
    if split == "eval":
        return split_items(items, train_n, eval_n, seed)[1]
    return items
