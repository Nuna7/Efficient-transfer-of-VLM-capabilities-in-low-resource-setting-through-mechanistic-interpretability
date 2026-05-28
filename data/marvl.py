"""
data/marvl.py
=============
MaRVL (Multicultural Reasoning over Vision and Language) dataset loader.

HuggingFace dataset: MaRVL (mc-coco/marvl)
  - Binary True/False classification over image pairs
  - Languages: id (Indonesian), tr (Turkish)
  - Images are culturally specific, natively authored (not translated)

Items conform to common schema in data/base.py.
  label: 1 = True, 0 = False
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional

from configs.settings import HF_CACHE_DIR
from data.base import image_from_hf_field, split_items, balanced_binary_split

# Prompt templates (True/False framing)
MARVL_PROMPTS: Dict[str, str] = {
    "id": "Pernyataan: {statement}\nApakah pernyataan ini benar atau salah berdasarkan gambar? Jawab dengan 'True' atau 'False'.",
    "tr": "Önerme: {statement}\nBu ifade görüntüye göre doğru mu yanlış mı? 'True' veya 'False' ile cevap verin.",
    "en": "Statement: {statement}\nIs this statement true or false based on the images? Answer True or False.",
}
MARVL_BINARY_TOKENS = {1: ["True", "true"], 0: ["False", "false"]}


def load_marvl(
    lang: str,
    n: Optional[int] = None,
    split: str = "all",
    train_n: int = 500,
    eval_n:  int = 500,
    seed: int = 42,
    balanced: bool = False,
) -> List[Dict]:
    """
    Load MaRVL items for `lang`.

    Note: MaRVL provides *pairs* of images per hypothesis. We concatenate
    both images side-by-side as a single wide image for single-image VLMs,
    matching common practice in the literature.

    Args:
      lang:     "id" or "tr"
      split:    "all" | "train" | "eval"
      balanced: if True, return equal True/False samples (for LDP probe)
    """
    from datasets import load_dataset
    from PIL import Image as PILImage
    import numpy as np

    try:
        ds = load_dataset(
            "MaRVL",
            name=lang,
            split="test",
            cache_dir=str(HF_CACHE_DIR / "datasets"),
            trust_remote_code=True,
        )
    except Exception:
        # Fallback dataset ID used in some versions
        ds = load_dataset(
            "mc-coco/marvl",
            name=lang,
            split="test",
            cache_dir=str(HF_CACHE_DIR / "datasets"),
            trust_remote_code=True,
        )

    template = MARVL_PROMPTS.get(lang, MARVL_PROMPTS["en"])
    items = []

    for row in ds:
        hypothesis = str(row.get("hypothesis", "")).strip()
        label_str  = str(row.get("label", "")).strip().lower()
        label = 1 if label_str in ("true", "1", "yes") else 0

        # Load left and right images; concatenate side-by-side
        img_l = image_from_hf_field(row.get("left_img") or row.get("image_0"))
        img_r = image_from_hf_field(row.get("right_img") or row.get("image_1"))

        if img_l is None and img_r is None:
            continue
        if img_l is None:
            image = img_r
        elif img_r is None:
            image = img_l
        else:
            # Side-by-side concatenation, equal height
            h = max(img_l.height, img_r.height)
            w = img_l.width + img_r.width
            combined = PILImage.new("RGB", (w, h))
            combined.paste(img_l, (0, 0))
            combined.paste(img_r, (img_l.width, 0))
            image = combined

        question = template.format(statement=hypothesis)

        items.append({
            "image_key": str(row.get("id", len(items))),
            "image":     image,
            "question":  question,
            "answer":    "True" if label else "False",
            "refs":      None,
            "label":     label,
            "lang":      lang,
            "hypothesis": hypothesis,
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
