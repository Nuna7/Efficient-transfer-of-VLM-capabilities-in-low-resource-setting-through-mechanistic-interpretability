"""
models/inputs.py
================
Input preparation for Pangea-7B and Qwen2.5-VL-7B-Instruct.

Both models use different chat template conventions:
  - Pangea:  manual PANGEA_TMPL string with <|im_start|> markers
  - Qwen:    proc.apply_chat_template with message dicts

make_inputs() returns a dict of tensors on `device`, ready for model(**inp).
"""

from __future__ import annotations

from typing import Dict, Optional

from PIL import Image

from configs.settings import PANGEA_TMPL


def make_inputs(
    proc,
    model_type: str,
    image: Image.Image,
    question: str,
    device: str,
) -> Optional[Dict]:
    """
    Build tokenised inputs for a single (image, question) pair.

    Returns a dict of tensors on `device`, or None if preprocessing fails.
    """
    try:
        if model_type == "pangea":
            text = PANGEA_TMPL.format(q=question)
            inp  = proc(images=image, text=text, return_tensors="pt")
        else:
            msgs = [{"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text",  "text": question},
            ]}]
            text = proc.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
            inp = proc(
                text=[text], images=[image],
                return_tensors="pt", padding=True,
            )
        return {k: v.to(device) for k, v in inp.items()}
    except Exception as e:
        print(f"    [make_inputs] {e}")
        return None


def get_image_token_mask(inp: Dict, model_type: str):
    """
    Return a boolean tensor identifying image-token positions in the input sequence.
    Used by CLRA to isolate visual token hidden states.
    """
    import torch
    if model_type == "pangea":
        # Pangea uses -200 as the image placeholder token ID
        return inp["input_ids"][0] == -200
    else:
        # Qwen2.5-VL uses special vision tokens; -100 or processor-specific
        ids = inp["input_ids"][0]
        # Vision tokens typically have IDs in the special range
        # Use pixel_values presence mask as proxy when available
        if "image_grid_thw" in inp:
            # Image tokens come after the text prompt start
            # We identify them by the processor's image token id
            try:
                img_token_id = getattr(
                    inp.get("tokenizer", None), "image_token_id",
                    151655   # Qwen2.5-VL default <|image_pad|> id
                )
                return ids == img_token_id
            except Exception:
                pass
        return torch.zeros_like(ids, dtype=torch.bool)
