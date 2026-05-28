"""
models/loader.py
================
Unified model loading for Pangea-7B and Qwen2.5-VL-7B-Instruct.

Both models expose:
  proc   — processor / tokenizer
  model  — full VLM (eval mode, bfloat16)
  lm     — list of language model transformer layers (model.model.language_model.layers)
  tok    — tokenizer with pad_token set

The vision encoder and projector are always kept frozen.
Only the language decoder layers are ever unfrozen during fine-tuning.
"""

from __future__ import annotations

import os
from typing import Tuple

import torch

from configs.settings import MODEL_IDS

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
torch.set_num_threads(8)


# =============================================================================
# MODEL LOADER
# =============================================================================

def load_model(
    model_type: str,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple:
    """
    Load a VLM by model_type ("pangea" | "qwen").

    Returns:
      proc, model, lm, tok

    where:
      proc  — AutoProcessor / LlavaNextProcessor
      model — VLM (eval, bfloat16, on device)
      lm    — list of transformer layers (model.model.language_model.layers)
      tok   — tokenizer
    """
    path = MODEL_IDS[model_type]
    print(f"  Loading {model_type} from {path} …")

    if model_type == "qwen":
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        proc = AutoProcessor.from_pretrained(
            path, use_fast=True, trust_remote_code=True
        )
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            path,
            torch_dtype=dtype,
            device_map=None,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
    elif model_type == "pangea":
        from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration
        proc = LlavaNextProcessor.from_pretrained(path, trust_remote_code=True)
        model = LlavaNextForConditionalGeneration.from_pretrained(
            path,
            torch_dtype=dtype,
            device_map=None,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}. "
                         f"Choose 'pangea' or 'qwen'.")

    model.eval().to(device)
    model.config.use_cache = False

    lm  = model.model.language_model.layers
    tok = proc.tokenizer
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    print(f"  → {len(lm)} layers | {type(model).__name__} | {device}")
    return proc, model, lm, tok


# =============================================================================
# FREEZE HELPERS
# =============================================================================

def freeze_all(model) -> None:
    """Freeze every parameter in the model."""
    for p in model.parameters():
        p.requires_grad_(False)


def unfreeze_ffn_layer(model, layer_idx: int) -> int:
    """
    Unfreeze only the FFN (MLP) weight matrices at `layer_idx`.
    Returns the number of trainable parameters unfrozen.
    """
    lm = model.model.language_model.layers
    mlp = lm[layer_idx].mlp
    n = 0
    for p in mlp.parameters():
        p.requires_grad_(True)
        n += p.numel()
    return n


def unfreeze_ffn_layers(model, layer_indices: list) -> int:
    """Unfreeze FFN at multiple layer indices. Returns total trainable params."""
    return sum(unfreeze_ffn_layer(model, L) for L in layer_indices)


def unfreeze_all_lm_layers(model) -> int:
    """
    Unfreeze all language model decoder layers (FFN + attention).
    Vision encoder and projector remain frozen.
    Returns total trainable parameter count.
    """
    lm = model.model.language_model.layers
    n = 0
    for layer in lm:
        for p in layer.parameters():
            p.requires_grad_(True)
            n += p.numel()
    return n
