"""
finetune/trainer.py
===================
Shared training loop used by single-layer sweep, full fine-tuning,
and layer-combination experiments.

Configuration matches Section 3.5.1 of the thesis:
  - Next-token prediction loss over assistant response tokens only
  - 8-bit quantised AdamW (bitsandbytes)
  - LR = 5e-6, cosine decay, 10% linear warmup
  - 5 epochs, gradient accumulation = 4, grad clip = 1.0, bfloat16
"""

from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn.functional as F
from tqdm import tqdm

from configs.settings import (
    TRAIN_LR, TRAIN_WEIGHT_DECAY, TRAIN_EPOCHS, TRAIN_GRAD_ACCUM,
    TRAIN_GRAD_CLIP, TRAIN_WARMUP_FRAC, TRAIN_BATCH_SIZE,
)
from configs.settings import PANGEA_ASST_MARKER


# =============================================================================
# OPTIMIZER FACTORY
# =============================================================================

def make_optimizer(model, lr: float = TRAIN_LR):
    """
    Build an 8-bit AdamW optimizer (bitsandbytes) over trainable parameters.
    Falls back to standard AdamW if bitsandbytes is unavailable.
    """
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters found. Did you forget to unfreeze?")

    try:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(
            trainable,
            lr=lr,
            weight_decay=TRAIN_WEIGHT_DECAY,
        )
        print(f"  Optimizer: AdamW-8bit (bitsandbytes) | lr={lr:.2e}")
    except ImportError:
        opt = torch.optim.AdamW(
            trainable,
            lr=lr,
            weight_decay=TRAIN_WEIGHT_DECAY,
        )
        print(f"  Optimizer: AdamW (PyTorch) | lr={lr:.2e}  "
              f"[install bitsandbytes for 8-bit]")
    return opt


# =============================================================================
# LOSS MASKING
# =============================================================================

def _find_response_start(input_ids: torch.Tensor, tok, model_type: str) -> int:
    """
    Return the index of the first response token (after the assistant marker).
    Loss is computed only from this position onward.
    """
    if model_type == "pangea":
        # Find the "<|im_start|>assistant\n" marker token sequence
        marker_ids = tok.encode(PANGEA_ASST_MARKER, add_special_tokens=False)
        ids = input_ids[0].tolist()
        for i in range(len(ids) - len(marker_ids) + 1):
            if ids[i:i + len(marker_ids)] == marker_ids:
                return i + len(marker_ids)
    else:
        # Qwen: look for the <|im_start|>assistant turn
        # Assistant token is typically id 151644 (Qwen2.5)
        ids = input_ids[0].tolist()
        # Scan backwards for the last occurrence of the assistant marker
        asst_id = tok.convert_tokens_to_ids("<|im_start|>") if hasattr(tok, "convert_tokens_to_ids") else -1
        if asst_id > 0:
            for i in range(len(ids) - 1, -1, -1):
                if ids[i] == asst_id:
                    return i + 2   # skip "assistant\n"
    return len(input_ids[0]) // 2   # fallback: mask first half


def compute_loss(
    model,
    inp: dict,
    tok,
    model_type: str,
) -> Optional[torch.Tensor]:
    """
    Forward pass with causal LM loss masked to response tokens only.
    Returns scalar loss or None if the batch is too short.
    """
    input_ids      = inp["input_ids"]
    seq_len        = input_ids.shape[1]
    response_start = _find_response_start(input_ids, tok, model_type)

    if response_start >= seq_len - 1:
        return None

    # Labels: -100 for masked (prompt) positions, actual IDs for response
    labels = input_ids.clone()
    labels[:, :response_start] = -100

    outputs = model(**inp, labels=labels)
    return outputs.loss


# =============================================================================
# TRAINING LOOP
# =============================================================================

def train(
    model,
    proc,
    tok,
    model_type: str,
    items: List[dict],
    device: str,
    n_epochs: int   = TRAIN_EPOCHS,
    lr: float       = TRAIN_LR,
    grad_accum: int = TRAIN_GRAD_ACCUM,
    grad_clip: float = TRAIN_GRAD_CLIP,
    warmup_frac: float = TRAIN_WARMUP_FRAC,
    max_steps: Optional[int] = None,
    verbose: bool = True,
) -> List[float]:
    """
    Train model on `items` for `n_epochs` epochs.

    Args:
      items:      list of dicts with "image", "question", (optional "refs")
      max_steps:  early-stop for smoke-tests (None = full training)

    Returns:
      epoch_losses: list of mean loss per epoch
    """
    from models.inputs import make_inputs

    opt = make_optimizer(model, lr=lr)

    total_steps = math.ceil(len(items) * n_epochs / grad_accum)
    warmup_steps = max(1, int(total_steps * warmup_frac))

    def lr_fn(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    model.train()
    epoch_losses = []
    global_step  = 0
    opt.zero_grad()

    for epoch in range(n_epochs):
        import random
        epoch_items = list(items)
        random.shuffle(epoch_items)

        running_loss = 0.0
        n_valid      = 0

        for step, it in enumerate(tqdm(epoch_items,
                                       desc=f"  Epoch {epoch+1}/{n_epochs}",
                                       disable=not verbose)):
            inp = make_inputs(proc, model_type, it["image"], it["question"], device)
            if inp is None:
                continue

            loss = compute_loss(model, inp, tok, model_type)
            if loss is None or torch.isnan(loss):
                continue

            (loss / grad_accum).backward()
            running_loss += loss.item()
            n_valid += 1

            if (step + 1) % grad_accum == 0 or step == len(epoch_items) - 1:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    grad_clip,
                )
                opt.step()
                scheduler.step()
                opt.zero_grad()
                global_step += 1

                if max_steps is not None and global_step >= max_steps:
                    break

        mean_loss = running_loss / max(1, n_valid)
        epoch_losses.append(mean_loss)
        if verbose:
            print(f"    Epoch {epoch+1} | loss={mean_loss:.4f}")

        if max_steps is not None and global_step >= max_steps:
            break

    model.eval()
    return epoch_losses
