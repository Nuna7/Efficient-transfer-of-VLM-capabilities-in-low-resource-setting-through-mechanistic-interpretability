"""
configs/settings.py
===================
Single source of truth for all global constants, paths, hyperparameters,
task/language/model definitions.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

# =============================================================================
# ROOT PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data root — override with DATA_ROOT env var
DATA_ROOT = Path(os.environ.get("DATA_ROOT", str(PROJECT_ROOT / "data")))

# HuggingFace cache — all HF datasets cached here
HF_CACHE_DIR = Path(os.environ.get("HF_HOME", str(DATA_ROOT / "hf_cache")))
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HF_DATASETS_CACHE", str(HF_CACHE_DIR / "datasets"))

# XM3600 local files
XM3600_IMGS = DATA_ROOT / "crossmodal3600" / "images"
XM3600_CAPS = DATA_ROOT / "crossmodal3600" / "captions.jsonl"

# Model weights root
MODEL_ROOT = PROJECT_ROOT / "models"

# Output directories
OUTPUTS_ROOT   = PROJECT_ROOT / "outputs"
LOG_ROOT       = PROJECT_ROOT / "logs"

OUT_LANG_PROBE = OUTPUTS_ROOT / "lang_probe"
OUT_TASK_SWEEP = OUTPUTS_ROOT / "task_sweep"
OUT_COMBO      = OUTPUTS_ROOT / "combo_sweep"
OUT_FULL_FT    = OUTPUTS_ROOT / "full_ft"
OUT_LDP        = OUTPUTS_ROOT / "ldp"
OUT_E2_E3      = OUTPUTS_ROOT / "e2_e3"
OUT_E1_LOGS    = OUTPUTS_ROOT / "e1_logs"
TMP_MODEL_DIR  = Path(os.environ.get("TMP_MODEL_DIR", str(PROJECT_ROOT / "tmp_models")))

for _d in [OUT_LANG_PROBE, OUT_TASK_SWEEP, OUT_COMBO, OUT_FULL_FT,
           OUT_LDP, OUT_E2_E3, OUT_E1_LOGS, TMP_MODEL_DIR, LOG_ROOT]:
    _d.mkdir(parents=True, exist_ok=True)

# =============================================================================
# MODEL DEFINITIONS
# =============================================================================

MODEL_IDS: Dict[str, str] = {
    "pangea": str(MODEL_ROOT / "Pangea-7B-hf"),
    "qwen":   str(MODEL_ROOT / "Qwen2.5-VL-7B-Instruct"),
}

# Chat templates
PANGEA_TMPL = "<|im_start|>user\n<image>\n{q}<|im_end|>\n<|im_start|>assistant\n"
PANGEA_ASST_MARKER = "<|im_start|>assistant\n"

# Architecture constants
N_LAYERS = 28
# Probe layers (every 2nd, 0-indexed)
PROBE_LAYERS: List[int] = list(range(0, N_LAYERS, 2))           # [0,2,4,...,26]
# Sweep layers (probe layers + final layer 27)
SWEEP_LAYERS: List[int] = list(range(0, N_LAYERS, 2)) + [27]   # [0,2,...,26,27]
ALL_LAYERS:   List[int] = list(range(N_LAYERS))                  # [0..27]

# =============================================================================
# TASK DEFINITIONS
# =============================================================================

@dataclass
class TaskConfig:
    """Full specification for a fine-tuning task."""
    name:     str
    tier:     int          # 1=captioning, 2=short-answer VQA, 3=binary classification
    metric:   str          # "cider" | "exact_match" | "binary_acc"
    dataset:  str          # HuggingFace dataset ID (or "local" for XM3600)
    train_n:  int = 500    # Default training samples
    eval_n:   int = 500    # Default eval samples
    hf_config: Optional[str] = None   # HF dataset config name
    extra:    Dict = field(default_factory=dict)


TASKS: Dict[str, TaskConfig] = {
    # ── Tier 1: Open-ended captioning ────────────────────────────────────────
    "xm3600": TaskConfig(
        name="xm3600", tier=1, metric="cider",
        dataset="local",           # loaded from XM3600_IMGS / XM3600_CAPS
        train_n=500, eval_n=500,
    ),
    "seavl": TaskConfig(
        name="seavl", tier=1, metric="cider",
        dataset="SEACrowd/sea-vl_crowdsourcing",
        train_n=500, eval_n=500,
    ),
    # ── Tier 2: Short-answer VQA ─────────────────────────────────────────────
    "xgqa": TaskConfig(
        name="xgqa", tier=2, metric="exact_match",
        dataset="floschne/xgqa",
        train_n=500, eval_n=1000,
    ),
    "pm4_miqa": TaskConfig(
        name="pm4_miqa", tier=2, metric="exact_match",
        dataset="songjhPKU/PM4Bench",
        hf_config="MIQA-vision",
        train_n=500, eval_n=None,
    ),
    "pm4_mdur": TaskConfig(
        name="pm4_mdur", tier=2, metric="exact_match",
        dataset="songjhPKU/PM4Bench",
        hf_config="MDUR-vision",
        train_n=500, eval_n=None,
    ),
    # ── Tier 3: Binary classification ────────────────────────────────────────
    "marvl": TaskConfig(
        name="marvl", tier=3, metric="binary_acc",
        dataset="MaRVL",           # loaded via HF datasets
        train_n=500, eval_n=500,
    ),
    "pope_ml": TaskConfig(
        name="pope_ml", tier=3, metric="binary_acc",
        dataset="lmms-lab/POPE",
        train_n=500, eval_n=500,
    ),
}

TIER_LABEL = {1: "Tier 1 (Captioning)", 2: "Tier 2 (VQA)", 3: "Tier 3 (Binary)"}

# =============================================================================
# LANGUAGE DEFINITIONS
# =============================================================================

LANG_NAMES: Dict[str, str] = {
    "en":  "English",
    "id":  "Indonesian",
    "ko":  "Korean",
    "tr":  "Turkish",
    "bn":  "Bengali",
    "ar":  "Arabic",
    "hi":  "Hindi",
    "bg":  "Bulgarian",
    "pt":  "Portuguese",
    "ru":  "Russian",
    "th":  "Thai",
    "vi":  "Vietnamese",
    "ind": "Indonesian",   # alternate code used by some datasets
    "tha": "Thai",
    "fil": "Filipino",
    "cmn": "Chinese",
    "AR":  "Arabic",
    "TH":  "Thai",
    "VI":  "Vietnamese",
    "KO":  "Korean",
}

# Languages per task (defines valid --lang choices)
TASK_LANGS: Dict[str, List[str]] = {
    "xm3600":   ["en", "id", "ko", "tr", "bn", "ar", "hi"],
    "seavl":    ["ind", "tha", "fil"],
    "xgqa":     ["en", "id", "bn"],
    "pm4_miqa": ["AR", "TH", "VI"],
    "pm4_mdur": ["AR", "TH", "VI"],
    "marvl":    ["id", "tr"],
    "pope_ml":  ["en", "ar", "hi", "pt", "bg"],
}

# Probing languages for RQ1 (diverse script families)
PROBE_LANGS: List[str] = ["en", "ar", "ko", "id", "hi"]

# Caption prompts in target languages
CAP_PROMPTS: Dict[str, str] = {
    "en":  "Describe what you see in this image.",
    "id":  "Deskripsikan apa yang kamu lihat dalam gambar ini.",
    "ind": "Deskripsikan apa yang kamu lihat dalam gambar ini.",
    "ko":  "이 이미지에서 무엇을 보시나요?",
    "tr":  "Bu görüntüde ne gördüğünüzü açıklayın.",
    "bn":  "এই ছবিতে আপনি কী দেখছেন তা বর্ণনা করুন।",
    "ar":  "صف ما تراه في هذه الصورة.",
    "hi":  "इस छवि में आप जो देखते हैं उसका वर्णन करें।",
    "tha": "อธิบายสิ่งที่คุณเห็นในภาพนี้",
    "fil": "Ilarawan ang iyong nakikita sa larawang ito.",
    "th":  "อธิบายสิ่งที่คุณเห็นในภาพนี้",
    "vi":  "Mô tả những gì bạn thấy trong hình ảnh này.",
    "pt":  "Descreva o que você vê nesta imagem.",
    "bg":  "Опишете какво виждате на тази снимка.",
    "ru":  "Опишите, что вы видите на этом изображении.",
}

# =============================================================================
# TRAINING HYPERPARAMETERS
# =============================================================================

TRAIN_LR           = 5e-6
TRAIN_WEIGHT_DECAY = 0.01
TRAIN_EPOCHS       = 5
TRAIN_GRAD_ACCUM   = 4
TRAIN_GRAD_CLIP    = 1.0
TRAIN_WARMUP_FRAC  = 0.10
TRAIN_BATCH_SIZE   = 1        # per-device batch size
TRAIN_SEED         = 42

VALID_N_VALUES = [250, 500, 1000]

# =============================================================================
# PROBE HYPERPARAMETERS
# =============================================================================

LIP_C  = 1.0      # L2 regularisation for language identity probe
LDP_C  = 0.01     # Strong L2 for binary LDP probe
LDP_THRESHOLD = 0.55   # Min CV accuracy to call a layer "decodable"
LIP_CV_FOLDS  = 3
LDP_CV_FOLDS  = 3

# IDP-T
GREY_IMAGE_SIZE = (336, 336)   # Size of neutral grey baseline image

# =============================================================================
# COMBO SWEEP
# =============================================================================

COMBO_THRESHOLD = 0.50   # fraction of peak delta_gain defining the task region
COMBO_FLAT_THR  = 0.02   # max_gain below this → treat sweep as flat
COMBO_N_SEEDS   = 3      # random seeds for C2/C3 non-task layer sampling
COMBO_K_VALUES  = [2, 3]

# =============================================================================
# E1 (ENGLISH PRESERVATION) — lmms-eval
# =============================================================================

LMMS_TASKS  = "mme,pope,gqa"
LMMS_LIMIT  = 600
LMMS_PYTHON = os.environ.get("LMMS_PYTHON", "python")
LMMS_PYPATH = os.environ.get("PYTHONPATH_LMMS", "/workspace/project/lmms-eval")

# =============================================================================
# E2 TRANSFER PAIRS  (source_task, source_lang, target_task, target_lang, note)
# =============================================================================

E2_TRANSFER_PAIRS = [
    ("xm3600", "id", "xgqa",   "id",
     "Tier1-cap → Tier2-VQA same lang (Indonesian)"),
    ("xm3600", "ar", "xgqa",   "bn",
     "Tier1-cap → Tier2-VQA cross lang (AR→BN, control)"),
    ("xgqa",   "id", "xm3600", "id",
     "Tier2-VQA → Tier1-cap same lang (Indonesian, reverse)"),
    ("marvl",  "id", "xgqa",   "id",
     "Tier3-cls → Tier2-VQA same lang (Indonesian)"),
]

# =============================================================================
# E3 LANGUAGE PAIRS  (task, src_lang, tgt_lang, note)
# =============================================================================

E3_LANG_PAIRS = [
    ("xm3600", "id", "en", "Captioning: Indo-FT → English eval"),
    ("xm3600", "id", "ko", "Captioning: Indo-FT → Korean eval"),
    ("xm3600", "ar", "en", "Captioning: Arabic-FT → English eval"),
    ("xm3600", "tr", "en", "Captioning: Turkish-FT → English eval"),
    ("xm3600", "bn", "en", "Captioning: Bengali-FT → English eval"),
    ("xgqa",   "id", "en", "VQA: Indo-FT → English eval"),
    ("xgqa",   "bn", "en", "VQA: Bengali-FT → English eval"),
]

# =============================================================================
# MECHANISTIC SENSITIVITY DELTA (from prior probing; used for figure overlay)
# =============================================================================

MSD: Dict[str, Dict[int, float]] = {
    "pangea": {
        0: 0.0050, 1: 0.0020, 2: 0.0015, 3: 0.0030, 4: 0.0082,
        5: 0.0084, 6: 0.0087, 7: 0.0095, 8: 0.0104, 9: 0.0097,
        10: 0.0090, 11: 0.0089, 12: 0.0089, 13: 0.0091, 14: 0.0092,
        15: 0.0094, 16: 0.0093, 17: 0.0091, 18: 0.0090, 19: 0.0093,
        20: 0.0095, 21: 0.0090, 22: 0.0086, 23: 0.0093, 24: 0.0101,
        25: 0.0113, 26: 0.0225, 27: 0.0098,
    },
    "qwen": {
        0: 0.0023, 1: 0.0017, 2: 0.0011, 3: 0.0016, 4: 0.0014,
        5: 0.0017, 6: 0.0021, 7: 0.0029, 8: 0.0037, 9: 0.0034,
        10: 0.0031, 11: 0.0032, 12: 0.0032, 13: 0.0031, 14: 0.0031,
        15: 0.0032, 16: 0.0030, 17: 0.0030, 18: 0.0030, 19: 0.0031,
        20: 0.0033, 21: 0.0031, 22: 0.0030, 23: 0.0031, 24: 0.0033,
        25: 0.0032, 26: 0.0061, 27: 0.0025,
    },
}
