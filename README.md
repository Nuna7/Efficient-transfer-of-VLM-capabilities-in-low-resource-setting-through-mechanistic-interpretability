# Efficient transfer and evaluation of vision language capabilities of low-resource languages through mechanistic interpretability of multilingual vision language model


---

## Project Structure

```
vlm_thesis/
├── configs/
│   └── settings.py          # All global constants, paths, model IDs, task/lang defs
│
├── data/
│   ├── __init__.py
│   ├── base.py              # Shared data utilities (image loading, splits)
│   ├── xm3600.py            # XM3600 captioning loader
│   ├── xgqa.py              # xGQA VQA loader
│   ├── marvl.py             # MaRVL binary reasoning loader
│   └── pope_ml.py           # Multilingual POPE loader
│
├── models/
│   ├── __init__.py
│   ├── loader.py            # Model loading (Pangea + Qwen2.5-VL)
│   ├── inputs.py            # Input preparation for both models
│   └── delta.py             # Delta save / load / apply utilities
│
├── probes/
│   ├── __init__.py
│   ├── lang_layer_probe.py  # RQ1: LIP + CLRA + FALD experiments
│   ├── mech_probes.py       # RQ1: LJN + IDP-T proxy methods
│   └── binary_ldp.py        # RQ1: Binary LDP proxy (MaRVL / POPE)
│
├── finetune/
│   ├── __init__.py
│   ├── trainer.py           # Shared AdamW-8bit trainer (cosine LR, masking)
│   ├── single_layer.py      # Single-layer FFN sweep (task_sweep)
│   ├── full_ft.py           # Full model fine-tuning
│   └── combo_sweep.py       # K-layer combination fine-tuning
│
├── evaluate/
│   ├── __init__.py
│   ├── metrics.py           # CIDEr, exact-match, binary-acc, yes-ratio
│   ├── e1_preservation.py   # E1: English capability (lmms-eval wrapper)
│   ├── e2_transfer.py       # E2: Cross-task transfer specificity
│   └── e3_language.py       # E3: Language specificity
│
├── scripts/
│   ├── run_lang_probe.py    # Entry point: RQ1 mechanistic probing
│   ├── run_task_sweep.py    # Entry point: single-layer FFN sweep
│   ├── run_combo_sweep.py   # Entry point: K-layer combination sweep
│   ├── run_full_ft.py       # Entry point: full model fine-tuning
│   ├── run_e1.sh            # Bash: E1 lmms-eval across all configs
│   ├── run_full_pipeline.sh # Bash: train → E1 → E2 → E3 pipeline
│   └── run_combo_pipeline.sh# Bash: combo sweep orchestration
│
├── outputs/                 # All experiment outputs (gitignored)
│   ├── lang_probe/
│   ├── task_sweep/
│   ├── combo_sweep/
│   ├── full_ft/
│   ├── ldp/
│   └── e2_e3/
│
└── logs/                    # Training/eval logs (gitignored)
```

---

## Data Directory

All datasets should be placed under `./data/` (configurable via `DATA_ROOT` in `configs/settings.py`):

```
data/
├── crossmodal3600/
│   ├── images/              # XM3600 images (JPEG)
│   └── captions.jsonl       # Multilingual captions
├── xgqa/                    # Cached by HuggingFace datasets (floschne/xgqa)
├── marvl/                   # Cached by HuggingFace datasets (MaRVL)
├── pope/                    # Cached by HuggingFace datasets (lmms-lab/POPE)
└── hf_cache/                # HuggingFace hub cache root
```

Set `HF_HOME` env var or configure `HF_CACHE_DIR` in `configs/settings.py` to point
HuggingFace datasets to the `data/hf_cache/` directory.

---

## Model Weights

Put your model weights under `./models/`. Note huggingface is used for this projecr.

```
models/
├── Pangea-7B-hf/
└── Qwen2.5-VL-7B-Instruct/
```

---

## Quick Start

```bash
# 1. RQ1 — Mechanistic probing (LIP + CLRA + FALD)
python scripts/run_lang_probe.py --model pangea --n 150 --device cuda:0

# 2. RQ1 — Task proxy methods (LJN + IDP-T for generation tasks)
python scripts/run_task_sweep.py --model pangea --task xm3600 --lang id --device cuda:0

# 3. RQ1 — Binary LDP probe
python scripts/run_lang_probe.py --model pangea --probe ldp --device cuda:0

# 4. RQ2 — Single-layer FFN sweep (n=500)
python scripts/run_task_sweep.py --model pangea --task xm3600 --lang id --n 500 --device cuda:0

# 5. RQ2 — Full model fine-tuning baseline
python scripts/run_full_ft.py --model pangea --task xm3600 --lang id --n 500 --device cuda:0

# 6. RQ2 — Layer combination sweep
python scripts/run_combo_sweep.py --model pangea --task xm3600 --lang id --n 500 --K 2 --device cuda:0

# 7. RQ3 — Full pipeline (train + E1 + E2 + E3) for all settings
bash scripts/run_full_pipeline.sh
```

---

## Reproducibility

All random seeds are fixed to 42.  
Training: 5 epochs, η=5e-6, AdamW-8bit, cosine LR, 10% warmup, grad clip 1.0.  
See `configs/settings.py` for all hyperparameters.
