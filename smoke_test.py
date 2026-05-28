#!/usr/bin/env python
"""
smoke_test.py
=============
Validates the codebase structure without requiring GPU or model weights.
Checks imports, configs, and data utilities with mock objects.

Run from project root:
  python smoke_test.py
"""

import sys
import json
import types
import importlib
from pathlib import Path
from unittest.mock import MagicMock, patch

# ── Ensure project root is on sys.path ────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

PASS = "✓"
FAIL = "✗"
results = []


def check(name: str, fn):
    try:
        fn()
        results.append((PASS, name))
        print(f"  {PASS}  {name}")
    except Exception as e:
        results.append((FAIL, name))
        print(f"  {FAIL}  {name}  →  {type(e).__name__}: {e}")


# =============================================================================
# 1. CONFIG IMPORTS
# =============================================================================

print("\n── 1. Config ──")

def _test_settings():
    from configs.settings import (
        PROBE_LAYERS, SWEEP_LAYERS, ALL_LAYERS, TASKS, TASK_LANGS,
        MODEL_IDS, TRAIN_LR, E2_TRANSFER_PAIRS, E3_LANG_PAIRS,
        DATA_ROOT, HF_CACHE_DIR,
    )
    assert len(PROBE_LAYERS) == 14, f"Expected 14 probe layers, got {len(PROBE_LAYERS)}"
    assert len(SWEEP_LAYERS) == 15, f"Expected 15 sweep layers, got {len(SWEEP_LAYERS)}"
    assert len(ALL_LAYERS)   == 28, f"Expected 28 total layers"
    assert "xm3600" in TASKS
    assert "xgqa"   in TASKS
    assert "marvl"  in TASKS
    assert "pope_ml" in TASKS
    assert TRAIN_LR == 5e-6
    assert len(E2_TRANSFER_PAIRS) >= 4
    assert len(E3_LANG_PAIRS)     >= 7

check("configs.settings loads and values correct", _test_settings)


# =============================================================================
# 2. DATA UTILITIES
# =============================================================================

print("\n── 2. Data utilities ──")

def _test_base():
    from data.base import make_grey_image, balanced_binary_split, split_items, GREY_IMAGE
    from PIL import Image
    img = make_grey_image()
    assert isinstance(img, Image.Image)
    assert img.mode == "RGB"
    items = [{"label": i % 2} for i in range(100)]
    bal   = balanced_binary_split(items, n=20)
    assert len(bal) == 20
    pos = sum(x["label"] == 1 for x in bal)
    neg = sum(x["label"] == 0 for x in bal)
    assert pos == neg == 10
    train, eval_ = split_items(items, train_n=60, eval_n=30)
    assert len(train) == 60
    assert len(eval_) == 30

check("data.base utilities", _test_base)

def _test_data_imports():
    from data import (
        load_xm3600, load_xm3600_multilingual,
        load_xgqa, load_marvl, load_pope_multilingual,
    )
    # Just check they are callable
    assert callable(load_xm3600)
    assert callable(load_xgqa)
    assert callable(load_marvl)
    assert callable(load_pope_multilingual)

check("data package imports", _test_data_imports)


# =============================================================================
# 3. MODELS PACKAGE
# =============================================================================

print("\n── 3. Models package ──")

def _test_models_imports():
    # Patch transformers to avoid loading actual weights
    with patch.dict(sys.modules, {
        "transformers": MagicMock(),
        "bitsandbytes": MagicMock(),
    }):
        from models.delta import (
            save_delta, load_delta, apply_delta,
            load_and_apply_delta, extract_ffn_state,
        )
        assert callable(save_delta)
        assert callable(load_delta)
        assert callable(apply_delta)

check("models.delta imports", _test_models_imports)

def _test_delta_roundtrip():
    import torch, gzip, tempfile
    from models.delta import save_delta, load_delta, apply_delta

    # Create fake base and trained states
    base    = {"layer.0.weight": torch.ones(4, 4),  "layer.1.bias": torch.zeros(4)}
    trained = {"layer.0.weight": torch.ones(4, 4) * 1.1, "layer.1.bias": torch.ones(4) * 0.05}

    with tempfile.TemporaryDirectory() as tmp:
        delta_path = Path(tmp) / "test_delta.pt.gz"
        save_delta(base, trained, delta_path, meta={"layer": 0})
        assert delta_path.exists()

        delta = load_delta(delta_path)
        assert "layer.0.weight" in delta

        # Fake model with state dict
        mock_model = MagicMock()
        mock_model.state_dict.return_value = {k: v.clone() for k, v in base.items()}
        # apply_delta patches in-place via state_dict references
        # Just check it runs without error using a real tensor dict
        class FakeModel:
            def state_dict(self_):
                return {k: v.clone() for k, v in base.items()}
        # apply_delta calls model.state_dict() then in-place add
        # This is a structural check only
        n_applied, n_unexpected = apply_delta(FakeModel(), delta)
        assert n_applied == 2

check("models.delta save/load/apply roundtrip", _test_delta_roundtrip)


# =============================================================================
# 4. FINETUNE PACKAGE
# =============================================================================

print("\n── 4. Finetune package ──")

def _test_combo_region():
    import json, tempfile
    from finetune.combo_sweep import define_task_region, generate_combos

    # Create fake sweep_results.json
    fake = {
        "base": {"score": 0.30},
        **{f"L{L}": {"layer": L, "score": 0.30 + 0.01 * (1 if L in [10, 12, 14] else 0)}
           for L in [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 27]}
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(fake, f)
        fpath = Path(f.name)

    try:
        task_layers, non_task_layers, layer_scores, is_flat = define_task_region(fpath)
        assert isinstance(task_layers, list)
        assert isinstance(non_task_layers, list)

        combos = generate_combos(task_layers, non_task_layers, layer_scores, K=2)
        assert len(combos) > 0
        for c in combos:
            assert "combo_type" in c
            assert "layers"     in c
            assert "combo_str"  in c
            assert c["combo_type"] in ("in", "out", "mix")
    finally:
        fpath.unlink(missing_ok=True)

check("finetune.combo_sweep region + combo generation", _test_combo_region)


# =============================================================================
# 5. EVALUATE PACKAGE
# =============================================================================

print("\n── 5. Evaluate package ──")

def _test_metrics_imports():
    from evaluate.metrics import (
        evaluate_items, eval_captioning, eval_exact_match,
        eval_binary, _lenient_match,
    )
    assert _lenient_match("cat",   "cat")        is True
    assert _lenient_match("cat",   "dog")        is False
    assert _lenient_match("cats",  "cat")        is True   # prefix
    assert _lenient_match("a cat", "cat")        is True   # contains

check("evaluate.metrics imports + lenient_match", _test_metrics_imports)

def _test_e1_parse():
    import json, tempfile
    from evaluate.e1_preservation import parse_e1_results, compute_e1_delta

    fake_result = {
        "results": {
            "gqa": {"exact_match": 0.612},
            "mme_perception": {"perception": 1350.0},
            "mme_cognition":  {"cognition": 315.0},
            "pope": {"accuracy": 0.871, "f1": 0.870},
        }
    }
    with tempfile.TemporaryDirectory() as tmp:
        rf = Path(tmp) / "results.json"
        rf.write_text(json.dumps(fake_result))
        scores = parse_e1_results(Path(tmp))

    base   = {"gqa_acc": 0.610, "pope_acc": 0.870}
    ft     = {"gqa_acc": 0.615, "pope_acc": 0.865}
    deltas = compute_e1_delta(ft, base)
    assert abs(deltas["delta_gqa_acc"] - 0.005) < 1e-6
    assert abs(deltas["delta_pope_acc"] + 0.005) < 1e-6

check("evaluate.e1_preservation parse + delta", _test_e1_parse)


# =============================================================================
# 6. PROBES PACKAGE
# =============================================================================

print("\n── 6. Probes package ──")

def _test_ldp_imports():
    from probes.binary_ldp import compute_ldp
    import numpy as np
    # Fake features: 60 items, 64-dim, binary labels
    n = 60
    X = {L: [np.random.randn(64).tolist() for _ in range(n)]
         for L in [0, 4, 8, 12, 16, 20, 24]}
    y = np.array([i % 2 for i in range(n)])
    # Convert lists to arrays
    X_arr = {L: np.array(v) for L, v in X.items()}
    # Patch PROBE_LAYERS to only test available layers
    import probes.binary_ldp as _ldp
    orig = _ldp.PROBE_LAYERS
    _ldp.PROBE_LAYERS = list(X_arr.keys())
    try:
        result = compute_ldp(X_arr, y, cv_folds=2)
        assert "acc" in result
        assert "cv_acc" in result
        assert "decodable" in result
    finally:
        _ldp.PROBE_LAYERS = orig

check("probes.binary_ldp compute_ldp structure", _test_ldp_imports)

def _test_mech_probe_norm():
    from probes.mech_probes import _normalize_dict
    d = {0: 0.2, 4: 0.5, 8: 0.8, 12: 1.0}
    n = _normalize_dict(d)
    assert abs(max(n.values()) - 1.0) < 1e-6
    assert abs(min(n.values()) - 0.0) < 1e-6

check("probes.mech_probes normalise", _test_mech_probe_norm)


# =============================================================================
# 7. CONFIGS: OUTPUT DIRECTORIES CREATED
# =============================================================================

print("\n── 7. Output directories ──")

def _test_dirs():
    from configs.settings import (
        OUT_LANG_PROBE, OUT_TASK_SWEEP, OUT_COMBO,
        OUT_FULL_FT, OUT_LDP, OUT_E2_E3, OUT_E1_LOGS,
    )
    for d in [OUT_LANG_PROBE, OUT_TASK_SWEEP, OUT_COMBO,
              OUT_FULL_FT, OUT_LDP, OUT_E2_E3, OUT_E1_LOGS]:
        assert d.exists(), f"Missing output dir: {d}"

check("all output directories exist", _test_dirs)


# =============================================================================
# SUMMARY
# =============================================================================

print(f"\n{'='*50}")
n_pass = sum(1 for r in results if r[0] == PASS)
n_fail = sum(1 for r in results if r[0] == FAIL)
print(f"  {PASS} {n_pass} passed   {FAIL} {n_fail} failed   (total {len(results)})")
if n_fail:
    print(f"\n  Failed checks:")
    for status, name in results:
        if status == FAIL:
            print(f"    {FAIL}  {name}")
    print(f"\n  Some failures are expected without GPU / model weights.")
else:
    print(f"  All checks passed")
print(f"{'='*50}\n")

sys.exit(0 if n_fail == 0 else 1)
