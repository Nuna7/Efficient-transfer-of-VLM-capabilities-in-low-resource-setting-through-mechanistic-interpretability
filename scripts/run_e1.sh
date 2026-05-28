#!/usr/bin/env bash
# =============================================================================
# scripts/run_e1.sh
# Run E1 (English Preservation) lmms-eval for ALL fine-tuned configurations:
#   - Base models
#   - All single-layer sweep deltas  (every n × every layer)
#   - All combo sweep deltas         (every n × K × combo)
#   - All full-FT models             (every n)
#
# Optimised for parallel execution across GPUs 3–7.
# Skips configurations where E1 logs already exist (resume-safe).
# =============================================================================

set -euo pipefail
shopt -s nullglob

# ── CONFIG ────────────────────────────────────────────────────────────────────
GPU_INDICES=(3 4 5 6 7)
BASE_QWEN="models/Qwen2.5-VL-7B-Instruct"
BASE_PANGEA="models/Pangea-7B-hf"

LMMS_PYPATH="/workspace/project/lmms-eval"
E1_LOG_DIR="outputs/e1_logs"
TMP_MODEL_DIR="./tmp_models"
TASKS="mme,pope,gqa"
LIMIT=600
MAX_JOBS=5

SWEEP_DIR="outputs/task_sweep"
COMBO_DIR="outputs/combo_sweep"
FULL_FT_DIR="outputs/full_ft"

mkdir -p "$E1_LOG_DIR" "$TMP_MODEL_DIR"

echo "======================================================================="
echo "E1 ENGLISH PRESERVATION — ALL CONFIGURATIONS"
echo "Tasks: $TASKS | Limit: $LIMIT | Max parallel jobs: $MAX_JOBS"
echo "Started: $(date)"
echo "======================================================================="

# ── GPU UUID RESOLUTION ───────────────────────────────────────────────────────
declare -A GPU_UUIDS
while IFS=',' read -r idx uuid; do
    GPU_UUIDS["$(echo "$idx" | xargs)"]="$(echo "$uuid" | xargs)"
done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)

AVAILABLE_GPUS=()
for idx in "${GPU_INDICES[@]}"; do
    if [[ -n "${GPU_UUIDS[$idx]:-}" ]]; then
        AVAILABLE_GPUS+=("$idx")
    else
        echo "WARNING: GPU $idx not found"
    fi
done
echo "Using GPUs: ${AVAILABLE_GPUS[*]}"

# ── JOB TRACKING ─────────────────────────────────────────────────────────────
declare -a PIDS=()

wait_for_slot() {
    while (( ${#PIDS[@]} >= MAX_JOBS )); do
        for i in "${!PIDS[@]}"; do
            if ! kill -0 "${PIDS[$i]}" 2>/dev/null; then
                unset 'PIDS[$i]'
            fi
        done
        PIDS=("${PIDS[@]}")
        sleep 3
    done
}

GPU_COUNTER=0

next_gpu() {
    echo "${AVAILABLE_GPUS[$((GPU_COUNTER++ % ${#AVAILABLE_GPUS[@]}))]}"
}

# ── LAUNCH FUNCTION ───────────────────────────────────────────────────────────
run_e1() {
    local gpu="$1"
    local base_model="$2"
    local delta_path="$3"    # empty string = base model; dir = HF model; .pt.gz = delta
    local label="$4"

    local out_dir="$E1_LOG_DIR/$label"

    # Skip if already done
    if ls "$out_dir" 2>/dev/null | grep -qE "result|json"; then
        echo "  [cached] $label"
        return 0
    fi

    mkdir -p "$out_dir"

    local model_args="pretrained=$base_model,trust_remote_code=True"
    if [[ -n "$delta_path" ]]; then
        if [[ -d "$delta_path" ]]; then
            model_args="pretrained=$delta_path,trust_remote_code=True"
        else
            model_args="$model_args,delta_path=$delta_path"
        fi
    fi

    echo "  → $label  [GPU $gpu]"

    (
        CUDA_VISIBLE_DEVICES="$gpu" \
        PYTHONPATH="$LMMS_PYPATH" \
        python -m lmms_eval eval \
            --model huggingface \
            --model_args "$model_args" \
            --device cuda:0 \
            --tasks "$TASKS" \
            --batch_size 1 \
            --limit "$LIMIT" \
            --output_path "$out_dir" \
            --log_samples \
            2>&1 | tee "$E1_LOG_DIR/${label}.log"
    ) &

    PIDS+=($!)
}

# ── 1. BASE MODELS ────────────────────────────────────────────────────────────
echo ""
echo "=== 1. Base Models ==="

wait_for_slot; gpu=$(next_gpu)
run_e1 "$gpu" "$BASE_QWEN"   "" "base_qwen"

wait_for_slot; gpu=$(next_gpu)
run_e1 "$gpu" "$BASE_PANGEA" "" "base_pangea"

# ── 2. SINGLE-LAYER SWEEP DELTAS ─────────────────────────────────────────────
echo ""
echo "=== 2. Single-Layer Sweep Deltas ==="

for setting_dir in "$SWEEP_DIR"/*/; do
    [[ ! -d "$setting_dir" ]] && continue
    [[ ! -f "$setting_dir/sweep_results.json" ]] && continue

    dir_name=$(basename "$setting_dir")
    # Parse: <model>_<task>_<lang>_n<N>
    if [[ "$dir_name" =~ ^(pangea|qwen)_(.+)_(id|ko|tr|bn|ar|hi|pt|bg)_n([0-9]+)$ ]]; then
        model="${BASH_REMATCH[1]}"
        base_m="$( [[ "$model" == "qwen" ]] && echo "$BASE_QWEN" || echo "$BASE_PANGEA" )"
    else
        continue
    fi

    for delta_file in "$setting_dir"/delta_L*.pt.gz; do
        wait_for_slot
        gpu=$(next_gpu)
        layer=$(basename "$delta_file" | sed 's/delta_L//;s/\.pt\.gz//')
        label="${dir_name}_L${layer}"
        run_e1 "$gpu" "$base_m" "$delta_file" "$label"
    done
done

# ── 3. COMBO DELTAS ───────────────────────────────────────────────────────────
echo ""
echo "=== 3. Combo Sweep Deltas ==="

for combo_file in "$COMBO_DIR"/**/*.pt.gz; do
    [[ ! -f "$combo_file" ]] && continue
    wait_for_slot
    gpu=$(next_gpu)

    # Infer model from path: combo_dir/<model>_<task>_<lang>/n<N>/K<K>/<combo>.pt.gz
    rel="${combo_file#$COMBO_DIR/}"
    setting=$(echo "$rel" | cut -d'/' -f1)    # e.g. pangea_xm3600_id
    model=$(echo "$setting" | cut -d'_' -f1)
    base_m="$( [[ "$model" == "qwen" ]] && echo "$BASE_QWEN" || echo "$BASE_PANGEA" )"

    label=$(basename "$combo_file" .pt.gz)
    run_e1 "$gpu" "$base_m" "$combo_file" "${setting}_${label}"
done

# ── 4. FULL FT MODELS ─────────────────────────────────────────────────────────
echo ""
echo "=== 4. Full FT Models ==="

for hf_dir in "$FULL_FT_DIR"/**/*/; do
    [[ ! -f "$hf_dir/config.json" ]] && continue
    wait_for_slot
    gpu=$(next_gpu)

    rel=$(realpath --relative-to="$FULL_FT_DIR" "$hf_dir")
    label="full_ft_$(echo "$rel" | tr '/' '_')"
    dir_name=$(basename "$hf_dir")
    model=$(echo "$dir_name" | cut -d'_' -f1)
    base_m="$( [[ "$model" == "qwen" ]] && echo "$BASE_QWEN" || echo "$BASE_PANGEA" )"

    run_e1 "$gpu" "$base_m" "$hf_dir" "$label"
done

# ── WAIT FOR ALL JOBS ─────────────────────────────────────────────────────────
echo ""
echo "Waiting for all E1 jobs to finish …"
for pid in "${PIDS[@]}"; do
    wait "$pid" || echo "  [warn] pid=$pid returned non-zero"
done

echo ""
echo "======================================================================="
echo "✅ E1 EVALUATION COMPLETE: $(date)"
echo "Results: $E1_LOG_DIR/"
echo "======================================================================="
