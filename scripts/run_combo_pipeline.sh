#!/usr/bin/env bash
# =============================================================================
# scripts/run_combo_pipeline.sh
# Runs combo sweep (K=2 and K=3) for all applicable (model, task, lang, n)
# settings where single-layer sweep results exist, then applies E1/E2/E3
# on the best C1 combo per setting.
#
# Prerequisite: run_task_sweep has been run for all target settings.
# =============================================================================

set -euo pipefail

TARGET_GPU_INDICES=(1 2 3 4 5 6 7)
N_VALUES=(250 500)          # Combo experiments use n=250 and n=500
K_VALUES=(2 3)
LOG_DIR="logs/combo"
SWEEP_DIR="outputs/task_sweep"

mkdir -p "$LOG_DIR"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=8

echo "=============================================================="
echo "COMBO SWEEP PIPELINE"
echo "N: ${N_VALUES[*]} | K: ${K_VALUES[*]}"
echo "Started: $(date)"
echo "=============================================================="

# ── GPU RESOLUTION ────────────────────────────────────────────────────────────
declare -A GPU_UUIDS
while IFS=',' read -r idx uuid; do
    GPU_UUIDS["$(echo "$idx" | xargs)"]="$(echo "$uuid" | xargs)"
done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)

GPUS=(); GPU_PHYS=()
for idx in "${TARGET_GPU_INDICES[@]}"; do
    [[ -z "${GPU_UUIDS[$idx]:-}" ]] && continue
    GPUS+=("${GPU_UUIDS[$idx]}")
    GPU_PHYS+=("$idx")
done
echo "Available GPUs: ${GPU_PHYS[*]}"

N_GPUS=${#GPUS[@]}
GPU_COUNTER=0
pids=()

wait_for_slot() {
    local max_jobs=${1:-$N_GPUS}
    while (( ${#pids[@]} >= max_jobs )); do
        for i in "${!pids[@]}"; do
            if ! kill -0 "${pids[$i]}" 2>/dev/null; then unset "pids[$i]"; fi
        done
        pids=("${pids[@]}")
        sleep 3
    done
}

next_gpu() {
    local slot=$(( GPU_COUNTER++ % N_GPUS ))
    echo "${GPUS[$slot]}"
}

# ── COMBO SWEEP JOBS ──────────────────────────────────────────────────────────
# Only run for tasks where single-layer sweep shows structured gains
# (xm3600 and xgqa; binary tasks excluded per thesis Section 3.5.4)
COMBO_TASKS=("xm3600" "xgqa")
COMBO_MODELS=("pangea" "qwen")

for N in "${N_VALUES[@]}"; do
    for setting_dir in "$SWEEP_DIR"/*/; do
        [[ ! -f "$setting_dir/sweep_results.json" ]] && continue
        dir=$(basename "$setting_dir")

        # Parse model, task, lang from directory name
        model=$(echo "$dir" | cut -d'_' -f1)
        rest=$(echo "$dir" | sed "s/${model}_//")
        lang=$(echo "$rest" | grep -oP '[^_]+$' | head -1)
        task=$(echo "$rest" | sed "s/_n[0-9]*$//" | sed "s/_${lang}$//")

        # Skip tasks not in combo list
        if ! printf '%s\n' "${COMBO_TASKS[@]}" | grep -q "^${task}$"; then
            continue
        fi

        # Check n matches
        if [[ "$dir" != *"_n${N}" ]]; then continue; fi

        for K in "${K_VALUES[@]}"; do
            wait_for_slot $N_GPUS
            gpu=$(next_gpu)
            phys=${GPU_PHYS[$((  (GPU_COUNTER - 1) % N_GPUS  ))]}
            tag="${model}_${task}_${lang}_n${N}_K${K}"
            log="$LOG_DIR/${tag}.log"
            echo "  → $tag  [GPU $phys]"

            (
                CUDA_VISIBLE_DEVICES="$gpu" \
                python -u scripts/run_combo_sweep.py \
                    --model  "$model" \
                    --task   "$task"  \
                    --lang   "$lang"  \
                    --n      "$N"     \
                    --K      "$K"     \
                    --device "cuda:0" \
                    --run_e1e2e3 \
                    2>&1 | tee "$log"
                echo "  [DONE] $tag  $(date)"
            ) &
            pids+=($!)
        done
    done
done

echo "Waiting for all combo jobs …"
for pid in "${pids[@]}"; do
    wait "$pid" || echo "  [warn] pid=$pid non-zero"
done

echo ""
echo "=============================================================="
echo "✅ COMBO PIPELINE COMPLETE — $(date)"
echo "Results: outputs/combo_sweep/"
echo "E1/E2/E3: outputs/e2_e3/ and outputs/e1_logs/"
echo "=============================================================="
