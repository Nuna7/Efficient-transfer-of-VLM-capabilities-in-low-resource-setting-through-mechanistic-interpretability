#!/usr/bin/env bash
# =============================================================================
# scripts/run_full_pipeline.sh
# Orchestrates the complete experiment pipeline across all GPUs:
#
#   For each (model, task, lang, n):
#     train → task-eval → save HF → E1 → E2 → E3 → delete HF
#
# Settings match the thesis (Section 3.2):
#   Models: pangea, qwen
#   Tasks:  xm3600, xgqa, marvl, pope_ml
#   N:      250, 500, 1000
#
# Uses run_full_ft.py per job; one GPU per job; staggered 30s launches.
# Edit TARGET_GPU_INDICES and N_VALUES to adjust.
# =============================================================================

set -euo pipefail

# ── CONFIG ────────────────────────────────────────────────────────────────────
TARGET_GPU_INDICES=(1 2 3 4 5 6 7)
N_VALUES=(250 500 1000)
LOG_DIR="logs"
TMP_MODEL_DIR="./tmp_models"
PYTHONPATH_LMMS="/workspace/project/lmms-eval"

mkdir -p "$LOG_DIR" "$TMP_MODEL_DIR"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=8
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export PYTHONPATH_LMMS="$PYTHONPATH_LMMS"
export TMP_MODEL_DIR="$TMP_MODEL_DIR"

echo "=============================================================="
echo "FULL PIPELINE — All Settings × N=(${N_VALUES[*]})"
echo "GPUs: ${TARGET_GPU_INDICES[*]}"
echo "Started: $(date)"
echo "=============================================================="

# ── GPU UUID RESOLUTION ───────────────────────────────────────────────────────
declare -A GPU_UUIDS
while IFS=',' read -r idx uuid; do
    GPU_UUIDS["$(echo "$idx" | xargs)"]="$(echo "$uuid" | xargs)"
done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)

GPUS=()
for idx in "${TARGET_GPU_INDICES[@]}"; do
    if [[ -z "${GPU_UUIDS[$idx]:-}" ]]; then
        echo "ERROR: GPU $idx not found"; exit 1
    fi
    GPUS+=("${GPU_UUIDS[$idx]}")
done

# ── JOB DEFINITIONS ───────────────────────────────────────────────────────────
JOBS=(
    # ── Tier 1: XM3600 Captioning ────────────────────────────────────────────
    "pangea xm3600 id"
    "pangea xm3600 ko"
    "pangea xm3600 tr"
    "pangea xm3600 bn"
    "pangea xm3600 ar"
    "qwen   xm3600 id"
    "qwen   xm3600 ko"
    "qwen   xm3600 tr"
    "qwen   xm3600 bn"
    "qwen   xm3600 ar"
    # ── Tier 2: xGQA VQA ─────────────────────────────────────────────────────
    "pangea xgqa id"
    "pangea xgqa bn"
    "qwen   xgqa id"
    "qwen   xgqa bn"
    # ── Tier 3: MaRVL Binary ─────────────────────────────────────────────────
    # (Qwen excluded — near-ceiling baseline; see thesis Section 3.4.3)
    "pangea marvl id"
    "pangea marvl tr"
    # ── Tier 3: POPE-ML Binary ───────────────────────────────────────────────
    "pangea pope_ml ar"
    "pangea pope_ml pt"
    "pangea pope_ml hi"
)

N_GPUS=${#GPUS[@]}
echo "Unique (model, task, lang) settings: ${#JOBS[@]}"
echo "N values: ${N_VALUES[*]}"
echo "Total runs: $(( ${#JOBS[@]} * ${#N_VALUES[@]} ))"
echo ""

# ── MAIN LOOP ─────────────────────────────────────────────────────────────────
for N in "${N_VALUES[@]}"; do
    echo "╔══════════════════════════════════════════════════════════════╗"
    echo "║  N=${N}  —  $(date)"
    echo "╚══════════════════════════════════════════════════════════════╝"

    job_idx=0
    batch_num=1
    total=${#JOBS[@]}

    while [[ $job_idx -lt $total ]]; do
        end=$(( job_idx + N_GPUS ))
        [[ $end -gt $total ]] && end=$total
        echo ""
        echo "  ── Batch $batch_num (jobs $((job_idx+1))–${end} / ${total}, N=${N}) ──"

        pids=()

        for slot in "${!GPUS[@]}"; do
            [[ $job_idx -ge $total ]] && break

            gpu_uuid="${GPUS[$slot]}"
            gpu_phys="${TARGET_GPU_INDICES[$slot]}"
            read -r model task lang <<< "${JOBS[$job_idx]}"

            tag="${model}_${task}_${lang}_n${N}"
            log_file="$LOG_DIR/${tag}.log"

            echo "  [GPU ${gpu_phys}] ${tag}"

            (
                CUDA_VISIBLE_DEVICES="$gpu_uuid" \
                python -u scripts/run_full_ft.py \
                    --model  "$model" \
                    --task   "$task"  \
                    --lang   "$lang"  \
                    --n      "$N"     \
                    --device "cuda:0" \
                    2>&1 | tee "$log_file"
                echo "  [DONE] ${tag}  $(date)"
            ) &

            pids+=($!)
            job_idx=$(( job_idx + 1 ))
            sleep 30   # stagger launches to avoid simultaneous model loads
        done

        echo "  Waiting for batch $batch_num (${#pids[@]} jobs) …"
        for pid in "${pids[@]}"; do
            wait "$pid" || echo "  [warn] pid=$pid non-zero exit"
        done

        echo "  Batch $batch_num done — $(date)"
        batch_num=$(( batch_num + 1 ))
    done

    echo ""
    echo "╔══════════════════════════════════════════════════════════════╗"
    echo "║  N=${N} COMPLETE — $(date)"
    echo "╚══════════════════════════════════════════════════════════════╝"
    echo ""
done

# ── FINAL SUMMARY ─────────────────────────────────────────────────────────────
echo "=============================================================="
echo "ALL PIPELINE RUNS COMPLETE — $(date)"
echo "=============================================================="
python -u scripts/run_full_ft.py --summary 2>&1 | tee "$LOG_DIR/summary.log"
echo ""
echo "Results:  ./outputs/full_ft/"
echo "E1 logs:  ./outputs/e1_logs/"
echo "E2/E3:    ./outputs/e2_e3/"
echo "=============================================================="
