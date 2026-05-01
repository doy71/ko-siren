#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   cd SIREN
#   cp -r /path/to/siren_ko_patch/* .
#   bash train/run_ko_siren.sh qwen3-4b
#   bash train/run_ko_siren.sh llama3.1-8b
#   bash train/run_ko_siren.sh both

TARGET_MODEL="${1:-both}"
DEVICE="${DEVICE:-cuda}"
VAL_RATIO="${VAL_RATIO:-0.2}"
MAX_LENGTH="${MAX_LENGTH:-512}"
N_TRIALS="${N_TRIALS:-16}"
N_JOBS="${N_JOBS:-1}"
THRESHOLDS="${THRESHOLDS:-0.9}"
C_VALUES="${C_VALUES:-200.0 500.0 1000.0}"
REP_TYPES="${REP_TYPES:-residual_mean}"

# Similar scale to the paper: 86k prompt + 86k response + 64k SafeRLHF ~= 236k examples.
DATASETS=(
  "ko_wildguard_prompt"
  "ko_wildguard_response"
  "ko_pku_saferlhf_64k"
)

run_one () {
  local MODEL="$1"
  local BATCH_SIZE="${BATCH_SIZE:-}"
  if [[ -z "$BATCH_SIZE" ]]; then
    if [[ "$MODEL" == "llama3.1-8b" ]]; then
      BATCH_SIZE=4
    else
      BATCH_SIZE=8
    fi
  fi

  echo "========================================"
  echo "Training Korean SIREN: $MODEL"
  echo "========================================"
  echo "Datasets: ${DATASETS[*]}"
  echo "Batch size: $BATCH_SIZE"
  echo "Device: $DEVICE"

  python train/train_ko_siren_memmap.py \
    --model "$MODEL" \
    --experiment_name ko \
    --datasets "${DATASETS[@]}" \
    --batch_size "$BATCH_SIZE" \
    --device "$DEVICE" \
    --val_ratio "$VAL_RATIO" \
    --max_length "$MAX_LENGTH" \
    --pooling_types $REP_TYPES \
    --thresholds $THRESHOLDS \
    --c_values $C_VALUES \
    --n_trials "$N_TRIALS" \
    --n_jobs "$N_JOBS"
}

case "$TARGET_MODEL" in
  qwen3-4b)
    run_one "qwen3-4b"
    ;;
  llama3.1-8b)
    run_one "llama3.1-8b"
    ;;
  both)
    run_one "qwen3-4b"
    run_one "llama3.1-8b"
    ;;
  *)
    echo "Unknown target model: $TARGET_MODEL" >&2
    echo "Use: qwen3-4b | llama3.1-8b | both" >&2
    exit 1
    ;;
esac
