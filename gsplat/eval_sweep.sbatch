#!/bin/bash
#SBATCH --job-name=eval-gsplat
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%A_%a.out
# Usage: ./eval_sweep.sbatch <sweep_dir> [%max_concurrent]
#   Optional env: EVAL_STEP=10000 (evaluates checkpoint step EVAL_STEP - 1)

set -euo pipefail

EVAL_STEP="${EVAL_STEP:-10000}"
CKPT_STEP=$(( EVAL_STEP - 1 ))

# 1. Sweep Directory & Configuration Discovery
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$SCRIPT_DIR}"
SWEEP_DIR="${1:-}"
THROTTLE=""

if [[ "$SWEEP_DIR" == %* ]]; then
    THROTTLE="$SWEEP_DIR"
    SWEEP_DIR=""
elif [ $# -gt 1 ] && [[ "$2" == %* ]]; then
    THROTTLE="$2"
fi

if [ -z "$SWEEP_DIR" ]; then
    # Default to the most recent sweep directory under outputs/
    LATEST_SWEEP=$(find "${GSPLAT_OUTPUT_DIR:-$SUBMIT_DIR/outputs}" -maxdepth 1 -type d -name 'sweep_*' 2>/dev/null | sort | tail -n 1 || true)
    SWEEP_DIR="$LATEST_SWEEP"
fi

if [ -z "$SWEEP_DIR" ] || [ ! -d "$SWEEP_DIR" ]; then
    echo "Error: Specify a valid sweep directory: $0 <sweep_dir> [%max_concurrent]" >&2
    exit 1
fi

mapfile -t CONFIG_DIRS < <(find "$SWEEP_DIR" -maxdepth 1 -mindepth 1 -type d -name 'start*' | sort)
TOTAL_TASKS=${#CONFIG_DIRS[@]}

if [ "$TOTAL_TASKS" -eq 0 ]; then
    echo "Error: No 'start*' configuration directories found in $SWEEP_DIR" >&2
    exit 1
fi
MAX_TASK_IDX=$(( TOTAL_TASKS - 1 ))

# 2. Automatic Array Scaling & Submission
if [ -z "${SLURM_JOB_ID:-}" ] || [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    ARRAY_SPEC="0-${MAX_TASK_IDX}${THROTTLE}"
    mkdir -p logs
    echo "=========================================================="
    echo "Found $TOTAL_TASKS configurations in: $SWEEP_DIR"
    echo "Evaluating step $EVAL_STEP (checkpoint step $CKPT_STEP)"
    echo "Submitting Slurm array: sbatch --array=$ARRAY_SPEC ..."
    echo "=========================================================="
    sbatch --export=ALL --array="$ARRAY_SPEC" "$0" "$SWEEP_DIR"
    exit 0
fi

TASK_ID="$SLURM_ARRAY_TASK_ID"
if [ "$TASK_ID" -ge "$TOTAL_TASKS" ]; then
    echo "Task ID $TASK_ID >= total configurations ($TOTAL_TASKS). Exiting."
    exit 0
fi

CONFIG_DIR="${CONFIG_DIRS[$TASK_ID]}"
DIR_NAME=$(basename "$CONFIG_DIR")

START_STEP=$(echo "$DIR_NAME" | sed -E 's/.*start([0-9]+)_lambda([0-9.eE+-]+).*/\1/')
LAMBDA=$(echo "$DIR_NAME" | sed -E 's/.*start([0-9]+)_lambda([0-9.eE+-]+).*/\2/')

# 3. Shared Environment & Path Setup
# shellcheck disable=SC1091
source "$SLURM_SUBMIT_DIR/common.sh"
load_gsplat_modules

SRC="${LOCAL_TMP}/gsplat_src_${SLURM_JOB_ID}"
mkdir -p "$SRC" "$LOG_DIR"
trap 'rm -rf "$SRC"' EXIT

export APPTAINERENV_TMPDIR="$LOCAL_TMP"
export CUDA_LAUNCH_BLOCKING="${CUDA_LAUNCH_BLOCKING:-1}"

echo "=========================================================="
echo "Array Task ID : $TASK_ID / $MAX_TASK_IDX"
echo "Evaluating    : $DIR_NAME (step $EVAL_STEP / ckpt $CKPT_STEP)"
echo "Parameters    : start_step=$START_STEP, lambda=$LAMBDA"
echo "Directory     : $CONFIG_DIR"
echo "=========================================================="

CKPT="$CONFIG_DIR/ckpts/ckpt_${CKPT_STEP}_rank0.pt"
VAL_JSON="$CONFIG_DIR/stats/val_step${CKPT_STEP}.json"

if [ -f "$VAL_JSON" ]; then
    echo "[$DIR_NAME] $(basename "$VAL_JSON") already exists! Exiting."
    exit 0
fi

if [ ! -f "$CKPT" ]; then
    echo "[$DIR_NAME] Error: $CKPT not found!" >&2
    exit 1
fi

clone_gsplat_repo "$SRC"

MAX_STEPS="$EVAL_STEP" EVAL_STEPS="$EVAL_STEP" \
    SPLINE_LOSS=1 SPLINE_LAMBDA="$LAMBDA" SPLINE_START_STEP="$START_STEP" \
    build_gsplat_args

apptainer exec --nv --cleanenv \
    --bind "$DATA_DIR":/data:ro \
    --bind "$CONFIG_DIR":/workspace \
    --bind "$SRC":/opt/gsplat \
    "$SIF" python /opt/gsplat/examples/simple_trainer.py default \
    --ckpt "/workspace/ckpts/ckpt_${CKPT_STEP}_rank0.pt" \
    "${GSPLAT_ARGS[@]}"

echo "Successfully generated $VAL_JSON"
