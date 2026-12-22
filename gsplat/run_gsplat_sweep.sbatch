#!/bin/bash
#SBATCH --job-name=gsplat-sweep
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%A_%a.out
# Optional cluster partition: submit with `sbatch --partition=<name> ...`

set -euo pipefail

# ==============================================================================
# 1. Hyperparameter Sweep Grid (override via START_STEPS / LAMBDAS env vars)
# ==============================================================================
START_STEPS_STR="${START_STEPS_STR:-5000}"
LAMBDAS_STR="${LAMBDAS_STR:-0.0001 0.0002 0.0005 0.001 0.002}"
read -r -a START_STEPS <<< "$START_STEPS_STR"
read -r -a LAMBDAS <<< "$LAMBDAS_STR"

NUM_STEPS=${#START_STEPS[@]}
NUM_LAMBDAS=${#LAMBDAS[@]}
TOTAL_TASKS=$(( NUM_STEPS * NUM_LAMBDAS ))
MAX_TASK_IDX=$(( TOTAL_TASKS - 1 ))

# Sweep runs default to shorter 10k-step training; override with MAX_STEPS / EVAL_STEPS
export MAX_STEPS="${MAX_STEPS:-10000}"
export EVAL_STEPS="${EVAL_STEPS:-7000 10000}"

# ==============================================================================
# Automatic Array Scaling & Submission
# ==============================================================================
if [ -z "${SLURM_JOB_ID:-}" ] || [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    ARRAY_SPEC="0-${MAX_TASK_IDX}"
    if [ $# -gt 0 ] && [[ "$1" == %* ]]; then
        ARRAY_SPEC="0-${MAX_TASK_IDX}$1"
        shift
    fi
    mkdir -p logs
    echo "=========================================================="
    echo "Grid Configuration : $NUM_STEPS start_steps x $NUM_LAMBDAS lambdas = $TOTAL_TASKS total jobs"
    echo "Submitting Slurm array: sbatch --array=$ARRAY_SPEC ..."
    echo "=========================================================="
    sbatch --export=ALL --array="$ARRAY_SPEC" "$0" "$@"
    exit 0
fi

TASK_ID="$SLURM_ARRAY_TASK_ID"
if [ "$TASK_ID" -ge "$TOTAL_TASKS" ]; then
    echo "Task ID $TASK_ID exceeds total combinations ($TOTAL_TASKS). Exiting cleanly."
    exit 0
fi

START_STEP_IDX=$(( TASK_ID / NUM_LAMBDAS ))
LAMBDA_IDX=$(( TASK_ID % NUM_LAMBDAS ))
START_STEP=${START_STEPS[$START_STEP_IDX]}
LAMBDA=${LAMBDAS[$LAMBDA_IDX]}

# ==============================================================================
# 2. Shared Environment & Path Setup
# ==============================================================================
# shellcheck disable=SC1091
source "$SLURM_SUBMIT_DIR/common.sh"
load_gsplat_modules

SWEEP_ID="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-manual}}"
EXP_NAME="start${START_STEP}_lambda${LAMBDA}"
RESULTS="${OUTPUT_DIR}/sweep_${SWEEP_ID}/${EXP_NAME}"
JOB_TAG="${SLURM_JOB_ID:-task${TASK_ID}}"
WORK="${LOCAL_TMP}/gsplat_${JOB_TAG}"
SRC="${LOCAL_TMP}/gsplat_src_${JOB_TAG}"

mkdir -p "$WORK" "$RESULTS" "$LOG_DIR"
trap 'rsync -a "$WORK"/ "$RESULTS"/; rm -rf "$WORK" "$SRC"' EXIT

export APPTAINERENV_TMPDIR="$LOCAL_TMP"
export CUDA_LAUNCH_BLOCKING="${CUDA_LAUNCH_BLOCKING:-1}"

echo "=========================================================="
echo "Sweep Task ID : $TASK_ID / $MAX_TASK_IDX"
echo "Parameters    : spline_start_step=$START_STEP, spline_lambda=$LAMBDA"
echo "Output Dir    : $RESULTS"
echo "=========================================================="

clone_gsplat_repo "$SRC"

SPLINE_LOSS=1 SPLINE_LAMBDA="$LAMBDA" SPLINE_START_STEP="$START_STEP" build_gsplat_args

apptainer exec --nv --cleanenv \
    --bind "$DATA_DIR":/data:ro \
    --bind "$WORK":/workspace \
    --bind "$SRC":/opt/gsplat \
    "$SIF" python /opt/gsplat/examples/simple_trainer.py default \
    "${GSPLAT_ARGS[@]}"
