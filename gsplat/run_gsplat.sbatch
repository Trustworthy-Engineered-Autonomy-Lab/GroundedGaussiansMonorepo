#!/bin/bash
#SBATCH --job-name=gsplat-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Optional cluster partition: submit with `sbatch --partition=<name> run_gsplat.sbatch`

set -euo pipefail

# shellcheck disable=SC1091
source "$SLURM_SUBMIT_DIR/common.sh"
load_gsplat_modules

# 1. Paths
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RUN_NAME="${RUN_NAME:-${TIMESTAMP}}"
RESULTS="${OUTPUT_DIR}/${RUN_NAME}"
JOB_TAG="${SLURM_JOB_ID:-$$}"
WORK="${LOCAL_TMP}/gsplat_${JOB_TAG}"
SRC="${LOCAL_TMP}/gsplat_src_${JOB_TAG}"

# 2. Workspace Setup and Exit Trap
mkdir -p "$WORK" "$RESULTS" "$LOG_DIR"
trap 'rsync -a "$WORK"/ "$RESULTS"/; rm -rf "$WORK" "$SRC"' EXIT

export APPTAINERENV_TMPDIR="$LOCAL_TMP"
export CUDA_LAUNCH_BLOCKING="${CUDA_LAUNCH_BLOCKING:-1}"

# 3. Fetch pinned GroundedGaussians repository
clone_gsplat_repo "$SRC"

# 4. Build trainer arguments (defaults match best run 20261120_210759_iphone_lambda_0.002)
build_gsplat_args

# 5. Apptainer execution (repo mounted over /opt/gsplat to reuse compiled gsplat binary)
apptainer exec --nv --cleanenv \
    --bind "$DATA_DIR":/data:ro \
    --bind "$WORK":/workspace \
    --bind "$SRC":/opt/gsplat \
    "$SIF" python /opt/gsplat/examples/simple_trainer.py default \
    "${GSPLAT_ARGS[@]}"
