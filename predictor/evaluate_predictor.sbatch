#!/bin/bash
#SBATCH --job-name=predictor-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

module load apptainer

# 1. Path Definitions
SIF="$SLURM_SUBMIT_DIR/predictor_env.sif"
DATA_DIR="$SLURM_SUBMIT_DIR/dataset"
RESULTS="$SLURM_SUBMIT_DIR/results"
WORK="$TMPDIR/predictor_${SLURM_JOB_ID}"

# 2. Workspace Setup and Exit Trap
mkdir -p "$WORK" "$RESULTS" "logs"
trap 'rsync -a "$WORK"/ "$RESULTS"/; rm -rf "$WORK"' EXIT

# 3. Environment Variable Propagation
export APPTAINERENV_TMPDIR="$TMPDIR"

# 4. Apptainer Container Execution
apptainer exec --nv --cleanenv \
  --bind "$DATA_DIR":/data:ro \
  --bind "$WORK":/workspace \
  "$SIF" python src/evaluate.py