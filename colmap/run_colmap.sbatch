#!/bin/bash
#SBATCH --job-name=colmap-sparse
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

# ---------------------------------------------------------------------------
# Configurable paths & parameters (override via env vars or cluster.env)
# ---------------------------------------------------------------------------
if [ -f "$SLURM_SUBMIT_DIR/cluster.env" ]; then
  # shellcheck disable=SC1091
  source "$SLURM_SUBMIT_DIR/cluster.env"
fi

APPTAINER_MODULE="${APPTAINER_MODULE:-apptainer}"
PYTHON_MODULE="${PYTHON_MODULE:-python}"

SIF="${COLMAP_SIF:-$SLURM_SUBMIT_DIR/colmap.sif}"
FRAMES="${COLMAP_FRAMES:-$SLURM_SUBMIT_DIR/frames}"
OUTPUT_ROOT="${COLMAP_OUTPUT_DIR:-$SLURM_SUBMIT_DIR/outputs}"
VENV_DIR="${COLMAP_VENV:-$SLURM_SUBMIT_DIR/venv}"
VOCAB_TREE="${VOCAB_TREE_PATH:-$SLURM_SUBMIT_DIR/vocab/vocab_tree.bin}"

# Blur filtering (set BLUR_FILTER=0 to use every frame)
BLUR_FILTER="${BLUR_FILTER:-1}"
BLUR_WINDOW="${BLUR_WINDOW:-1}"       # keep sharpest frame per block of N (1 = no thinning)
BLUR_MIN_REL="${BLUR_MIN_REL:-0.5}"   # drop frames below this x local median sharpness
BLUR_MAX_GAP="${BLUR_MAX_GAP:-2}"     # never leave more than this many frames between kept ones

# Reconstruction parameters
CAMERA_MODEL="${CAMERA_MODEL:-OPENCV}"
CAMERA_PARAMS="${CAMERA_PARAMS:-}"
FIX_CAMERA_PRIORS="${FIX_CAMERA_PRIORS:-1}"
STRIDE="${STRIDE:-1}"
MATCHER="${MATCHER:-sequential}"
SEQ_OVERLAP="${SEQ_OVERLAP:-50}"
QUADRATIC_OVERLAP="${QUADRATIC_OVERLAP:-0}"
LOOP_DETECTION="${LOOP_DETECTION:-0}"
VOCAB_PASS="${VOCAB_PASS:-0}"
MAX_FEATURES="${MAX_FEATURES:-16384}"
PEAK_THRESHOLD="${PEAK_THRESHOLD:-0.004}"
MAX_MATCHES="${MAX_MATCHES:-32768}"
EXTRACT_MAX_IMAGE_SIZE="${EXTRACT_MAX_IMAGE_SIZE:-3280}"
INIT_MIN_TRI_ANGLE="${INIT_MIN_TRI_ANGLE:-3}"
ABS_POSE_MIN_NUM_INLIERS="${ABS_POSE_MIN_NUM_INLIERS:-15}"
ABS_POSE_MIN_INLIER_RATIO="${ABS_POSE_MIN_INLIER_RATIO:-0.12}"
MAX_REG_TRIALS="${MAX_REG_TRIALS:-5}"
MULTIPLE_MODELS="${MULTIPLE_MODELS:-1}"
REFINE_EXTRA_PARAMS="${REFINE_EXTRA_PARAMS:-1}"
ALIGN_TO_PLANE="${ALIGN_TO_PLANE:-1}"
UNDISTORT="${UNDISTORT:-1}"
UNDISTORT_MAX_SIZE="${UNDISTORT_MAX_SIZE:-3200}"

# ---------------------------------------------------------------------------
# Environment setup
# ---------------------------------------------------------------------------
if command -v module >/dev/null 2>&1 && [ -n "$APPTAINER_MODULE" ]; then
  module load "$APPTAINER_MODULE"
fi

# Create a unique output folder per run using Job ID and timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULTS="${OUTPUT_ROOT}/run_${SLURM_JOB_ID:-manual}_${TIMESTAMP}"

# Fast node-local scratch directory (falls back to /tmp if TMPDIR is unset)
LOCAL_TMP="${TMPDIR:-/tmp}"
WORK="${LOCAL_TMP}/colmap_${SLURM_JOB_ID:-$$}"
mkdir -p "$WORK/lists" "$RESULTS" "$SLURM_SUBMIT_DIR/logs"

# Guarantee results are synced back to the dedicated directory before cleaning scratch
trap 'rsync -a "$WORK"/ "$RESULTS"/; rm -rf "$WORK"' EXIT

export APPTAINERENV_TMPDIR="$LOCAL_TMP"

# --- Blur filter (runs on the host, outside the container) ---
IMAGE_LIST_ENV=()
if [ "$BLUR_FILTER" = "1" ]; then
  echo "== Blur filtering =="
  if command -v module >/dev/null 2>&1 && [ -n "$PYTHON_MODULE" ]; then
    module load "$PYTHON_MODULE"
  fi
  if [ -f "$VENV_DIR/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
  fi
  python3 "$SLURM_SUBMIT_DIR/blur_filter.py" \
    --input "$FRAMES" \
    --out-list "$WORK/lists/keep.txt" \
    --scores "$WORK/lists/scores.csv" \
    --window "$BLUR_WINDOW" \
    --min-rel "$BLUR_MIN_REL" \
    --max-gap "$BLUR_MAX_GAP" \
    --workers "${SLURM_CPUS_PER_TASK:-0}"
  if [ -n "${VIRTUAL_ENV:-}" ]; then
    deactivate
  fi
  # $WORK is bound to /srv below, so the container sees this path
  IMAGE_LIST_ENV=(--env IMAGE_LIST=/srv/lists/keep.txt)
fi

EXTRA_BINDS=()
EXTRA_ENV=()
if [ -n "$CAMERA_PARAMS" ]; then
  EXTRA_ENV+=(--env CAMERA_PARAMS="$CAMERA_PARAMS")
fi
if { [ "$LOOP_DETECTION" = "1" ] || [ "$VOCAB_PASS" = "1" ] || [ "$MATCHER" = "vocab_tree" ]; } && [ -f "$VOCAB_TREE" ]; then
  EXTRA_BINDS+=(--bind "$VOCAB_TREE":/opt/colmap/vocab_tree.bin:ro)
  EXTRA_ENV+=(--env VOCAB_TREE_PATH=/opt/colmap/vocab_tree.bin)
fi

# Mount run_sparse.sh outside /srv so no empty mount-point stub is rsynced into outputs
apptainer exec --nv --cleanenv \
  --bind "$FRAMES":/mnt:ro \
  --bind "$WORK":/srv \
  --bind "$SLURM_SUBMIT_DIR/run_sparse.sh":/opt/colmap/run_sparse.sh:ro \
  "${EXTRA_BINDS[@]}" \
  --env IMAGE_DIR=/mnt \
  --env OUTPUT_DIR=/srv \
  --env CAMERA_MODEL="$CAMERA_MODEL" \
  --env FIX_CAMERA_PRIORS="$FIX_CAMERA_PRIORS" \
  --env STRIDE="$STRIDE" \
  --env MATCHER="$MATCHER" \
  --env SEQ_OVERLAP="$SEQ_OVERLAP" \
  --env QUADRATIC_OVERLAP="$QUADRATIC_OVERLAP" \
  --env LOOP_DETECTION="$LOOP_DETECTION" \
  --env VOCAB_PASS="$VOCAB_PASS" \
  --env MAX_FEATURES="$MAX_FEATURES" \
  --env PEAK_THRESHOLD="$PEAK_THRESHOLD" \
  --env MAX_MATCHES="$MAX_MATCHES" \
  --env EXTRACT_MAX_IMAGE_SIZE="$EXTRACT_MAX_IMAGE_SIZE" \
  --env INIT_MIN_TRI_ANGLE="$INIT_MIN_TRI_ANGLE" \
  --env ABS_POSE_MIN_NUM_INLIERS="$ABS_POSE_MIN_NUM_INLIERS" \
  --env ABS_POSE_MIN_INLIER_RATIO="$ABS_POSE_MIN_INLIER_RATIO" \
  --env MAX_REG_TRIALS="$MAX_REG_TRIALS" \
  --env MULTIPLE_MODELS="$MULTIPLE_MODELS" \
  --env REFINE_EXTRA_PARAMS="$REFINE_EXTRA_PARAMS" \
  --env ALIGN_TO_PLANE="$ALIGN_TO_PLANE" \
  --env UNDISTORT="$UNDISTORT" \
  --env UNDISTORT_MAX_SIZE="$UNDISTORT_MAX_SIZE" \
  "${IMAGE_LIST_ENV[@]}" \
  "${EXTRA_ENV[@]}" \
  "$SIF" bash /opt/colmap/run_sparse.sh
