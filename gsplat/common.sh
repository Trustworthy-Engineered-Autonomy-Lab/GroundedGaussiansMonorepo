#!/usr/bin/env bash
# Shared configuration and helper functions for gsplat Slurm scripts.
# Override any variable via the environment or an untracked cluster.env file.

if [ -f "${SLURM_SUBMIT_DIR:-$PWD}/cluster.env" ]; then
  # shellcheck disable=SC1091
  source "${SLURM_SUBMIT_DIR:-$PWD}/cluster.env"
fi

BASE_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

APPTAINER_MODULE="${APPTAINER_MODULE:-apptainer}"
CUDA_MODULE="${CUDA_MODULE:-cuda/12.9}"

SIF="${GSPLAT_SIF:-$BASE_DIR/gsplat_fast.sif}"
REPO_URL="${GSPLAT_REPO_URL:-https://github.com/nonagaga/GroundedGaussians.git}"
# Pinned to the exact commit used for 20261120_210759_iphone_lambda_0.002
REPO_REF="${GSPLAT_REF:-fb4e44f}"

DATA_DIR="${GSPLAT_DATA_DIR:-$BASE_DIR/data}"
OUTPUT_DIR="${GSPLAT_OUTPUT_DIR:-$BASE_DIR/outputs}"
LOG_DIR="${GSPLAT_LOG_DIR:-$BASE_DIR/logs}"
LOCAL_TMP="${TMPDIR:-/tmp}"

load_gsplat_modules() {
  if command -v module >/dev/null 2>&1; then
    [ -n "$APPTAINER_MODULE" ] && module load "$APPTAINER_MODULE"
    [ -n "$CUDA_MODULE" ] && module load "$CUDA_MODULE"
  fi
}

# Clone GroundedGaussians at the pinned commit/branch/tag into $1
clone_gsplat_repo() {
  local dest="$1"
  echo "Fetching $REPO_URL @ $REPO_REF..."
  rm -rf "$dest"
  mkdir -p "$dest"
  if [[ "$REPO_REF" =~ ^[0-9a-f]{7,40}$ ]]; then
    git -C "$dest" init -q
    git -C "$dest" remote add origin "$REPO_URL"
    git -C "$dest" fetch --depth 1 origin "$REPO_REF"
    git -C "$dest" checkout -q FETCH_HEAD
  else
    git clone --depth 1 --branch "$REPO_REF" "$REPO_URL" "$dest"
  fi
  echo "Active commit: $(git -C "$dest" log -1 --format='%h - %s (%ci)')"
}

# Build common simple_trainer.py arguments into global array GSPLAT_ARGS.
# Defaults match the best run: 20261120_210759_iphone_lambda_0.002.
build_gsplat_args() {
  local data_factor="${DATA_FACTOR:-1}"
  local max_steps="${MAX_STEPS:-30000}"
  local eval_steps_str="${EVAL_STEPS:-7000 30000}"
  local spline_loss="${SPLINE_LOSS:-1}"
  local spline_lambda="${SPLINE_LAMBDA:-0.002}"
  local spline_start_step="${SPLINE_START_STEP:-5000}"
  local eval_spline_err="${EVAL_SPLINE_ERR:-1}"
  local spline_hsv_lower_str="${SPLINE_HSV_LOWER:-0 27 182}"
  local spline_hsv_upper_str="${SPLINE_HSV_UPPER:-13 255 255}"
  local spline_min_frac="${SPLINE_MIN_FRAC:-0.0004}"
  local spline_tau_str="${SPLINE_TAU:-1.5 3.5 3.5}"
  local spline_band_frac="${SPLINE_BAND_FRAC:-0.7}"
  local spline_segments="${SPLINE_SEGMENTS:-4}"
  local spline_centerline_algo="${SPLINE_CENTERLINE_ALGO:-scan}"
  local spline_downsample_factor="${SPLINE_DOWNSAMPLE_FACTOR:-0.5}"
  local sparse_grad="${SPARSE_GRAD:-0}"
  local dice_loss="${DICE_LOSS:-0}"
  local dice_lambda="${DICE_LAMBDA:-0.0005}"
  local dice_start_step="${DICE_START_STEP:-3000}"
  local eval_dice_err="${EVAL_DICE_ERR:-1}"

  local eval_steps=() hsv_lower=() hsv_upper=() spline_tau=()
  read -r -a eval_steps <<< "$eval_steps_str"
  read -r -a hsv_lower <<< "$spline_hsv_lower_str"
  read -r -a hsv_upper <<< "$spline_hsv_upper_str"
  read -r -a spline_tau <<< "$spline_tau_str"

  GSPLAT_ARGS=(
    --data_dir /data
    --result_dir /workspace
    --data_factor "$data_factor"
    --disable_viewer
    --max_steps "$max_steps"
    --eval_steps "${eval_steps[@]}"
    --spline_lambda "$spline_lambda"
    --spline_start_step "$spline_start_step"
    --spline_hsv_lower "${hsv_lower[@]}"
    --spline_hsv_upper "${hsv_upper[@]}"
    --spline_min_frac "$spline_min_frac"
    --spline_tau "${spline_tau[@]}"
    --spline_band_frac "$spline_band_frac"
    --spline_segments "$spline_segments"
    --spline_centerline_algorithm "$spline_centerline_algo"
    --spline_downsample_factor "$spline_downsample_factor"
    --dice_lambda "$dice_lambda"
    --dice_start_step "$dice_start_step"
  )

  [ "$spline_loss" = "1" ] && GSPLAT_ARGS+=(--spline_loss) || GSPLAT_ARGS+=(--no-spline_loss)
  [ "$eval_spline_err" = "1" ] && GSPLAT_ARGS+=(--eval_spline_err) || GSPLAT_ARGS+=(--no-eval_spline_err)
  [ "$sparse_grad" = "1" ] && GSPLAT_ARGS+=(--sparse_grad) || GSPLAT_ARGS+=(--no-sparse_grad)
  [ "$dice_loss" = "1" ] && GSPLAT_ARGS+=(--dice_loss) || GSPLAT_ARGS+=(--no-dice_loss)
  [ "$eval_dice_err" = "1" ] && GSPLAT_ARGS+=(--eval_dice_err) || GSPLAT_ARGS+=(--no-eval_dice_err)
}
