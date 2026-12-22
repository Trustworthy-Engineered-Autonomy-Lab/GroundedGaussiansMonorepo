#!/bin/bash
#SBATCH --job-name=build-gsplat
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

if [ -f "$SLURM_SUBMIT_DIR/cluster.env" ]; then
  # shellcheck disable=SC1091
  source "$SLURM_SUBMIT_DIR/cluster.env"
fi

APPTAINER_MODULE="${APPTAINER_MODULE:-apptainer}"
CUDA_MODULE="${CUDA_MODULE:-cuda}"
if command -v module >/dev/null 2>&1; then
  [ -n "$CUDA_MODULE" ] && module load "$CUDA_MODULE"
  [ -n "$APPTAINER_MODULE" ] && module load "$APPTAINER_MODULE"
fi

LOCAL_TMP="${TMPDIR:-/tmp}"
export APPTAINER_TMPDIR="$LOCAL_TMP/apptainer_build"
export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-$HOME/.apptainer/cache}"
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR" "$SLURM_SUBMIT_DIR/logs"

SIF_OUT="${GSPLAT_SIF:-$SLURM_SUBMIT_DIR/gsplat_fast.sif}"
BUILD_CPUS="${SLURM_CPUS_PER_TASK:-$(nproc)}"
NVCC_THREADS="${NVCC_THREADS:-4}"
MAX_JOBS=$(( BUILD_CPUS / NVCC_THREADS ))
[ "$MAX_JOBS" -lt 1 ] && MAX_JOBS=1

# Work on a copy so the original .def isn't modified
DEF_COPY="$LOCAL_TMP/gsplat_${SLURM_JOB_ID:-$$}.def"
cp "$SLURM_SUBMIT_DIR/gsplat.def" "$DEF_COPY"
sed -i "s/^\(\s*export MAX_JOBS=\)[0-9]*/\1${MAX_JOBS}/" "$DEF_COPY"
sed -i "s/^\(\s*export NVCC_THREADS=\)[0-9]*/\1${NVCC_THREADS}/" "$DEF_COPY"
sed -i "s/^\(\s*export CMAKE_BUILD_PARALLEL_LEVEL=\)[0-9]*/\1${BUILD_CPUS}/" "$DEF_COPY"
sed -i "s/^\(\s*export MAKEFLAGS=\"-j\)[0-9]*/\1${BUILD_CPUS}/" "$DEF_COPY"

if [ -n "${GSPLAT_BASE_REF:-}" ]; then
  sed -i "s/^\(\s*GSPLAT_REF=\)[^[:space:]]*/\1${GSPLAT_BASE_REF}/" "$DEF_COPY"
fi
if [ -n "${CUDA_ARCHITECTURES:-}" ]; then
  sed -i "s/^\(\s*export CUDA_ARCHITECTURES=\)\"[^\"]*\"/\1\"${CUDA_ARCHITECTURES}\"/" "$DEF_COPY"
fi
if [ -n "${TORCH_CUDA_ARCH_LIST:-}" ]; then
  sed -i "s/^\(\s*export TORCH_CUDA_ARCH_LIST=\)\"[^\"]*\"/\1\"${TORCH_CUDA_ARCH_LIST}\"/" "$DEF_COPY"
fi

# Build to local disk, then copy the SIF back
apptainer build --fakeroot "$LOCAL_TMP/gsplat.sif" "$DEF_COPY"
cp "$LOCAL_TMP/gsplat.sif" "$SIF_OUT"
rm -f "$DEF_COPY" "$LOCAL_TMP/gsplat.sif"
