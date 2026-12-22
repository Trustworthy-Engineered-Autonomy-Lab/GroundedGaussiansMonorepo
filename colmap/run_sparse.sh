#!/usr/bin/env bash
set -euo pipefail

# ---------------------------------------------------------------------------
# COLMAP 4.x sparse reconstruction (fisheye indoor track, loop closure focus)
#
# Required env: IMAGE_DIR, OUTPUT_DIR, CAMERA_MODEL
# Optional env (defaults shown):
#   CAMERA_PARAMS        initial intrinsics, e.g. "fx,fy,cx,cy,k1,k2,p1,p2"
#   STRIDE=1             keep every Nth frame (1 = all frames)
#   SEQ_OVERLAP=50       sequential matching window (in kept frames)
#   MATCHER=sequential   sequential | vocab_tree | exhaustive
#   LOOP_DETECTION=0     loop detection inside the sequential matcher (0 = disabled)
#   VOCAB_TREE_PATH=""   path to vocab_tree.bin (for vocab_tree / loop detection)
#   MAX_FEATURES=16384   SIFT cap per image (keeps largest-scale features)
#   PEAK_THRESHOLD=0.004 SIFT contrast threshold; lower = more features detected
#   FIRST_OCTAVE=0       0 = no 2x upsampling (fewer noisy tiny features, less RAM);
#                        COLMAP's default is -1
#   EXTRACT_MAX_IMAGE_SIZE=3280  max image side length during feature extraction
#   MAX_MATCHES=$MAX_FEATURES  max features per image used in matching (GPU mem ~ n^2)
#   MAX_RATIO=0.85       SIFT ratio test threshold (higher = more matches)
#   QUADRATIC_OVERLAP=0  match pairs at 2^k steps in sequential matching
#   VOCAB_PASS=0         extra vocab-tree matching pass after sequential (0 = disabled)
#   USE_AFFINE_DSP=1     affine shape + domain size pooling (CPU extraction)
#   MAPPER=incremental   incremental | global (global = GLOMAP-style pipeline)
#   MULTIPLE_MODELS=1    incremental mapper only: 0 = stop after first model
#   FIX_CAMERA_PRIORS=1  lock fx,fy,cx,cy during bundle adjustment
#   ALIGN_TO_PLANE=1     align reconstruction to principal ground plane (fixes Z drift)
#   ALIGN_MAX_ERROR=2.0  max error for plane alignment (in distance units)
#   REFINE_EXTRA_PARAMS=1 allow distortion refinement while keeping fx,fy,cx,cy locked
#   MIN_NUM_MATCHES=15   min matches to consider an image pair for mapping
#   INIT_MIN_TRI_ANGLE=3 min triangulation angle for initial pair (degrees)
#   ABS_POSE_MIN_NUM_INLIERS=15 min inliers for image registration
#   ABS_POSE_MIN_INLIER_RATIO=0.12 min inlier ratio for image registration
#   MAX_REG_TRIALS=5     max registration attempts per image
#   VIEW_GRAPH_CALIBRATE=1  global mapper only: run view_graph_calibrator
#   IMAGE_LIST           optional keep-list from blur_filter.py (one filename per
#                        line, relative to IMAGE_DIR); set STRIDE=1 when using it
#   MASK_DIR             optional folder of masks (<image_name>.png, black=ignore)
#   UNDISTORT=1          run image_undistorter to PINHOLE for gsplat
#   UNDISTORT_MAX_SIZE=3200
#   NUM_THREADS=$(nproc)
#
# Every optional COLMAP flag is checked against `colmap <cmd> -h` first. If the
# installed build does not know a flag, it is skipped with a WARN line instead
# of aborting the job, so grep the log for "WARN" after a run.
# ---------------------------------------------------------------------------

STRIDE="${STRIDE:-1}"
SEQ_OVERLAP="${SEQ_OVERLAP:-50}"
MATCHER="${MATCHER:-sequential}"
LOOP_DETECTION="${LOOP_DETECTION:-0}"
VOCAB_PASS="${VOCAB_PASS:-0}"
VOCAB_TREE_PATH="${VOCAB_TREE_PATH:-}"
MAX_FEATURES="${MAX_FEATURES:-16384}"
PEAK_THRESHOLD="${PEAK_THRESHOLD:-0.004}"
FIRST_OCTAVE="${FIRST_OCTAVE:-0}"
EXTRACT_MAX_IMAGE_SIZE="${EXTRACT_MAX_IMAGE_SIZE:-3280}"
MAX_MATCHES="${MAX_MATCHES:-$MAX_FEATURES}"
MAX_RATIO="${MAX_RATIO:-0.85}"
QUADRATIC_OVERLAP="${QUADRATIC_OVERLAP:-0}"
USE_AFFINE_DSP="${USE_AFFINE_DSP:-1}"
MAPPER="${MAPPER:-incremental}"
MULTIPLE_MODELS="${MULTIPLE_MODELS:-1}"
FIX_CAMERA_PRIORS="${FIX_CAMERA_PRIORS:-1}"
REFINE_EXTRA_PARAMS="${REFINE_EXTRA_PARAMS:-1}"
ALIGN_TO_PLANE="${ALIGN_TO_PLANE:-1}"
ALIGN_MAX_ERROR="${ALIGN_MAX_ERROR:-2.0}"
MIN_NUM_MATCHES="${MIN_NUM_MATCHES:-15}"
INIT_MIN_TRI_ANGLE="${INIT_MIN_TRI_ANGLE:-3}"
ABS_POSE_MIN_NUM_INLIERS="${ABS_POSE_MIN_NUM_INLIERS:-15}"
ABS_POSE_MIN_INLIER_RATIO="${ABS_POSE_MIN_INLIER_RATIO:-0.12}"
MAX_REG_TRIALS="${MAX_REG_TRIALS:-5}"
VIEW_GRAPH_CALIBRATE="${VIEW_GRAPH_CALIBRATE:-1}"
UNDISTORT="${UNDISTORT:-1}"
UNDISTORT_MAX_SIZE="${UNDISTORT_MAX_SIZE:-3200}"
NUM_THREADS="${NUM_THREADS:-$(nproc)}"

DB="$OUTPUT_DIR/database.db"
DB_GLOBAL="$OUTPUT_DIR/database_global.db"
SPARSE="$OUTPUT_DIR/sparse"
SUBSET="$OUTPUT_DIR/images_subset"

# ---------------------------------------------------------------------------
# Flag-checking helpers
# ---------------------------------------------------------------------------
declare -A HELP_CACHE

load_help() { # <subcommand>
  if [ -z "${HELP_CACHE[$1]+x}" ]; then
    HELP_CACHE[$1]="$(colmap "$1" -h 2>&1 || true)"
  fi
}

supports() { # <subcommand> <flag name without leading dashes>
  load_help "$1"
  grep -qF -- "--$2 " <<<"${HELP_CACHE[$1]}"
}

# add_opt <array_name> <subcommand> <value> <flag> [<alt_flag> ...]
# Appends "--flag value" for the first spelling the installed colmap accepts.
add_opt() {
  local -n _target="$1"
  local cmd="$2" val="$3" f
  shift 3
  for f in "$@"; do
    if supports "$cmd" "$f"; then
      _target+=("--$f" "$val")
      return 0
    fi
  done
  echo "WARN: 'colmap $cmd' has none of [$*]; skipping" >&2
  return 0
}

# ---------------------------------------------------------------------------
# Memory logger: samples colmap RSS and container cgroup usage every 10 s
# ---------------------------------------------------------------------------
start_mem_watch() {
  (
    while true; do
      rss="$(ps -C colmap -o rss= 2>/dev/null | awk '{s+=$1} END{printf "%.1f", s/1048576}')"
      cg="n/a"
      if [ -r /sys/fs/cgroup/memory.current ]; then
        cg="$(awk '{printf "%.1f", $1/1073741824}' /sys/fs/cgroup/memory.current)"
      fi
      echo "$(date +%T) colmap_rss_GB=${rss:-0} cgroup_GB=$cg" >> "$OUTPUT_DIR/mem.log"
      sleep 10
    done
  ) &
  MEM_WATCH_PID=$!
  trap 'kill "$MEM_WATCH_PID" 2>/dev/null || true' EXIT
}

echo "== COLMAP version =="
colmap version 2>&1 || colmap -h 2>&1 | head -n 3 || true

if [ -z "$(ls -A "$IMAGE_DIR" 2>/dev/null)" ]; then
  echo "No images found in $IMAGE_DIR" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"

# Start clean so reruns don't mix with a stale database or old models
rm -f "$DB" "$DB_GLOBAL"
rm -rf "$SPARSE" "$SUBSET"
mkdir -p "$SPARSE"
start_mem_watch

# ---------------------------------------------------------------------------
# Optional frame subsampling (symlinks keep filenames and ordering, which the
# sequential matcher relies on)
# ---------------------------------------------------------------------------
if [ "$STRIDE" -gt 1 ]; then
  echo "== Subsampling: every ${STRIDE}th frame =="
  mkdir -p "$SUBSET"
  i=0
  while IFS= read -r f; do
    if [ $((i % STRIDE)) -eq 0 ]; then
      ln -s "$(readlink -f "$f")" "$SUBSET/$(basename "$f")"
    fi
    i=$((i + 1))
  done < <(find "$IMAGE_DIR" -maxdepth 1 -type f \
             \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | sort)
  MAP_IMAGE_DIR="$SUBSET"
  echo "Kept $(ls "$SUBSET" | wc -l) of $i frames"
else
  MAP_IMAGE_DIR="$IMAGE_DIR"
fi

# ---------------------------------------------------------------------------
echo "== Feature extraction =="
EXTRACT_ARGS=(
  --database_path "$DB"
  --image_path "$MAP_IMAGE_DIR"
  --ImageReader.single_camera 1
  --ImageReader.camera_model "$CAMERA_MODEL"
)
if [ -n "${CAMERA_PARAMS:-}" ]; then
  EXTRACT_ARGS+=(--ImageReader.camera_params "$CAMERA_PARAMS")
fi
if [ -n "${MASK_DIR:-}" ] && [ -d "$MASK_DIR" ]; then
  EXTRACT_ARGS+=(--ImageReader.mask_path "$MASK_DIR")
fi
if [ -n "${IMAGE_LIST:-}" ] && [ -f "$IMAGE_LIST" ]; then
  echo "Using image list: $IMAGE_LIST ($(wc -l < "$IMAGE_LIST") frames)"
  EXTRACT_ARGS+=(--image_list_path "$IMAGE_LIST")
fi

add_opt EXTRACT_ARGS feature_extractor "$MAX_FEATURES"   SiftExtraction.max_num_features
add_opt EXTRACT_ARGS feature_extractor "$PEAK_THRESHOLD"  SiftExtraction.peak_threshold
add_opt EXTRACT_ARGS feature_extractor "$FIRST_OCTAVE"    SiftExtraction.first_octave
add_opt EXTRACT_ARGS feature_extractor "$EXTRACT_MAX_IMAGE_SIZE"  FeatureExtraction.max_image_size SiftExtraction.max_image_size
add_opt EXTRACT_ARGS feature_extractor "$NUM_THREADS" FeatureExtraction.num_threads SiftExtraction.num_threads

if [ "$USE_AFFINE_DSP" = "1" ]; then
  # Affine shape and DSP are CPU-only, so extraction must run on the CPU
  add_opt EXTRACT_ARGS feature_extractor 1 SiftExtraction.estimate_affine_shape
  add_opt EXTRACT_ARGS feature_extractor 1 SiftExtraction.domain_size_pooling
  add_opt EXTRACT_ARGS feature_extractor 0 FeatureExtraction.use_gpu SiftExtraction.use_gpu
fi
colmap feature_extractor "${EXTRACT_ARGS[@]}"

# ---------------------------------------------------------------------------
echo "== Matching ($MATCHER) =="

# Options shared by every matcher (matching itself stays on the GPU)
common_match_opts() { # <subcommand> <array_name>
  add_opt "$2" "$1" 1     FeatureMatching.guided_matching SiftMatching.guided_matching
  add_opt "$2" "$1" "$MAX_MATCHES" FeatureMatching.max_num_matches SiftMatching.max_num_matches
  # COLMAP's default (-1) uses every core on the node, not the Slurm allocation
  add_opt "$2" "$1" "$NUM_THREADS" FeatureMatching.num_threads SiftMatching.num_threads
  add_opt "$2" "$1" "$MAX_RATIO"  SiftMatching.max_ratio FeatureMatching.max_ratio
}

run_vocab_tree() {
  local args=(
    --database_path "$DB"
    --VocabTreeMatching.vocab_tree_path "$VOCAB_TREE_PATH"
  )
  add_opt args vocab_tree_matcher 100 VocabTreeMatching.num_images
  add_opt args vocab_tree_matcher 10  VocabTreeMatching.num_nearest_neighbors
  add_opt args vocab_tree_matcher 256 VocabTreeMatching.num_checks
  common_match_opts vocab_tree_matcher args
  colmap vocab_tree_matcher "${args[@]}"
}

case "$MATCHER" in
  exhaustive)
    EXH_ARGS=(--database_path "$DB")
    common_match_opts exhaustive_matcher EXH_ARGS
    colmap exhaustive_matcher "${EXH_ARGS[@]}"
    ;;
  vocab_tree)
    run_vocab_tree
    ;;
  *)
    SEQ_ARGS=(
      --database_path "$DB"
      --SequentialMatching.overlap "$SEQ_OVERLAP"
      --SequentialMatching.quadratic_overlap "$QUADRATIC_OVERLAP"
    )
    common_match_opts sequential_matcher SEQ_ARGS
    if [ "$LOOP_DETECTION" = "1" ] && [ -n "${VOCAB_TREE_PATH:-}" ] && [ -f "${VOCAB_TREE_PATH:-}" ]; then
      SEQ_ARGS+=(
        --SequentialMatching.loop_detection 1
        --SequentialMatching.vocab_tree_path "$VOCAB_TREE_PATH"
      )
      add_opt SEQ_ARGS sequential_matcher 10  SequentialMatching.loop_detection_period
      add_opt SEQ_ARGS sequential_matcher 100 SequentialMatching.loop_detection_num_images
      add_opt SEQ_ARGS sequential_matcher 5   SequentialMatching.loop_detection_num_nearest_neighbors
      add_opt SEQ_ARGS sequential_matcher 512 SequentialMatching.loop_detection_num_checks
      add_opt SEQ_ARGS sequential_matcher 20  SequentialMatching.loop_detection_num_images_after_verification
    fi
    colmap sequential_matcher "${SEQ_ARGS[@]}"

    # Extra global-retrieval pass; matches accumulate in the same database
    if [ "$VOCAB_PASS" = "1" ] && [ -n "${VOCAB_TREE_PATH:-}" ] && [ -f "${VOCAB_TREE_PATH:-}" ]; then
      echo "== Matching (extra vocab tree pass) =="
      run_vocab_tree
    fi
    ;;
esac

# ---------------------------------------------------------------------------
echo "== Sparse mapping ($MAPPER) =="
if [ "$MAPPER" = "global" ]; then
  # Global SfM (GLOMAP-style). It leans on decent focal priors, so optionally
  # refine intrinsics from the view graph first. That step edits the database
  # in place, so work on a copy.
  cp "$DB" "$DB_GLOBAL"
  if [ "$VIEW_GRAPH_CALIBRATE" = "1" ]; then
    colmap view_graph_calibrator --database_path "$DB_GLOBAL"
  fi
  colmap global_mapper \
    --database_path "$DB_GLOBAL" \
    --image_path "$MAP_IMAGE_DIR" \
    --output_path "$SPARSE"
else
  MAP_ARGS=(
    --database_path "$DB"
    --image_path "$MAP_IMAGE_DIR"
    --output_path "$SPARSE"
  )
  add_opt MAP_ARGS mapper "$MULTIPLE_MODELS" Mapper.multiple_models
  add_opt MAP_ARGS mapper "$MIN_NUM_MATCHES" Mapper.min_num_matches
  add_opt MAP_ARGS mapper "$INIT_MIN_TRI_ANGLE" Mapper.init_min_tri_angle
  add_opt MAP_ARGS mapper "$ABS_POSE_MIN_NUM_INLIERS" Mapper.abs_pose_min_num_inliers
  add_opt MAP_ARGS mapper "$ABS_POSE_MIN_INLIER_RATIO" Mapper.abs_pose_min_inlier_ratio
  add_opt MAP_ARGS mapper "$MAX_REG_TRIALS" Mapper.max_reg_trials
  add_opt MAP_ARGS mapper "$NUM_THREADS" Mapper.num_threads
  if [ "$FIX_CAMERA_PRIORS" = "1" ]; then
    add_opt MAP_ARGS mapper 0 Mapper.ba_refine_focal_length
    add_opt MAP_ARGS mapper 0 Mapper.ba_refine_principal_point
    add_opt MAP_ARGS mapper "$REFINE_EXTRA_PARAMS" Mapper.ba_refine_extra_params
  fi
  colmap mapper "${MAP_ARGS[@]}"
fi

# ---------------------------------------------------------------------------
# Align reconstruction to principal ground plane (enforces constant elevation)
# ---------------------------------------------------------------------------
if [ "$ALIGN_TO_PLANE" = "1" ]; then
  echo "== Aligning sparse model(s) to ground plane =="
  for model in "$SPARSE"/*/; do
    [ -d "$model" ] || continue
    echo "--- Aligning $model to plane ---"
    mkdir -p "$model/aligned"
    if colmap model_aligner \
         --input_path "$model" \
         --output_path "$model/aligned" \
         --alignment_type plane \
         --alignment_max_error "$ALIGN_MAX_ERROR"; then
      if [ -f "$model/aligned/cameras.bin" ] || [ -f "$model/aligned/cameras.txt" ]; then
        cp -f "$model/aligned"/* "$model/"
        echo "Successfully aligned $(basename "$model") to ground plane."
      fi
    else
      echo "WARN: model_aligner failed on $model; proceeding with unaligned model" >&2
    fi
    rm -rf "$model/aligned"
  done
fi

# ---------------------------------------------------------------------------
echo "== Model summary =="
for model in "$SPARSE"/*/; do
  [ -d "$model" ] || continue
  echo "--- $model ---"
  colmap model_analyzer --path "$model" || true
done

echo "== Exporting text models =="
for model in "$SPARSE"/*/; do
  [ -d "$model" ] || continue
  colmap model_converter \
    --input_path "$model" \
    --output_path "$model" \
    --output_type TXT
done

# ---------------------------------------------------------------------------
# Undistort to PINHOLE for gsplat (uses model 0, normally the largest)
# ---------------------------------------------------------------------------
if [ "$UNDISTORT" = "1" ] && [ -d "$SPARSE/0" ]; then
  echo "== Undistorting model 0 to PINHOLE =="
  colmap image_undistorter \
    --image_path "$MAP_IMAGE_DIR" \
    --input_path "$SPARSE/0" \
    --output_path "$OUTPUT_DIR/undistorted" \
    --output_type COLMAP \
    --max_image_size "$UNDISTORT_MAX_SIZE"
fi

echo "Done. Results in $OUTPUT_DIR"
ls -R "$SPARSE"