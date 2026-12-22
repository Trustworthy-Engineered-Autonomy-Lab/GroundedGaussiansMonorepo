#!/usr/bin/env bash
# Stitch 0001.jpg, 0002.jpg, ... into a video at 21 fps with the frame
# index burned into the top-right corner.
#
# Usage: ./stitch.sh [input_dir] [output.mp4]
#   Optional env vars: FPS (21), FONT_FRAC (15), FONTFILE, EXT (jpg)

set -euo pipefail
trap 'echo "Error: command failed at line $LINENO: $BASH_COMMAND" >&2' ERR

DIR="${1:-.}"
OUT="${2:-output.mp4}"
FPS="${FPS:-21}"
EXT="${EXT:-jpg}"
FONT_FRAC="${FONT_FRAC:-15}"   # font size = image height / FONT_FRAC

command -v ffmpeg  >/dev/null || { echo "ffmpeg not found"  >&2; exit 1; }
command -v ffprobe >/dev/null || { echo "ffprobe not found" >&2; exit 1; }

# Find first frame and its numeric index (handles sequences not starting at 1)
shopt -s nullglob
FILES=("$DIR"/[0-9][0-9][0-9][0-9].$EXT)   # glob results are already sorted
shopt -u nullglob
if (( ${#FILES[@]} == 0 )); then
  echo "No NNNN.$EXT files found in '$DIR'" >&2
  exit 1
fi
FIRST="${FILES[0]}"
echo "Found ${#FILES[@]} frames, first: $FIRST"
START=$((10#$(basename "$FIRST" ".$EXT")))

# Scale the font to the image height so the counter is readable at ~3k res
HEIGHT=$(ffprobe -v error -select_streams v:0 -show_entries stream=height \
         -of csv=p=0 "$FIRST")
FONT_SIZE=$((HEIGHT / FONT_FRAC))
MARGIN=$((FONT_SIZE / 2))

# Pick a font file (drawtext needs one if fontconfig isn't available)
if [[ -z "${FONTFILE:-}" ]]; then
  for f in \
    /System/Library/Fonts/Menlo.ttc \
    /System/Library/Fonts/Monaco.ttf \
    /usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf \
    /usr/share/fonts/dejavu/DejaVuSansMono-Bold.ttf \
    /usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf \
    /Library/Fonts/Arial.ttf \
    "C:/Windows/Fonts/consola.ttf"; do
    if [[ -f "$f" ]]; then FONTFILE="$f"; break; fi
  done
fi
[[ -n "${FONTFILE:-}" ]] || { echo "No font found; set FONTFILE=/path/to/font.ttf" >&2; exit 1; }

# eif:n+START:d:5 -> frame number (matches the filename index), zero-padded to 5
VF="drawtext=fontfile='${FONTFILE}'"
VF+=":text='%{eif\:n+${START}\:d\:5}'"
VF+=":fontsize=${FONT_SIZE}:fontcolor=white"
VF+=":box=1:boxcolor=black@0.6:boxborderw=$((FONT_SIZE / 4))"
VF+=":x=w-tw-${MARGIN}:y=${MARGIN}"
# libx264 + yuv420p need even dimensions
VF+=",scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p"

echo "Frames start at ${START}, height ${HEIGHT}px, font size ${FONT_SIZE}px"

ffmpeg -y -framerate "$FPS" -start_number "$START" \
  -i "$DIR/%04d.$EXT" \
  -vf "$VF" \
  -c:v libx264 -preset medium -crf 18 -movflags +faststart \
  "$OUT"

echo "Wrote $OUT"