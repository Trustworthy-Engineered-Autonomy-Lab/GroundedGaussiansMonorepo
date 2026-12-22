#!/usr/bin/env bash

# Usage: bash downsample.sh frames/ out/ start end step
src=$1; dst=$2; a=$3; b=$4; k=$5
mkdir -p "$dst"
i=1

for ((n=a; n<=b; n+=k)); do
  # Pad the source frame number (e.g., 1 -> 0001)
  padded_n=$(printf "%04d" "$n")
  
  # Check if the padded source file exists
  if [ -f "$src/$padded_n.jpg" ]; then
    # Pad the sequential output frame number (e.g., 1 -> 0001)
    padded_i=$(printf "%04d" "$i")
    
    cp "$src/$padded_n.jpg" "$dst/${padded_i}.jpg"
    ((i++))
  fi
done
