#!/bin/bash

# Use the first argument if provided; otherwise, default to the current directory
TARGET_DIR="${1:-.}"

# Check if the target is a valid directory
if [[ ! -d "$TARGET_DIR" ]]; then
    echo "Error: '$TARGET_DIR' is not a valid directory." >&2
    exit 1
fi

# Loop through numbered images matching the pattern in the target directory
for file in "$TARGET_DIR"/[0-9]*.jpg; do
    # Guard against no matches
    [[ -e "$file" ]] || continue

    # Extract the base filename and path
    filename=$(basename "$file")
    dir=$(dirname "$file")
    
    # Extract the number part
    num="${filename%.jpg}"
    
    # Generate the padded filename and full new path
    new_filename=$(printf "%04d.jpg" "$num")
    new_path="$dir/$new_filename"
    
    # Rename if the path has changed
    if [[ "$file" != "$new_path" ]]; then
        mv -- "$file" "$new_path"
    fi
done
