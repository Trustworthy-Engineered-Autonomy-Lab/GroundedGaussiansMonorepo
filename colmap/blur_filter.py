#!/usr/bin/env python3
"""
Drop blurry frames from a video-frame folder and write a keep-list that COLMAP
can consume via `feature_extractor --image_list_path`.

Method
------
1. Score every frame's sharpness (Tenengrad gradient energy or Laplacian
   variance) on a reduced-resolution grayscale image, inside a central ellipse
   so the black fisheye border and the badly distorted rim don't dominate.
2. Normalize each score by the rolling median of its neighbors. Absolute
   sharpness depends on scene content (a plain wall vs. a textured corner), but
   a motion-blurred frame is almost always much softer than the frames next to
   it. So the test is "score / local median < MIN_REL", not a global threshold.
3. Optionally thin the sequence: keep only the sharpest frame in every block of
   --window frames (replaces blind "every Nth frame" subsampling).
4. Enforce --max-gap: if dropping frames would leave a hole larger than this
   many frames, re-insert the sharpest frame in the hole. Continuity matters
   more than sharpness; a blurry frame beats a broken trajectory.

Usage
-----
  python3 blur_filter.py --input frames --out-list lists/keep.txt \
      --scores lists/scores.csv --window 2 --min-rel 0.6 --max-gap 6

Requires: opencv-python-headless, numpy
"""
import argparse
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

EXTS = {".jpg", ".jpeg", ".png"}
REDUCE_FLAGS = {
    1: cv2.IMREAD_GRAYSCALE,
    2: cv2.IMREAD_REDUCED_GRAYSCALE_2,
    4: cv2.IMREAD_REDUCED_GRAYSCALE_4,
    8: cv2.IMREAD_REDUCED_GRAYSCALE_8,
}


def score_one(task):
    path, reduce, frac, metric = task
    img = cv2.imread(path, REDUCE_FLAGS[reduce])
    if img is None:
        return float("nan")
    h, w = img.shape
    img = cv2.GaussianBlur(img, (3, 3), 0)  # suppress sensor noise (IMX219 is noisy)
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (w // 2, h // 2), (int(w * frac / 2), int(h * frac / 2)),
                0, 0, 360, 255, -1)
    m = mask.astype(bool)
    if metric == "lapvar":
        return float(cv2.Laplacian(img, cv2.CV_32F, ksize=3)[m].var())
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    return float((gx * gx + gy * gy)[m].mean())


def rolling_median(s, radius):
    padded = np.pad(s, (radius, radius), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1)
    return np.median(win, axis=1)


def fill_gaps(keep, s, max_gap):
    keep = sorted(set(keep))
    if not keep:
        keep = [int(np.argmax(s))]
    out = [keep[0]]
    for k in keep[1:]:
        a = out[-1]
        while k - a > max_gap:
            lo, hi = a + 1, min(k - 1, a + max_gap)
            b = lo + int(np.argmax(s[lo:hi + 1]))
            out.append(b)
            a = b
        out.append(k)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="folder of frames")
    ap.add_argument("--out-list", required=True, help="keep-list for --image_list_path")
    ap.add_argument("--scores", help="optional CSV with per-frame scores")
    ap.add_argument("--metric", choices=["tenengrad", "lapvar"], default="tenengrad")
    ap.add_argument("--reduce", type=int, choices=[1, 2, 4, 8], default=2,
                    help="decode at 1/N resolution (faster; default 2)")
    ap.add_argument("--ellipse", type=float, default=0.9,
                    help="fraction of width/height scored (excludes fisheye rim)")
    ap.add_argument("--median-radius", type=int, default=15,
                    help="frames on each side for the local median")
    ap.add_argument("--min-rel", type=float, default=0.6,
                    help="drop frames scoring below this x local median")
    ap.add_argument("--window", type=int, default=1,
                    help="keep only the sharpest frame per block of N (1 = off)")
    ap.add_argument("--max-gap", type=int, default=6,
                    help="never leave more than this many frames between kept ones")
    ap.add_argument("--workers", type=int, default=0, help="0 = all cores")
    a = ap.parse_args()

    files = sorted(p for p in Path(a.input).iterdir() if p.suffix.lower() in EXTS)
    if not files:
        sys.exit(f"No images in {a.input}")
    n = len(files)
    print(f"Scoring {n} frames ({a.metric}, 1/{a.reduce} res)...")

    tasks = [(str(p), a.reduce, a.ellipse, a.metric) for p in files]
    with Pool(a.workers or None) as pool:
        s = np.array(pool.map(score_one, tasks, chunksize=16), dtype=np.float64)
    s = np.nan_to_num(s, nan=0.0)

    local = rolling_median(s, a.median_radius)
    rel = np.divide(s, local, out=np.zeros_like(s), where=local > 0)

    # Step 3: sharpest frame per block
    if a.window > 1:
        cand = [i + int(np.argmax(s[i:i + a.window])) for i in range(0, n, a.window)]
    else:
        cand = list(range(n))

    # Step 2: drop relative outliers
    sharp = [i for i in cand if rel[i] >= a.min_rel]
    dropped_blur = len(cand) - len(sharp)

    # Step 4: continuity
    final = fill_gaps(sharp, s, a.max_gap)
    reinserted = len(set(final) - set(sharp))
    kept = set(final)

    Path(a.out_list).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_list).write_text("\n".join(files[i].name for i in final) + "\n")

    if a.scores:
        Path(a.scores).parent.mkdir(parents=True, exist_ok=True)
        with open(a.scores, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name", "score", "local_median", "rel", "kept"])
            for i, p in enumerate(files):
                w.writerow([p.name, f"{s[i]:.3f}", f"{local[i]:.3f}",
                            f"{rel[i]:.3f}", int(i in kept)])

    print(f"Candidates after --window {a.window}: {len(cand)}")
    print(f"Dropped as blurry (rel < {a.min_rel}): {dropped_blur}")
    print(f"Re-inserted to honor --max-gap {a.max_gap}: {reinserted}")
    print(f"Kept {len(final)} of {n} frames -> {a.out_list}")
    print("rel percentiles (5/25/50/75): "
          + " ".join(f"{np.percentile(rel, q):.2f}" for q in (5, 25, 50, 75)))


if __name__ == "__main__":
    main()