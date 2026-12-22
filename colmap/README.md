# COLMAP Sparse Reconstruction

Slurm + Apptainer pipeline for blur filtering and COLMAP sparse SfM reconstruction.

## Repository Layout

- `blur_filter.py` — relative sharpness filtering (generates `lists/keep.txt` and `lists/scores.csv`)
- `run_sparse.sh` — container-side COLMAP 4.x extraction, matching, mapping, plane alignment, and undistortion script
- `run_colmap.sbatch` — Slurm job wrapper
- `requirements.txt` — host Python dependencies for `blur_filter.py`
- `cluster.env.example` — template for cluster-specific paths and parameter overrides
- `logs/` — Slurm logs (includes `colmap-sparse-51649767.out` from the best run)
- `outputs/` — COLMAP output directory (gitignored; store full runs on OneDrive)

## Setup

1. Copy `cluster.env.example` to `cluster.env` and adjust module names, container path, and input frames path as needed.
2. Create the host Python venv for blur filtering:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
3. Download from the [TEA Lab OneDrive folder](https://uflorida-my.sharepoint.com/:f:/r/personal/iruchkin_ufl_edu/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Firuchkin%5Fufl%5Fedu%2FDocuments%2FTEA%20Lab%20OneDrive%2FGrounded%20Gaussians&share=cgp72ocbwIBjR6jF60mHfCezEgUDniZiXBh64n4g6m5W7ZbeYw) *(TEA Lab members only)* into this directory (or point to them in `cluster.env`):
   - `colmap.sif` (COLMAP 4.2.1 with CUDA)
   - `frames/` (or symlink `frames -> /path/to/11_16_dataset_iphone/images`)
   - Optional: `vocab/vocab_tree.bin` (only needed if `LOOP_DETECTION=1`, `VOCAB_PASS=1`, or `MATCHER=vocab_tree`)

## Running

```bash
mkdir -p logs outputs
sbatch run_colmap.sbatch
```

Override any parameter inline or via `cluster.env`:

```bash
BLUR_FILTER=0 CAMERA_MODEL=PINHOLE sbatch run_colmap.sbatch
```

## Reference Run for `20261120_210759_iphone_lambda_0.002` & `20261120_210733_iphone_vanilla`

- **Slurm log (in Git):** `logs/colmap-sparse-51649767.out`
- **Reconstruction (on OneDrive):** `run_51649767_20261116_172405_iphone` (input dataset: `11_16_dataset_iphone/images`, 822 frames; original video: `IMG_6569.mov`)
  - Use **`sparse/0/`** (822 images, 227,223 points; `OPENCV` 3840×2160) with raw `images/`.
  - **Ignore `undistorted/`** — it only has 4 images from before `sparse/0` and `sparse/1` were swapped (the 4-image fragment is now in `sparse/1/`).
  - **Coordinate/scale note:** `model_aligner --alignment_type plane` only levels the ground plane in arbitrary monocular scale (not metric meters or physical racetrack alignment).
  - After downloading from OneDrive, re-link `images/` inside `run_51649767_20261116_172405_iphone/` to your local `11_16_dataset_iphone/images` directory.
