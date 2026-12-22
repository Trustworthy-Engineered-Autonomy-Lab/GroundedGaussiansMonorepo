# GroundedGaussians Monorepo

End-to-end research pipeline for **COLMAP** sparse reconstruction, **GroundedGaussians (`gsplat`)** training & hyperparameter sweeps, and auxiliary frame/predictor utilities.

- **GitHub (this repo):** scripts, container recipes, configs, documentation, and lightweight logs/metrics for the paired baseline (`20261120_210733_iphone_vanilla`) and geometry-constrained (`20261120_210759_iphone_lambda_0.002`) runs.
- **Training & eval code fork (`GroundedGaussians`):** kept as a separate repository at [`nonagaga/GroundedGaussians`](https://github.com/nonagaga/GroundedGaussians) and pinned to commit `fb4e44f` in [gsplat/common.sh](gsplat/common.sh).
- **Large files (OneDrive — TEA Lab members only):** [Grounded Gaussians](https://uflorida-my.sharepoint.com/:f:/r/personal/iruchkin_ufl_edu/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Firuchkin%5Fufl%5Fedu%2FDocuments%2FTEA%20Lab%20OneDrive%2FGrounded%20Gaussians&share=cgp72ocbwIBjR6jF60mHfCezEgUDniZiXBh64n4g6m5W7ZbeYw)

> **Access note:** The OneDrive folder above is restricted to **TEA Lab members**. External collaborators will need an alternative copy or access request via the lab.

---

## Repository Structure

```text
.
├── colmap/       # Blur filtering + COLMAP 4.x sparse reconstruction (own logs/ & outputs/)
├── gsplat/       # Apptainer build, GroundedGaussians training, sweeps & ranking (own logs/ & outputs/)
├── tools/        # Frame preprocessing helpers (downsample, zero-padding, ffmpeg labeling)
└── predictor/    # Auxiliary ResNet-LSTM CTE predictor source & Slurm scripts
```

Each pipeline stage (`colmap/`, `gsplat/`) has its own `cluster.env.example`, `.gitignore`, `README.md`, `logs/`, and `outputs/`.

---

## Paired Baseline vs. Geometry-Constrained Runs

Both runs use the exact same COLMAP reconstruction (`run_51649767_20261116_172405_iphone`, 822 frames), `GroundedGaussians` commit `fb4e44f`, `Scene scale: 1.6492556387285235`, and identical `cfg.yml` except `spline_loss`:

| Run | `spline_loss` | PSNR | SSIM | LPIPS | Track Dice | Spline L2 Err | `num_GS` |
|---|---|---|---|---|---|---|---|
| `20261120_210733_iphone_vanilla` | `false` | 35.00 | 0.9711 | 0.1426 | 0.8500 | 0.01494 (`54.96 px`) | 658,046 |
| `20261120_210759_iphone_lambda_0.002` | `true` | 35.14 | 0.9713 | 0.1420 | 0.8497 | 0.01237 (`44.94 px`) | 660,081 |

### Tracked vs. OneDrive Artifacts

| Component | Tracked in Git | Stored on OneDrive (TEA Lab) |
|---|---|---|
| **Dataset** | — | `datasets/11_16_dataset_iphone/` (`IMG_6569.mov` original video + 822 extracted frames in `images/`, ~296 MB) |
| **`colmap/`** | `colmap/logs/colmap-sparse-51649767.out` | `colmap/results/run_51649767_20261116_172405_iphone/` (~1.1 GB), `colmap/colmap.sif` (3.2 GB) |
| **`gsplat/` (best)** | `gsplat/logs/gsplat-train-52151789.out`, `gsplat/outputs/20261120_210759_iphone_lambda_0.002/{cfg.yml,stats/}` | `results/20261120_210759_iphone_lambda_0.002/` (`ckpts/`, `renders/`, `tb/`, `videos/`, ~1.1 GB), `gsplat/gsplat_fast.sif` (9.4 GB) |
| **`gsplat/` (baseline)** | `gsplat/logs/gsplat-train-52151763.out`, `gsplat/outputs/20261120_210733_iphone_vanilla/{cfg.yml,stats/}` | `results/20261120_210733_iphone_vanilla/` (`ckpts/`, `renders/`, `tb/`, `videos/`, ~1.1 GB) |

---

## Important Data & Reproducibility Caveats

1. **No `.ply` exports:** Both runs were trained with `save_ply: false`, so `ply/` is empty. Models are saved as PyTorch checkpoints (`ckpts/ckpt_6999_rank0.pt` and `ckpts/ckpt_29999_rank0.pt`, ~58 MB each).
2. **COLMAP `sparse/0/` vs. `undistorted/`:** Use **`sparse/0/`** (822 images, 227,223 points; `OPENCV` 3840×2160 in `cameras.txt`) together with raw `images/`. **Ignore `undistorted/`** — it only contains **4 images** because `sparse/0` and `sparse/1` were swapped after COLMAP ran (the 4-image fragment is now in `sparse/1/`). `gsplat` trained directly on the raw distorted `images/` (`Warning: COLMAP Camera is not PINHOLE`).
3. **Train/test split & evaluation code:** The split is procedural via `test_every: 8` in `cfg.yml` (every 8th sorted image out of 822). The split logic and evaluation metrics (`psnr`, `ssim`, `lpips`, `track_dice`, `spline_l2_err`) live in [`nonagaga/GroundedGaussians`](https://github.com/nonagaga/GroundedGaussians) @ `fb4e44f`, not in this repo.
4. **Scale & coordinate transforms (not metric):** `colmap model_aligner --alignment_type plane` only levels the ground plane in COLMAP's **arbitrary monocular scale** (no physical meters, origin, or yaw alignment to the racetrack). In addition, `gsplat` ran with `normalize_world_space: true` (`Scene scale: 1.6492556387285235`), applying a second similarity transform inside `GroundedGaussians`'s COLMAP parser that is not saved to `cfg.yml`. Recovering metric scale requires an external reference measurement.
5. **Racetrack maps & physical measurements:** None are present in this repository or dataset archive; distribute any lab measurements separately if available.

---

## Quickstart

### 1. Clone the repository

```bash
git clone https://github.com/Trustworthy-Engineered-Autonomy-Lab/GroundedGaussiansMonorepo.git
cd GroundedGaussiansMonorepo
```

### 2. Download large files from OneDrive

Download the required datasets, COLMAP reconstruction, trained run checkpoints, and container `.sif` images from the [TEA Lab OneDrive folder](https://uflorida-my.sharepoint.com/:f:/r/personal/iruchkin_ufl_edu/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Firuchkin%5Fufl%5Fedu%2FDocuments%2FTEA%20Lab%20OneDrive%2FGrounded%20Gaussians&share=cgp72ocbwIBjR6jF60mHfCezEgUDniZiXBh64n4g6m5W7ZbeYw) and place or symlink them according to each subfolder's README:

- [colmap/README.md](colmap/README.md)
- [gsplat/README.md](gsplat/README.md)

After downloading `run_51649767_20261116_172405_iphone`, re-link its `images` symlink to your local copy of `11_16_dataset_iphone/images`.

### 3. Configure & run

Copy `cluster.env.example` → `cluster.env` inside `colmap/` and/or `gsplat/` to customize paths, module names, container locations, and hyperparameters without modifying tracked scripts.

```bash
# Stage 1: COLMAP sparse reconstruction
cd colmap && cp cluster.env.example cluster.env && sbatch run_colmap.sbatch

# Stage 2: GroundedGaussians training (defaults match best run)
cd ../gsplat && cp cluster.env.example cluster.env && sbatch run_gsplat.sbatch
```

*(Add `--partition=<name>` to `sbatch` if required on your cluster.)*

---

## Relationship to `GroundedGaussians` (`gsplat` fork)

All modified `gsplat` training code lives in [`nonagaga/GroundedGaussians`](https://github.com/nonagaga/GroundedGaussians) (not vendored here) so its upstream history from `nerfstudio-project/gsplat` stays separate.

- `gsplat/common.sh` automatically fetches the pinned commit `fb4e44f` at job runtime.
- To point at a lab mirror/fork (e.g., under `Trustworthy-Engineered-Autonomy-Lab`) or another commit, override `GSPLAT_REPO_URL` and `GSPLAT_REF` in `gsplat/cluster.env`.

---

## Notes on Auxiliary Folders

- **`tools/`**: standalone shell utilities (`downsample.sh`, `pad_4_dig.sh`, `frame_label.sh`).
- **`predictor/`**: early ResNet-LSTM CTE predictor code (`src/`, `.def`, `.sbatch`). Before running it, note that `src/train.py` (`SEQ=15`) and `src/evaluate.py` (`SEQ=10`) have a sequence-length mismatch and currently use relative paths (`dataset/`, `best_model.pt`) instead of the `/data` and `/workspace` container binds.
