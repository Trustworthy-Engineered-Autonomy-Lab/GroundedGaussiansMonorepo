# GroundedGaussians Monorepo

End-to-end research pipeline for **COLMAP** sparse reconstruction, **GroundedGaussians (`gsplat`)** training & hyperparameter sweeps, and auxiliary frame/predictor utilities.

- **GitHub (this repo):** scripts, container recipes, configs, documentation, and lightweight logs/metrics for the best run (`20261120_210759_iphone_lambda_0.002`).
- **Training code fork (`GroundedGaussians`):** kept as a separate repository at [`nonagaga/GroundedGaussians`](https://github.com/nonagaga/GroundedGaussians) and pinned to commit `fb4e44f` in [gsplat/common.sh](gsplat/common.sh).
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

## Best Run Reference: `20261120_210759_iphone_lambda_0.002`

| Component | Tracked in Git | Stored on OneDrive (TEA Lab) |
|---|---|---|
| **`colmap/`** | `colmap/logs/colmap-sparse-51649767.out` | `run_51649767_20261116_172405_iphone/` (1.1 GB), `11_16_dataset_iphone/images/` (822 frames), `colmap.sif` (3.2 GB) |
| **`gsplat/`** | `gsplat/logs/gsplat-train-52151789.out`, `gsplat/outputs/20261120_210759_iphone_lambda_0.002/{cfg.yml,stats/}` | `20261120_210759_iphone_lambda_0.002/{ckpts,renders,tb,videos}/` (~1.1 GB), `gsplat_fast.sif` (9.4 GB) |

**Validation metrics (`val_step29999.json`):** PSNR `35.14`, SSIM `0.9713`, LPIPS `0.1420`, Track Dice `0.8497`, Spline L2 Err `0.01237` (`44.94 px`), `660,081` Gaussians.

---

## Quickstart

### 1. Clone the repository

```bash
git clone https://github.com/Trustworthy-Engineered-Autonomy-Lab/GroundedGaussiansMonorepo.git
cd GroundedGaussiansMonorepo
```

### 2. Download large files from OneDrive

Download the required datasets, COLMAP reconstruction, and container `.sif` images from the [TEA Lab OneDrive folder](https://uflorida-my.sharepoint.com/:f:/r/personal/iruchkin_ufl_edu/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Firuchkin%5Fufl%5Fedu%2FDocuments%2FTEA%20Lab%20OneDrive%2FGrounded%20Gaussians&share=cgp72ocbwIBjR6jF60mHfCezEgUDniZiXBh64n4g6m5W7ZbeYw) and place or symlink them according to each subfolder's README:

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
