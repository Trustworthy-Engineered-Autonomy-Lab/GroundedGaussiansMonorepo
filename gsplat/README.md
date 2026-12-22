# GroundedGaussians (`gsplat`) Training & Sweeps

Slurm + Apptainer scripts for building the `gsplat` container, running training with `GroundedGaussians`, sweeping hyperparameters, and ranking sweep results.

## Repository Layout

- `gsplat.def` — Apptainer recipe (CUDA 12.8, PyTorch cu128, `gsplat` built from source for arch `8.9;12.0`)
- `build_gsplat.sbatch` — builds `gsplat_fast.sif`
- `common.sh` — shared paths, pinned `GroundedGaussians` repo fetcher, and default CLI parameter builder
- `run_gsplat.sbatch` — single training job (defaults match best run `20261120_210759_iphone_lambda_0.002`)
- `run_gsplat_sweep.sbatch` — Slurm array hyperparameter sweep over `START_STEPS_STR` × `LAMBDAS_STR`
- `eval_sweep.sbatch` — evaluates saved checkpoints for a sweep directory
- `rank_sweep.py` — ranks sweep runs by `spline_l2_err` (reads `cfg.yml` + `stats/val_step*.json`; optional CSV/MD export)
- `cluster.env.example` — template for cluster-specific paths and overrides
- `logs/` — Slurm logs (includes `gsplat-train-52151789.out` from the best run)
- `outputs/` — training outputs (includes `cfg.yml` and `stats/` for the best run; full checkpoints/renders/videos belong on OneDrive)

## Setup

1. Copy `cluster.env.example` to `cluster.env` and set `GSPLAT_DATA_DIR`, `CUDA_MODULE`, etc.
2. Download from the [TEA Lab OneDrive folder](https://uflorida-my.sharepoint.com/:f:/r/personal/iruchkin_ufl_edu/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Firuchkin%5Fufl%5Fedu%2FDocuments%2FTEA%20Lab%20OneDrive%2FGrounded%20Gaussians&share=cgp72ocbwIBjR6jF60mHfCezEgUDniZiXBh64n4g6m5W7ZbeYw) *(TEA Lab members only)* (or build with `sbatch build_gsplat.sbatch`):
   - `gsplat_fast.sif`
   - The COLMAP output folder (e.g. `run_51649767_20261116_172405_iphone`) pointed to by `GSPLAT_DATA_DIR` (or symlinked at `./data`)

## Running

```bash
mkdir -p logs outputs

# Single run (add --partition=<name> if required on your cluster)
sbatch run_gsplat.sbatch

# Hyperparameter sweep (optional %N concurrency throttle)
START_STEPS_STR="5000" LAMBDAS_STR="0.0005 0.001 0.002" ./run_gsplat_sweep.sbatch %4

# Evaluate checkpoints for a sweep
EVAL_STEP=10000 ./eval_sweep.sbatch outputs/sweep_<job_id>

# Rank sweep results
python3 rank_sweep.py outputs/sweep_<job_id> --out-csv summary.csv
```

`common.sh` pins `GroundedGaussians` to commit `fb4e44f` (the exact commit used for `20261120_210759_iphone_lambda_0.002`). Override with `GSPLAT_REF=<branch_or_sha>`.

## Reference Run: `20261120_210759_iphone_lambda_0.002`

- **Config & metrics (in Git):** `outputs/20261120_210759_iphone_lambda_0.002/{cfg.yml,stats/}`
- **Slurm log (in Git):** `logs/gsplat-train-52151789.out`
- **Full artifacts (on OneDrive):** `ckpts/`, `renders/`, `tb/`, `videos/` (~1.1 GB)
- **Validation metrics at step 29999:** PSNR `35.14`, SSIM `0.9713`, LPIPS `0.1420`, Track Dice `0.8497`, Spline L2 err `0.01237` (`44.94 px`), `660,081` Gaussians
