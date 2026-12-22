#!/usr/bin/env python3
"""Rank gsplat hyperparameter sweep runs by spline L2 error."""

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Optional, Tuple

try:
    import yaml  # type: ignore
except ImportError:
    yaml = None

DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parent / "outputs"
DIR_PATTERN = re.compile(r"start(\d+)_lambda([0-9.eE+-]+)")


def parse_params_from_cfg(cfg_path: Path) -> Tuple[Optional[int], Optional[float]]:
    if not cfg_path.is_file():
        return None, None
    text = cfg_path.read_text()
    start_step = None
    lmbda = None
    if yaml is not None:
        try:
            data = yaml.load(text, Loader=yaml.BaseLoader)
            if isinstance(data, dict):
                if "spline_start_step" in data:
                    start_step = int(data["spline_start_step"])
                if "spline_lambda" in data:
                    lmbda = float(data["spline_lambda"])
            return start_step, lmbda
        except Exception:
            pass
    m_step = re.search(r"^spline_start_step:\s*(\d+)", text, re.MULTILINE)
    m_lmb = re.search(r"^spline_lambda:\s*([0-9.eE+-]+)", text, re.MULTILINE)
    if m_step:
        start_step = int(m_step.group(1))
    if m_lmb:
        lmbda = float(m_lmb.group(1))
    return start_step, lmbda


def resolve_sweep_dir(sweep_dir: Optional[str]) -> Optional[Path]:
    if sweep_dir:
        return Path(sweep_dir)
    if DEFAULT_OUTPUT_ROOT.is_dir():
        candidates = sorted(p for p in DEFAULT_OUTPUT_ROOT.glob("sweep_*") if p.is_dir())
        if candidates:
            return candidates[-1]
    return None


def detect_step(sweep_path: Path, dirs: list[Path]) -> int:
    steps = set()
    for d in dirs:
        stats_dir = d / "stats"
        if not stats_dir.is_dir():
            continue
        for f in stats_dir.glob("val_step*.json"):
            m = re.match(r"val_step(\d+)\.json$", f.name)
            if m:
                steps.add(int(m.group(1)))
    return max(steps) if steps else 9999


def rank_sweep(sweep_dir: Optional[str] = None, step: Optional[int] = None,
               out_csv: Optional[str] = None, out_md: Optional[str] = None) -> None:
    sweep_path = resolve_sweep_dir(sweep_dir)
    if sweep_path is None:
        print(f"No sweep directories found under {DEFAULT_OUTPUT_ROOT}.")
        return
    if not sweep_path.is_dir():
        print(f"Directory not found: {sweep_path}")
        return

    dirs = sorted(p for p in sweep_path.iterdir() if p.is_dir())
    if step is None:
        step = detect_step(sweep_path, dirs)

    val_filename = f"val_step{step}.json"
    print("\n=======================================================")
    print(f"Ranking results for: {sweep_path}")
    print(f"Evaluation step    : {step} ({val_filename})")
    print("=======================================================\n")

    rows = []
    for d in dirs:
        start_step, lmbda = parse_params_from_cfg(d / "cfg.yml")
        if start_step is None or lmbda is None:
            m = DIR_PATTERN.search(d.name)
            if m:
                if start_step is None:
                    start_step = int(m.group(1))
                if lmbda is None:
                    lmbda = float(m.group(2))

        val_file = d / "stats" / val_filename
        if val_file.is_file():
            with open(val_file) as fp:
                data = json.load(fp)
            rows.append({
                "config": d.name,
                "start_step": start_step,
                "lambda": lmbda,
                "spline_l2_err": data.get("spline_l2_err", float("inf")),
                "spline_l2_err_px": data.get("spline_l2_err_px", float("inf")),
                "psnr": data.get("psnr"),
                "ssim": data.get("ssim"),
                "track_dice": data.get("track_dice"),
                "status": "Completed",
            })
        else:
            has_ckpt = (d / "ckpts" / f"ckpt_{step}_rank0.pt").is_file()
            status = "Ckpt exists (needs eval)" if has_ckpt else "In progress / Pending"
            rows.append({
                "config": d.name,
                "start_step": start_step,
                "lambda": lmbda,
                "spline_l2_err": float("inf"),
                "spline_l2_err_px": float("inf"),
                "psnr": None,
                "ssim": None,
                "track_dice": None,
                "status": status,
            })

    rows.sort(key=lambda x: x["spline_l2_err"])

    lines = [
        "| Rank | Configuration | Start Step | Lambda | Spline L2 Err | Spline Err (px) | PSNR | SSIM | Track Dice | Status |",
        "|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for i, r in enumerate(rows, 1):
        s_err = f"{r['spline_l2_err']:.5f}" if r["spline_l2_err"] != float("inf") else "N/A"
        s_err_px = f"{r['spline_l2_err_px']:.2f} px" if r["spline_l2_err_px"] != float("inf") else "N/A"
        psnr_str = f"{r['psnr']:.2f}" if r["psnr"] is not None else "N/A"
        ssim_str = f"{r['ssim']:.4f}" if r["ssim"] is not None else "N/A"
        dice_str = f"{r['track_dice']:.4f}" if r["track_dice"] is not None else "N/A"
        lines.append(
            f"| {i} | `{r['config']}` | {r['start_step']} | {r['lambda']} | "
            f"**{s_err}** | {s_err_px} | {psnr_str} | {ssim_str} | {dice_str} | {r['status']} |"
        )

    table = "\n".join(lines)
    print(table)

    if out_md:
        Path(out_md).write_text(table + "\n")
        print(f"\nWrote Markdown summary to {out_md}")

    if out_csv:
        fieldnames = [
            "rank", "config", "start_step", "lambda", "spline_l2_err",
            "spline_l2_err_px", "psnr", "ssim", "track_dice", "status",
        ]
        with open(out_csv, "w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=fieldnames)
            writer.writeheader()
            for i, r in enumerate(rows, 1):
                writer.writerow({"rank": i, **r})
        print(f"Wrote CSV summary to {out_csv}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sweep_dir", nargs="?", default=None,
                    help="Path to sweep_* directory (defaults to latest under outputs/)")
    ap.add_argument("step", nargs="?", type=int, default=None,
                    help="Evaluation step number (defaults to highest available val_step*.json)")
    ap.add_argument("--out-csv", help="Optional path to write CSV summary")
    ap.add_argument("--out-md", help="Optional path to write Markdown table")
    args = ap.parse_args()
    rank_sweep(args.sweep_dir, args.step, args.out_csv, args.out_md)


if __name__ == "__main__":
    main()
