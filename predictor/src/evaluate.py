import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from model import ResNetLSTMCTEPredictor
from dataset import build_dataloaders

DATA_ROOT = "dataset"
SEQ = 10
CKPT = "best_model.pt"


def predict(net, ds, device, batch_size=16):
    """Returns (frame_ids, predicted_cte, actual_cte) in ORIGINAL units, ordered by frame."""
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    preds, actuals = [], []
    net.eval()
    with torch.no_grad():
        for x, y in loader:
            p = net(x.to(device)).cpu()
            preds.append(ds.denormalize(p).squeeze(1))
            actuals.append(ds.denormalize(y).squeeze(1))
    ids = ds.bank.frame_ids[np.array(ds.starts) + ds.seq_len - 1]  # frame each prediction refers to
    return ids, torch.cat(preds).numpy(), torch.cat(actuals).numpy()


def metrics(pred, actual):
    err = pred - actual
    mae = np.abs(err).mean()
    rmse = np.sqrt((err ** 2).mean())
    ss_res, ss_tot = (err ** 2).sum(), ((actual - actual.mean()) ** 2).sum()
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return mae, rmse, r2


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader, train_ds = build_dataloaders(
        DATA_ROOT, seq_len=SEQ, num_workers=0, cache_path="frames_224.pt"
    )
    net = ResNetLSTMCTEPredictor(sequence_length=SEQ, pretrained=False).to(device)
    net.load_state_dict(torch.load(CKPT, map_location=device))

    train_ds.augment = False  # no random jitter when evaluating
    splits = {"train": train_ds, "val": val_loader.dataset, "test": test_loader.dataset}
    colors = {"train": "tab:blue", "val": "tab:orange", "test": "tab:green"}

    results = {}
    for name, ds in splits.items():
        if len(ds) == 0:
            continue
        results[name] = predict(net, ds, device)
        mae, rmse, r2 = metrics(results[name][1], results[name][2])
        print(f"{name:>5}: n={len(ds):4d}  MAE={mae:.4f}  RMSE={rmse:.4f}  R2={r2:.3f}")

    # ---------------- plots ----------------
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1])

    # (1) Predicted vs actual over time (frame index), all splits
    ax = fig.add_subplot(gs[0, :])
    for name, (ids, pred, actual) in results.items():
        ax.plot(ids, actual, color="black", lw=1.2, label="actual" if name == "train" else None)
        ax.plot(ids, pred, color=colors[name], lw=1.2, label=f"predicted ({name})")
    ax.set_xlabel("Frame index (of the last frame in each 10-frame window)")
    ax.set_ylabel("CTE")
    ax.set_title("Predicted vs actual CTE over time")
    ax.legend(ncol=4)
    ax.grid(alpha=0.3)

    # (2) Scatter: predicted vs actual (held-out splits only), with y = x
    ax = fig.add_subplot(gs[1, 0])
    held_out = [n for n in ("val", "test") if n in results] or list(results)
    all_vals = np.concatenate([np.r_[results[n][1], results[n][2]] for n in held_out])
    lo, hi = all_vals.min(), all_vals.max()
    for n in held_out:
        ax.scatter(results[n][2], results[n][1], s=14, alpha=0.7, color=colors[n], label=n)
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="perfect")
    ax.set_xlabel("Actual CTE")
    ax.set_ylabel("Predicted CTE")
    ax.set_title("Predicted vs actual (held-out)")
    ax.legend()
    ax.grid(alpha=0.3)

    # (3) Error histogram (held-out splits only)
    ax = fig.add_subplot(gs[1, 1])
    for n in held_out:
        ax.hist(results[n][1] - results[n][2], bins=25, alpha=0.6, color=colors[n], label=n)
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("Error (predicted - actual)")
    ax.set_ylabel("Count")
    ax.set_title("Error distribution (held-out)")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig("cte_predictions.png", dpi=150)
    print("Saved cte_predictions.png")
    plt.show()


if __name__ == "__main__":
    main()