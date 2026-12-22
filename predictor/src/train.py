import torch
import torch.nn as nn

from model import ResNetLSTMCTEPredictor
from dataset import build_dataloaders

DATA_ROOT = "dataset"      # folder containing images/ and labels.csv
SEQ = 15
EPOCHS = 40
PATIENCE = 8               # early-stop after this many epochs without val improvement
LR = 1e-4
CKPT = "best_model.pt"


def evaluate(net, loader, ds, device):
    """Mean absolute error in the ORIGINAL CTE units."""
    net.eval()
    errs = []
    with torch.no_grad():
        for x, y in loader:
            pred = net(x.to(device)).cpu()
            errs.append((ds.denormalize(pred) - ds.denormalize(y)).abs())
    return torch.cat(errs).mean().item()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # num_workers=0: frames already live in RAM, so worker processes add little
    # and (on Windows/macOS) would each get a copy of the whole frame tensor.
    train_loader, val_loader, test_loader, train_ds = build_dataloaders(
        DATA_ROOT, seq_len=SEQ, batch_size=8, num_workers=0, cache_path="frames_224.pt",
        # test_frac=0.0,  # uncomment if you have a separate held-out test set
    )

    net = ResNetLSTMCTEPredictor(sequence_length=SEQ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = nn.SmoothL1Loss()

    best_mae, bad_epochs = float("inf"), 0
    for epoch in range(EPOCHS):
        net.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(net(x), y)
            loss.backward()
            opt.step()
            running += loss.item()
        sched.step()

        val_mae = evaluate(net, val_loader, train_ds, device)
        print(f"epoch {epoch:02d}  train loss {running / len(train_loader):.4f}  val MAE {val_mae:.4f}")

        if val_mae < best_mae:
            best_mae, bad_epochs = val_mae, 0
            torch.save(net.state_dict(), CKPT)
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print("Early stopping.")
                break

    # Final test score using the best checkpoint
    net.load_state_dict(torch.load(CKPT, map_location=device))
    if len(test_loader.dataset) > 0:
        print(f"Test MAE (best checkpoint): {evaluate(net, test_loader, train_ds, device):.4f}")


if __name__ == "__main__":
    main()