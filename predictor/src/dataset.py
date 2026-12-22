import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ----------------------------------------------------------------------------
# 1. Frame bank: read labels, match files, decode + downscale every image ONCE
# ----------------------------------------------------------------------------
class FrameBank:
    """
    Loads all high-res frames once, resizes them, and keeps them in RAM as uint8.
    (3000 x 3 x 224 x 224 uint8 is only ~450 MB.)

    labels.csv has no header: filename, col2, col3, CTE
    Files are matched by the integer in the filename, so '1.jpg' in the CSV
    matches '0001.jpg' on disk.
    """

    def __init__(self, root, img_size=(224, 224), cte_col=3, num_workers=8, cache_path=None):
        root = Path(root)
        img_dir = root / "images"
        self.img_size = img_size

        df = pd.read_csv(root / "labels.csv", header=None, names=["filename", "c1", "c2", "cte"])
        if cte_col != 3:  # in case the CTE is actually in a different column
            df["cte"] = pd.read_csv(root / "labels.csv", header=None).iloc[:, cte_col]
        df["idx"] = df["filename"].map(lambda f: int(re.findall(r"\d+", Path(f).stem)[0]))

        disk = {int(re.findall(r"\d+", p.stem)[0]): p for p in img_dir.glob("*.jpg")}
        df = df[df["idx"].isin(disk)].sort_values("idx").reset_index(drop=True)
        missing = len(pd.read_csv(root / "labels.csv", header=None)) - len(df)
        if missing:
            print(f"[FrameBank] WARNING: {missing} labelled rows have no image on disk (dropped).")

        self.frame_ids = df["idx"].to_numpy()
        self.cte = torch.tensor(df["cte"].to_numpy(), dtype=torch.float32)
        paths = [disk[i] for i in self.frame_ids]

        if cache_path and Path(cache_path).exists():
            self.frames = torch.load(cache_path)
            print(f"[FrameBank] Loaded cached frames from {cache_path}")
        else:
            with ThreadPoolExecutor(num_workers) as ex:
                imgs = list(ex.map(self._load, paths))
            self.frames = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).contiguous()  # N,3,H,W uint8
            if cache_path:
                torch.save(self.frames, cache_path)
        print(f"[FrameBank] {len(self.frames)} frames, tensor {tuple(self.frames.shape)}")

    def _load(self, path):
        with Image.open(path) as im:
            im.draft("RGB", (self.img_size[1] * 2, self.img_size[0] * 2))  # fast JPEG downscale on decode
            im = im.convert("RGB").resize((self.img_size[1], self.img_size[0]), Image.BILINEAR)
            return np.asarray(im)

    def __len__(self):
        return len(self.frames)


# ----------------------------------------------------------------------------
# 2. Sliding-window sequence dataset
# ----------------------------------------------------------------------------
class CTESequenceDataset(Dataset):
    """
    Each sample = `seq_len` consecutive frames -> CTE of the LAST frame.
    Output shapes: x (S, 3, H, W) float, y (1,) float (normalised).
    """

    def __init__(self, bank, start_range, seq_len=10, stride=1, augment=False,
                 target_mean=0.0, target_std=1.0):
        self.bank, self.seq_len, self.augment = bank, seq_len, augment
        self.t_mean, self.t_std = float(target_mean), float(target_std)

        lo, hi = start_range  # frames [lo, hi) belong to this split
        ids = bank.frame_ids
        self.starts = [
            s for s in range(lo, hi - seq_len + 1, stride)
            if ids[s + seq_len - 1] - ids[s] == seq_len - 1  # no gaps in frame numbering
        ]

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        s = self.starts[i]
        x = self.bank.frames[s:s + self.seq_len].float() / 255.0  # S,3,H,W
        if self.augment:
            x = self._augment(x)
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        y = (self.bank.cte[s + self.seq_len - 1] - self.t_mean) / self.t_std
        return x, y.view(1)

    @staticmethod
    def _augment(x):
        # Same photometric jitter for the whole clip so temporal consistency is kept.
        # NOTE: no flips/rotations by default - they would change the geometry (and the CTE sign).
        b = 1.0 + (torch.rand(1) - 0.5) * 0.4   # brightness 0.8-1.2
        c = 1.0 + (torch.rand(1) - 0.5) * 0.4   # contrast   0.8-1.2
        mean = x.mean()
        x = (x - mean) * c + mean
        x = x * b
        return x.clamp(0, 1)

    def denormalize(self, y):
        return y * self.t_std + self.t_mean


# ----------------------------------------------------------------------------
# 3. Build train/val/test loaders (chronological split, no leakage)
# ----------------------------------------------------------------------------
def build_dataloaders(root, seq_len=10, img_size=(224, 224), batch_size=8,
                      val_frac=0.15, test_frac=0.10, train_stride=1,
                      num_workers=2, cache_path=None):
    bank = FrameBank(root, img_size=img_size, cache_path=cache_path)
    n = len(bank)

    # Contiguous blocks. A gap of (seq_len-1) frames between splits stops any
    # window from sharing frames across train/val/test.
    n_test, n_val = int(n * test_frac), int(n * val_frac)
    gap = seq_len - 1
    train_end = n - n_val - n_test - gap
    val_start, val_end = train_end + gap, n - n_test - gap
    test_start = val_end + gap

    # Target normalisation computed on TRAIN frames only
    t = bank.cte[:train_end]
    mean, std = t.mean().item(), t.std().item()
    print(f"[Data] CTE train mean={mean:.4f} std={std:.4f}")

    kw = dict(seq_len=seq_len, target_mean=mean, target_std=std)
    train_ds = CTESequenceDataset(bank, (0, train_end), stride=train_stride, augment=True, **kw)
    val_ds = CTESequenceDataset(bank, (val_start, val_end), **kw)
    test_ds = CTESequenceDataset(bank, (test_start, n), **kw)
    print(f"[Data] windows -> train {len(train_ds)}, val {len(val_ds)}, test {len(test_ds)}")

    loader = lambda ds, shuffle: DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        pin_memory=torch.cuda.is_available(), drop_last=shuffle,
    )
    return loader(train_ds, True), loader(val_ds, False), loader(test_ds, False), train_ds