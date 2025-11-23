# dataset_vstego.py

import os
import glob
import torch
from torch.utils.data import Dataset

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class VStegoDataset(Dataset):
    def __init__(self, root):
        root = Path(root)
        cover = sorted((root / "cover").glob("*.pt"))
        stego = sorted((root / "stego").glob("*.pt"))

        self.files = cover + stego

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        sample = torch.load(self.files[idx])
        return sample["x"], sample["label"]
