# dataset_vstego.py

import os
import glob
import torch
from torch.utils.data import Dataset
from pathlib import Path


class VStegoDataset(Dataset):
    def __init__(self, root):
        root = Path(root)
        cover = sorted((root / "cover").glob("*.pt"))
        stego = sorted((root / "stego").glob("*.pt"))

        self.files = cover + stego

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = torch.load(self.files[idx])
        # ALWAYS return the dictionary format expected by train/eval
        return {
            "x": data["x"],              # Tensor [5,100,80]
            "label": data["label"],      # 0 or 1
            "filename": data.get("filename", "")
        }
