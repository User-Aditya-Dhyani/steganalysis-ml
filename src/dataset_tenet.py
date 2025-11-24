# src/dataset_tenet.py

from pathlib import Path
from torch.utils.data import Dataset
import torch

class TenetVStegoDataset(Dataset):
    def __init__(self, root):
        root = Path(root)
        cover = sorted((root / "cover").glob("*.pt"))
        stego = sorted((root / "stego").glob("*.pt"))
        self.files = cover + stego

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        sample = torch.load(self.files[idx])
        # normalize key names for train.py
        return {
            "x": sample["codewords"].long(),  # [T,15]
            "label": sample["label"].long(),
            "filename": sample.get("filename", ""),
        }
