# eval.py

import argparse
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset_vstego import VStegoDataset
from model_fuzconv import FuzConvNet
from utils_train import load_checkpoint


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint_epoch_X.pt")
    ap.add_argument("--test-root", type=str, default=r"D:\ML\steg\data_preprocessed\test")
    return ap.parse_args()


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    ds = VStegoDataset(args.test_root)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    model = FuzConvNet().to(device)
    start_epoch, cfg = load_checkpoint(args.checkpoint, model)
    print(f"Loaded checkpoint from epoch {start_epoch}, cfg: {cfg}")

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in tqdm(dl, desc="Eval"):
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)

    print(f"TEST ACCURACY: {correct/total:.4f}")


if __name__ == "__main__":
    main()
