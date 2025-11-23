import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

from utils_train import (
    load_checkpoint,
    PROJECT_ROOT,
)
from dataset_vstego import VStegoDataset
from model_fuzconv import FuzConvNet


# ======================================================
# Confusion matrix helper
# ======================================================

def compute_confusion_matrix(true_labels, pred_labels):
    """
    Binary confusion matrix for:
       0 = cover
       1 = stego
    """
    cm = np.zeros((2, 2), dtype=int)

    for t, p in zip(true_labels, pred_labels):
        cm[t, p] += 1

    return cm


def precision_recall_f1(cm):
    """
    For binary (2×2) confusion matrix:
         cm[true][pred]
    """
    # Cover (class 0)
    tp0 = cm[0, 0]
    fp0 = cm[1, 0]
    fn0 = cm[0, 1]

    # Stego (class 1)
    tp1 = cm[1, 1]
    fp1 = cm[0, 1]
    fn1 = cm[1, 0]

    # Avoid division by zero
    def safe_div(a, b):
        return a / b if b > 0 else 0.0

    precision0 = safe_div(tp0, tp0 + fp0)
    recall0 = safe_div(tp0, tp0 + fn0)
    f1_0 = safe_div(2 * precision0 * recall0, precision0 + recall0)

    precision1 = safe_div(tp1, tp1 + fp1)
    recall1 = safe_div(tp1, tp1 + fn1)
    f1_1 = safe_div(2 * precision1 * recall1, precision1 + recall1)

    return {
        "cover": (precision0, recall0, f1_0),
        "stego": (precision1, recall1, f1_1),
    }


# ======================================================
# Main evaluation
# ======================================================

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to checkpoint .pt"
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=64
    )
    ap.add_argument(
        "--num-workers",
        type=int,
        default=4
    )

    args = ap.parse_args()

    # Resolve checkpoint path
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # Load model
    model = FuzConvNet()
    optimizer = torch.optim.Adam(model.parameters())  # dummy
    scaler = torch.cuda.amp.GradScaler()

    last_epoch, _ = load_checkpoint(ckpt_path, model, optimizer, scaler)
    print(f"Loaded checkpoint from epoch {last_epoch}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    # Load test set
    DATA_PREP = PROJECT_ROOT / "data_preprocessed"
    test_root = DATA_PREP / "test"
    ds = VStegoDataset(test_root)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    print(f"Test samples: {len(ds)}")

    true_labels = []
    pred_labels = []

    # Evaluation loop
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", ncols=100):
            x = batch["x"].to(device)
            y = batch["label"].to(device)

            logits = model(x)
            preds = logits.argmax(dim=1)

            true_labels.extend(y.cpu().numpy().tolist())
            pred_labels.extend(preds.cpu().numpy().tolist())

    # Metrics
    true_labels = np.array(true_labels)
    pred_labels = np.array(pred_labels)

    accuracy = (true_labels == pred_labels).mean()
    cm = compute_confusion_matrix(true_labels, pred_labels)
    metrics = precision_recall_f1(cm)

    # Output summary
    print("\n==================== Evaluation Summary ====================")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nConfusion Matrix (rows=true, cols=pred):")
    print("          pred=Cover    pred=Stego")
    print(f"true=Cover      {cm[0,0]:6d}      {cm[0,1]:6d}")
    print(f"true=Stego      {cm[1,0]:6d}      {cm[1,1]:6d}")

    print("\nPer-class metrics:")
    print("Cover:")
    p, r, f1 = metrics["cover"]
    print(f"  Precision: {p:.4f}")
    print(f"  Recall:    {r:.4f}")
    print(f"  F1 score:  {f1:.4f}")

    print("Stego:")
    p, r, f1 = metrics["stego"]
    print(f"  Precision: {p:.4f}")
    print(f"  Recall:    {r:.4f}")
    print(f"  F1 score:  {f1:.4f}")

    print("============================================================\n")


if __name__ == "__main__":
    main()
