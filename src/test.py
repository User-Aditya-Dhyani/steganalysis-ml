import os
import argparse
import csv
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from datetime import datetime
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt

from model import (
    TENetV13,
    TENetV13_MultiTask,
    TENetV13_MultiTaskPure,
    TENetV13_MoE
)

# ============================================================
# Utility: Save confusion matrix as PNG
# ============================================================
def save_confusion_matrix(cm, labels, save_path):

    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar()

    ticks = range(len(labels))
    plt.xticks(ticks, labels)
    plt.yticks(ticks, labels)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black"
            )

    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


# ============================================================
# Dataset and loader utilities
# ============================================================
class VStegoDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, stego_label, algo_label = self.samples[idx]
        data = np.load(path)
        data = torch.from_numpy(data.astype(np.int64))

        stego_label = torch.tensor(stego_label, dtype=torch.float32)
        algo_label = None if algo_label is None else torch.tensor(algo_label, dtype=torch.long)

        return data, stego_label, algo_label


def get_samples(root_dir):
    samples = []
    label_path = os.path.join(root_dir, "train_label.csv")

    algo_dict = {}
    if os.path.isfile(label_path):
        with open(label_path, "r") as f:
            for row in csv.reader(f):
                base, algo = row[0], row[1].strip()
                algo_dict[base] = 0 if algo == "QIM" else 1

    for dirname, stego_label in [("g729a_0", 0), ("g729a_Steg", 1)]:
        folder = os.path.join(root_dir, dirname)
        if not os.path.isdir(folder):
            continue

        for fname in os.listdir(folder):
            if not fname.endswith(".npy"):
                continue

            base = fname[:-4]
            algo_label = algo_dict.get(base, None) if stego_label == 1 else None
            samples.append((os.path.join(folder, fname), stego_label, algo_label))

    return samples


def collate_with_none(batch):
    data, stego, algo = zip(*batch)
    data = torch.stack(data)
    stego = torch.stack(stego)
    algo = list(algo)
    return data, stego, algo


# ============================================================
# Evaluation (single pass, returns predictions)
# ============================================================
@torch.no_grad()
def evaluate_with_predictions(model, loader, device):

    model.eval()

    true_stego = []
    pred_stego = []

    true_algo = []
    pred_algo = []

    for data, stego_label, algo_label in loader:

        data = data.to(device)
        stego_label = stego_label.to(device)

        output = model(data)

        if isinstance(output, tuple):
            stego_logits, algo_logits = output
        else:
            stego_logits = output
            algo_logits = None

        # ---- stego head ----
        preds = (stego_logits > 0.0).float().cpu().numpy()
        true_stego.extend(stego_label.cpu().numpy())
        pred_stego.extend(preds)

        # ---- algo head ----
        if algo_logits is not None:
            algo_list = [None if a is None else a.item() for a in algo_label]
            mask = [a is not None for a in algo_list]

            if any(mask):
                mask_tensor = torch.tensor(mask, dtype=torch.bool, device=device)
                logits_sel = algo_logits[mask_tensor]
                targets_sel = torch.tensor([a for a in algo_list if a is not None],
                                           dtype=torch.long, device=device)

                preds_algo = logits_sel.argmax(dim=1).cpu().numpy()
                true_algo.extend(targets_sel.cpu().numpy())
                pred_algo.extend(preds_algo)

    return true_stego, pred_stego, true_algo, pred_algo


# ============================================================
# Main tester
# ============================================================
def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", type=str, default="data_preprocessed/test")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--model-type",
                        choices=["tenet", "multitask-pure", "multitask-soft", "moe"],
                        default="tenet")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--use-cuda", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if args.use_cuda and torch.cuda.is_available() else "cpu")

    samples = get_samples(args.test_dir)
    test_set = VStegoDataset(samples)

    loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        collate_fn=collate_with_none
    )

    # ---- Load model ----
    if args.model_type == "tenet":
        model = TENetV13()
    elif args.model_type == "multitask-pure":
        model = TENetV13_MultiTaskPure()
    elif args.model_type == "multitask-soft":
        model = TENetV13_MultiTask()
    elif args.model_type == "moe":
        model = TENetV13_MoE()
    else:
        raise ValueError("Invalid model type")

    model = model.to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)

    # ---- Single evaluation pass ----
    y_true_stego, y_pred_stego, y_true_algo, y_pred_algo = \
        evaluate_with_predictions(model, loader, device)

    # ---- Build save directory next to checkpoint ----
    ckpt_dir = os.path.dirname(args.checkpoint)
    ckpt_name = os.path.splitext(os.path.basename(args.checkpoint))[0]

    out_dir = os.path.join(ckpt_dir, ckpt_name + "_results")
    os.makedirs(out_dir, exist_ok=True)

    # ======================================================
    # Stego metrics
    # ======================================================
    stego_acc = accuracy_score(y_true_stego, y_pred_stego)
    stego_prec = precision_score(y_true_stego, y_pred_stego)
    stego_rec = recall_score(y_true_stego, y_pred_stego)
    stego_f1 = f1_score(y_true_stego, y_pred_stego)

    cm = confusion_matrix(y_true_stego, y_pred_stego)
    save_confusion_matrix(cm, ["Cover", "Stego"], os.path.join(out_dir, "cm_stego.png"))

    np.savetxt(os.path.join(out_dir, "cm_stego.csv"), cm, fmt="%d", delimiter=",")

    with open(os.path.join(out_dir, "classification_report_stego.txt"), "w") as f:
        f.write(classification_report(y_true_stego, y_pred_stego, target_names=["Cover", "Stego"]))

    # ======================================================
    # Algo metrics (if multitask)
    # ======================================================
    if len(y_true_algo) > 0:

        algo_acc = accuracy_score(y_true_algo, y_pred_algo)
        algo_prec = precision_score(y_true_algo, y_pred_algo, average="macro")
        algo_rec = recall_score(y_true_algo, y_pred_algo, average="macro")
        algo_f1 = f1_score(y_true_algo, y_pred_algo, average="macro")

        cm_algo = confusion_matrix(y_true_algo, y_pred_algo)
        save_confusion_matrix(cm_algo, ["QIM", "PMS"], os.path.join(out_dir, "cm_algo.png"))

        np.savetxt(os.path.join(out_dir, "cm_algo.csv"), cm_algo, fmt="%d", delimiter=",")

        with open(os.path.join(out_dir, "classification_report_algo.txt"), "w") as f:
            f.write(classification_report(y_true_algo, y_pred_algo, target_names=["QIM", "PMS"]))

    else:
        algo_acc = algo_prec = algo_rec = algo_f1 = None

    # ======================================================
    # Save JSON summary
    # ======================================================
    summary = {
        "stego": {
            "acc": stego_acc,
            "prec": stego_prec,
            "rec": stego_rec,
            "f1": stego_f1
        },
        "algo": {
            "acc": algo_acc,
            "prec": algo_prec,
            "rec": algo_rec,
            "f1": algo_f1
        },
    }

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=4)

    print("\n=== RESULTS SAVED TO ===")
    print(out_dir)
    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()
