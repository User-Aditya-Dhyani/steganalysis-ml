import os
import json
import argparse
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from model import TENet
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

class VStegoDataset(Dataset):
    def __init__(self, root_dir):
        self.samples = []
        for label_dir, label in [("g729a_0", 0), ("g729a_Steg", 1)]:
            folder = os.path.join(root_dir, label_dir)
            if not os.path.isdir(folder): continue
            for fname in os.listdir(folder):
                if fname.endswith(".npy"):
                    self.samples.append((os.path.join(folder, fname), label))
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        data = np.load(path)
        data = torch.from_numpy(data.astype(np.int64))
        return data, label

def evaluate(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for data, target in loader:
            data = data.to(device)
            output = model(data)
            preds = (output > 0.5).float().cpu().numpy()
            y_pred.extend(preds)
            y_true.extend(target.numpy())

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    return acc, prec, rec, f1

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", type=str, default="data_preprocessed/test")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--model-path", type=str, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = VStegoDataset(args.test_dir)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    model = TENet().to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))

    acc, prec, rec, f1 = evaluate(model, loader, device)
    print(f"Test Accuracy: {acc:.4f}\nPrecision: {prec:.4f}\nRecall: {rec:.4f}\nF1 Score: {f1:.4f}")

    model_path = os.path.normpath(args.model_path)
    run_folder = os.path.basename(os.path.dirname(model_path))
    epoch_num = int(os.path.splitext(os.path.basename(model_path))[0].split("epoch")[-1])

    log_dir = "eval_logs"
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{run_folder}.json")

    if os.path.exists(log_path):
        with open(log_path, "r") as f:
            results = json.load(f)
    else:
        results = {}

    results[str(epoch_num)] = {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4)
    }

    with open(log_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Metrics for epoch {epoch_num} saved to {log_path}")

if __name__ == "__main__":
    main()
