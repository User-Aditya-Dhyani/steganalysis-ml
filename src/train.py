# File: src/train.py
import os
import argparse
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from model import TENet
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from datetime import datetime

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

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    y_true, y_pred = [], []

    pbar = tqdm(loader, desc="Training", leave=False)
    for data, target in pbar:
        data, target = data.to(device), target.to(device).float()
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        pred = (output > 0.5).float().detach().cpu().numpy()
        y_pred.extend(pred)
        y_true.extend(target.detach().cpu().numpy())

        pbar.set_postfix(loss=running_loss / (len(y_true) / len(target)))

    avg_loss = running_loss / len(loader)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    return avg_loss, acc, prec, rec, f1

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--train-dir", type=str, default="data_preprocessed/train")
    return parser.parse_args()

def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = VStegoDataset(args.train_dir)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    model = TENet().to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    os.makedirs("runs", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join("runs", f"run_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        loss, acc, prec, rec, f1 = train_one_epoch(model, loader, criterion, optimizer, device)
        print(f"Loss: {loss:.4f} | Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f}")
	
        if epoch % 15 == 0:
            torch.save(model.state_dict(), os.path.join(run_dir, f"model_epoch{epoch}.pth"))

if __name__ == "__main__":
    main()

