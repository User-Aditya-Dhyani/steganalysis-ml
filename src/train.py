import os
import argparse
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split
from model import TENetV13
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from datetime import datetime

class VStegoDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        data = np.load(path)
        data = torch.from_numpy(data.astype(np.int64))
        return data, label

def get_samples(root_dir):
    samples = []
    for label_dir, label in [("g729a_0", 0), ("g729a_Steg", 1)]:
        folder = os.path.join(root_dir, label_dir)
        if not os.path.isdir(folder): continue
        for fname in os.listdir(folder):
            if fname.endswith(".npy"):
                samples.append((os.path.join(folder, fname), label))
    return samples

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
        probs = torch.sigmoid(output)
        pred = (output > 0.5).float().detach().cpu().numpy()
        y_pred.extend(pred)
        y_true.extend(target.detach().cpu().numpy())

        pbar.set_postfix(loss=running_loss / (len(y_true) / len(target)))

        del data, target, output, loss
        torch.cuda.empty_cache()

    avg_loss = running_loss / len(loader)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    return avg_loss, acc, prec, rec, f1

def evaluate(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device).float()
            output = model(data)
            probs = torch.sigmoid(output)
            preds = (output > 0.5).float().cpu().numpy()
            y_pred.extend(preds)
            y_true.extend(target.cpu().numpy())

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    return acc, prec, rec, f1

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--train-dir", type=str, default="data_preprocessed/train")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training")
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Prepare dataset and split
    samples = get_samples(args.train_dir)
    paths = [s[0] for s in samples]
    labels = [s[1] for s in samples]
    train_idx, val_idx = train_test_split(
        np.arange(len(samples)), stratify=labels, test_size=0.1, random_state=42
    )
    train_set = VStegoDataset([samples[i] for i in train_idx])
    val_set = VStegoDataset([samples[i] for i in val_idx])

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True, persistent_workers=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=4, pin_memory=True, persistent_workers=True)

    # Model setup
    model = TENetV13().to(device)
    if args.resume and os.path.isfile(args.resume):
        print(f"Resuming training from {args.resume}")
        model.load_state_dict(torch.load(args.resume))
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.000001)

    # Save directory setup
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join("runs", f"run_{timestamp}")
    os.makedirs(save_dir, exist_ok=True)
    best_f1 = 0.0
    best_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        loss, acc, prec, rec, f1 = train_one_epoch(model, train_loader, criterion, optimizer, device)
        print(f"Train Loss: {loss:.4f} | Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f}")

        val_acc, val_prec, val_rec, val_f1 = evaluate(model, val_loader, device)
        print(f"Val Acc: {val_acc:.4f} | Prec: {val_prec:.4f} | Rec: {val_rec:.4f} | F1: {val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), os.path.join(save_dir, "best_model_f1.pth"))

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(save_dir, "best_model_acc.pth"))

        if epoch % 3 == 0 or epoch == args.epochs:
            torch.save(model.state_dict(), os.path.join(save_dir, f"model_epoch{epoch}.pth"))

        scheduler.step()

if __name__ == "__main__":
    main()
