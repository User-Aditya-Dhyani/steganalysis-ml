import os
import argparse
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split
from model import TENetV13, TENetV13_MultiTask, TENetV13_MultiTaskPure, TENetV13_MoE
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import csv
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from datetime import datetime

class VStegoDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, stego_label, algo_label = self.samples[idx]
        data = np.load(path)
        stego_label = torch.tensor(stego_label, dtype=torch.float32)
        algo_label = None if algo_label is None else torch.tensor(algo_label, dtype=torch.long)
        data = torch.from_numpy(data.astype(np.int64))
        return data, stego_label, algo_label

def get_samples(root_dir):
    samples = []

    # Load algorithm labels from CSV
    label_path = os.path.join(root_dir, "train_label.csv")
    algo_dict = {}  # base filename → algo id

    if os.path.isfile(label_path):
        with open(label_path, "r") as f:
            reader = csv.reader(f)
            for row in reader:
                base, algo = row[0], row[1].strip()
                if algo == "QIM":
                    algo_dict[base] = 0
                elif algo == "PMS":
                    algo_dict[base] = 1

    # Add COVER and STEGO samples
    for label_dir, stego_label in [("g729a_0", 0), ("g729a_Steg", 1)]:
        folder = os.path.join(root_dir, label_dir)
        if not os.path.isdir(folder):
            continue

        for fname in os.listdir(folder):
            if not fname.endswith(".npy"):
                continue

            base = os.path.splitext(fname)[0]
            algo_label = algo_dict.get(base, None) if stego_label == 1 else None

            samples.append((
                os.path.join(folder, fname),   # correct path
                stego_label,                   # 0 or 1
                algo_label                     # None for cover
            ))

    return samples

def collate_with_none(batch):
    data, stego, algo = zip(*batch)

    # Stack data (B, T, 15)
    data = torch.stack(data, dim=0)

    # Stack stego labels (B,)
    stego = torch.stack(stego, dim=0)

    # Keep algo labels as a *list*, do NOT stack (because contains None)
    # algo is already a tuple, convert to list
    algo = list(algo)

    return data, stego, algo

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    y_true, y_pred = [], []

    pbar = tqdm(loader, desc="Training", leave=False)
    for data, target, algo_label in pbar:
        data, target = data.to(device), target.to(device).float()
        optimizer.zero_grad()
        output = model(data)
        if isinstance(output, tuple):
            output = output[0]
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        probs = torch.sigmoid(output)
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

def train_one_epoch_multitask_pure(model, loader, ce_stego, ce_algo, optimizer, device, lambda_algo):

    model.train()
    running_loss = 0.0
    y_true, y_pred = [], []

    pbar = tqdm(loader, desc="Training", leave=False)
    for data, stego_label, algo_label in pbar:

        data = data.to(device)
        stego_label = stego_label.to(device)

        # algo_label_list (list of None or tensor)
        algo_list = []
        for a in algo_label:
            algo_list.append(None if a is None else a.item())

        optimizer.zero_grad()
        stego_logits, algo_logits = model(data)

        loss_stego = ce_stego(stego_logits, stego_label)

        # Build mask for stego + algorithm label present
        mask = torch.tensor([a is not None for a in algo_list], device=device)

        if mask.any():
            algo_targets = torch.tensor([a for a in algo_list if a is not None], device=device, dtype=torch.long)
            loss_algo = ce_algo(algo_logits[mask], algo_targets)
        else:
            loss_algo = 0.0

        loss = loss_stego + lambda_algo * loss_algo
        loss.backward()
        optimizer.step()

        running_loss += loss_stego.item()

        pred = (stego_logits > 0).float().cpu().numpy()
        y_pred.extend(pred)
        y_true.extend(stego_label.cpu().numpy())

        pbar.set_postfix(loss=running_loss / len(y_true))

    avg_loss = running_loss / len(loader)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    return avg_loss, acc, prec, rec, f1

def train_one_epoch_multitask_soft(model, loader, ce_stego, ce_algo, optimizer, device, lambda_algo):

    model.train()
    running_loss = 0.0
    y_true, y_pred = [], []

    pbar = tqdm(loader, desc="Training", leave=False)
    for data, stego_label, algo_label in pbar:

        data = data.to(device)
        stego_label = stego_label.to(device)

        # Extract algo_list of Python ints / None
        algo_list = []
        for a in algo_label:
            algo_list.append(None if a is None else a.item())

        optimizer.zero_grad()
        stego_logits, algo_logits = model(data)

        # Main loss
        loss_stego = ce_stego(stego_logits, stego_label)

        # Mask for stego samples with algo label
        mask = torch.tensor([a is not None for a in algo_list], device=device)

        if mask.any():
            algo_targets = torch.tensor(
                [a for a in algo_list if a is not None],
                device=device,
                dtype=torch.long
            )
            loss_algo = ce_algo(algo_logits[mask], algo_targets)
        else:
            loss_algo = 0.0

        loss = loss_stego + lambda_algo * loss_algo
        loss.backward()
        optimizer.step()

        running_loss += loss_stego.item()

        pred = (stego_logits > 0).float().cpu().numpy()
        y_pred.extend(pred)
        y_true.extend(stego_label.cpu().numpy())

        pbar.set_postfix(loss=running_loss / len(y_true))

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
        for data, target, algo_label in loader:
            data, target = data.to(device), target.to(device).float()
            output = model(data)
            if isinstance(output, tuple):
                output = output[0]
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
    parser.add_argument("--model-type", type=str,
                        default="tenet",
                        choices=["tenet", "multitask-pure", "multitask-soft", "moe"])
    parser.add_argument("--lambda-algo", type=float, default=0.2)
    parser.add_argument("--only-qim", action="store_true", help="Train and validate only on QIM stego samples, with balanced cover samples")
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Prepare dataset and split
    samples = get_samples(args.train_dir)
    if args.only_qim:
        print("Using ONLY QIM samples with balanced cover")
        qim_stego = [s for s in samples if s[1] == 1 and s[2] == 0]   # stego_label==1 and algo_label==0 (QIM)
        cover = [s for s in samples if s[1] == 0]                     # all covers

        # balance dataset: number of cover == number of QIM stego
        n = len(qim_stego)
        if n == 0:
            raise ValueError("No QIM samples found in dataset.")

        # reduce cover samples to match
        cover = cover[:n]

        # final balanced dataset
        samples = qim_stego + cover
        print(f"Selected {len(qim_stego)} QIM stego + {len(cover)} cover (balanced)")
    paths = [s[0] for s in samples]
    labels = [s[1] for s in samples]
    train_idx, val_idx = train_test_split(
        np.arange(len(samples)), stratify=labels, test_size=0.1, random_state=42
    )
    train_set = VStegoDataset([samples[i] for i in train_idx])
    val_set = VStegoDataset([samples[i] for i in val_idx])

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True, persistent_workers=True, drop_last=True, collate_fn=collate_with_none)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=4, pin_memory=True, persistent_workers=True, collate_fn=collate_with_none)

    # Model setup
    if args.model_type == "tenet":
        model = TENetV13().to(device)
        multitask = False
    
    elif args.model_type == "multitask-pure":
        model = TENetV13_MultiTaskPure().to(device)
        multitask = True

    elif args.model_type == "multitask-soft":
        model = TENetV13_MultiTask().to(device)
        multitask = True
    
    elif args.model_type == "moe":
        model = TENetV13_MoE().to(device)
        multitask = False
        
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
    ce_stego = nn.BCEWithLogitsLoss()
    ce_algo = nn.CrossEntropyLoss()
    best_f1 = 0.0
    best_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        if args.model_type == "tenet":
            loss, acc, prec, rec, f1 = train_one_epoch(model, train_loader, criterion, optimizer, device)
        
        elif args.model_type == "multitask-pure":
            loss, acc, prec, rec, f1 = train_one_epoch_multitask_pure(
                model, train_loader, ce_stego, ce_algo, optimizer, device, args.lambda_algo
            )

        elif args.model_type == "multitask-soft":
            loss, acc, prec, rec, f1 = train_one_epoch_multitask_soft(
                model, train_loader, ce_stego, ce_algo, optimizer, device, args.lambda_algo
            )
        
        elif args.model_type == "moe":
            loss, acc, prec, rec, f1 = train_one_epoch(
                model, train_loader, criterion, optimizer, device
            )


        print(f"Train Loss: {loss:.4f} | Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f}")

        val_acc, val_prec, val_rec, val_f1 = evaluate(model, val_loader, device)
        print(f"Val Acc: {val_acc:.4f} | Prec: {val_prec:.4f} | Rec: {val_rec:.4f} | F1: {val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), os.path.join(save_dir, "best_model_f1.pth"))
            print("changed best_model_f1")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(save_dir, "best_model_acc.pth"))
            print("changed best_model_acc")

        if epoch % 2 == 0 or epoch == args.epochs:
            torch.save(model.state_dict(), os.path.join(save_dir, f"model_epoch{epoch}.pth"))

        scheduler.step()

if __name__ == "__main__":
    main()
