# train.py

import argparse
import os
import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from dataset_vstego import VStegoDataset
from model_fuzconv import FuzConvNet
from utils_train import load_config, make_run_dir, save_checkpoint, load_checkpoint

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=None, help="Path to JSON config")
    ap.add_argument("--exp-name", type=str, default=None, help="Name for this run")
    ap.add_argument("--resume", type=str, default=None, help="Checkpoint to resume from")

    # Overrides
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--amp", type=str, default=None, choices=["true", "false"])

    return ap.parse_args()


def main():
    args = parse_args()

    overrides = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "amp": (args.amp.lower() == "true") if args.amp is not None else None,
    }
    cfg = load_config(args.config, overrides)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Datasets & loaders
    train_ds = VStegoDataset(cfg["train_root"])
    train_dl = DataLoader(
        train_ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["num_workers"],
        pin_memory=True,
    )

    # Model
    if cfg["model"] != "FuzConvNet":
        raise ValueError(f"Unknown model {cfg['model']} (only FuzConvNet implemented)")

    model = FuzConvNet().to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    scaler = GradScaler(enabled=bool(cfg["amp"]))

    start_epoch = 0
    run_dir = None

    if args.resume:
        # resume: we don't create a new run dir, use the existing one
        ckpt_epoch, ckpt_cfg = load_checkpoint(args.resume, model, optimizer, scaler)
        start_epoch = ckpt_epoch + 1
        print(f"Resuming from epoch {ckpt_epoch}, next epoch = {start_epoch}")
        # use checkpoint config unless you really want overrides
        for k, v in ckpt_cfg.items():
            cfg.setdefault(k, v)
        run_dir = os.path.dirname(args.resume)
    else:
        # new run
        run_dir = make_run_dir(cfg, args.exp_name)
        print("New run dir:", run_dir)

    num_epochs = cfg["epochs"]
    print("Config:", cfg)

    for epoch in range(start_epoch, num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_dl, desc=f"Epoch {epoch}/{num_epochs-1}")
        for x, y in pbar:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            if cfg["amp"]:
                with autocast():
                    logits = model(x)
                    loss = torch.nn.functional.cross_entropy(logits, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(x)
                loss = torch.nn.functional.cross_entropy(logits, y)
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * x.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += x.size(0)

            pbar.set_postfix(
                loss=running_loss / total if total > 0 else 0.0,
                acc=correct / total if total > 0 else 0.0
            )

        epoch_loss = running_loss / total
        epoch_acc = correct / total
        print(f"[Epoch {epoch}] loss={epoch_loss:.4f}, acc={epoch_acc:.4f}")

        ckpt_path = save_checkpoint(run_dir, epoch, model, optimizer, scaler, cfg)
        print(f"Saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
