import argparse
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils_train import (
    load_config,
    override_config,
    make_run_dir,
    save_checkpoint,
    load_checkpoint,
    log_line,
    log_metrics_csv,
    PROJECT_ROOT,
)

# relative imports
from dataset_vstego import VStegoDataset
from model_fuzconv import FuzConvNet


# =====================================================================
# Training function
# =====================================================================

def train_loop(
    model,
    optimizer,
    scaler,
    device,
    train_loader,
    run_dir,
    start_epoch,
    total_epochs,
    config,
):
    """
    Full training engine with pretty progress display and epoch summaries.
    """

    model.train()

    for epoch in range(start_epoch, total_epochs + 1):
        epoch_start = time.time()

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{total_epochs}",
            ncols=100,
            leave=False,
        )

        running_loss = 0.0
        num_correct = 0
        num_total = 0

        for batch_idx, batch in enumerate(progress):
            x = batch["x"].to(device)
            y = batch["label"].to(device)

            optimizer.zero_grad()

            # AMP training
            with torch.cuda.amp.autocast(enabled=config.get("amp", True)):
                logits = model(x)
                loss = torch.nn.functional.cross_entropy(logits, y)

            # Update metrics
            running_loss += loss.item()
            preds = logits.argmax(dim=1)
            num_correct += (preds == y).sum().item()
            num_total += y.size(0)

            # Backward with AMP
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # Update tqdm
            avg_loss = running_loss / (batch_idx + 1)
            acc = num_correct / num_total
            progress.set_postfix({"loss": f"{avg_loss:.4f}", "acc": f"{acc:.4f}"})

        # End of epoch
        epoch_time = time.time() - epoch_start
        avg_loss = running_loss / len(train_loader)
        acc = num_correct / num_total

        # Log summary
        log_line(run_dir, f"Epoch {epoch}: loss={avg_loss:.4f}, acc={acc:.4f}, time={epoch_time:.1f}s")
        log_metrics_csv(
            run_dir,
            {
                "epoch": epoch,
                "loss": f"{avg_loss:.4f}",
                "accuracy": f"{acc:.4f}",
                "time": f"{epoch_time:.2f}",
            },
        )

        # Print nice summary block
        print("")
        print("=" * 50)
        print(f"Epoch {epoch}/{total_epochs}")
        print(f"  Loss:      {avg_loss:.4f}")
        print(f"  Accuracy:  {acc:.4f}")
        print(f"  Duration:  {epoch_time:.1f}s")
        print("=" * 50)
        print("")

        # Save checkpoint
        state = {"epoch": epoch}
        ckpt_path = save_checkpoint(run_dir, epoch, model, optimizer, scaler, state)
        print(f"Saved checkpoint: {ckpt_path}")


# =====================================================================
# Build model by name
# =====================================================================

def build_model(name: str):
    if name == "FuzConvNet":
        return FuzConvNet()
    else:
        raise ValueError(f"Unknown model: {name}")


# =====================================================================
# Main
# =====================================================================

def main():
    ap = argparse.ArgumentParser()

    # Config source
    ap.add_argument("--config", type=str, default=None, help="Path to a config .json")
    ap.add_argument("--exp-name", type=str, default=None, help="Name of the experiment folder")
    ap.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")

    # CLI overrides (merged with config file)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--amp", type=bool, default=None)

    args = ap.parse_args()

    # Load config
    config = load_config(args.config)
    cli_override_dict = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "num_workers": args.num_workers,
        "amp": args.amp,
    }
    config = override_config(config, cli_override_dict)

    # Defaults if missing
    config.setdefault("epochs", 10)
    config.setdefault("batch_size", 32)
    config.setdefault("learning_rate", 1e-3)
    config.setdefault("num_workers", 4)
    config.setdefault("model", "FuzConvNet")

    print("Final config:")
    for k, v in config.items():
        print(f"  {k}: {v}")

    # Make/log run folder
    if args.resume:
        print(f"Resuming from {args.resume}")
        run_dir = Path(args.resume).resolve().parents[1]
    else:
        run_dir = make_run_dir(config, args.exp_name)

    print(f"Run dir: {run_dir}")

    # Load dataset
    DATA_PREP = PROJECT_ROOT / "data_preprocessed"
    train_root = DATA_PREP / "train"

    train_ds = VStegoDataset(train_root)
    train_loader = DataLoader(
        train_ds,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["num_workers"],
        pin_memory=True,
        persistent_workers=True if config["num_workers"] > 0 else False,
    )

    # Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config["model"]).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    scaler = torch.cuda.amp.GradScaler(enabled=config["amp"])

    # Resume?
    start_epoch = 1
    if args.resume:
        last_epoch, train_state = load_checkpoint(args.resume, model, optimizer, scaler)
        start_epoch = last_epoch + 1
        print(f"Resumed from epoch {last_epoch}")

    # Train
    train_loop(
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        device=device,
        train_loader=train_loader,
        run_dir=run_dir,
        start_epoch=start_epoch,
        total_epochs=config["epochs"],
        config=config,
    )

    print("Training complete.")


if __name__ == "__main__":
    main()
