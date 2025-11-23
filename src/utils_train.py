import json
import time
from pathlib import Path
import torch

# ======================================================
# Paths (relative to the project root)
# ======================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_ROOT = PROJECT_ROOT / "runs"
CONFIGS_ROOT = PROJECT_ROOT / "configs"

RUNS_ROOT.mkdir(exist_ok=True)
CONFIGS_ROOT.mkdir(exist_ok=True)


# ======================================================
# Helper: load config JSON
# ======================================================

def load_config(config_path: str = None) -> dict:
    """
    Load .json config file from configs/ directory.
    """
    cfg = {}

    if config_path is None:
        return cfg

    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = CONFIGS_ROOT / config_path

    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    return cfg


# ======================================================
# Helper: merge CLI overrides into config dictionary
# ======================================================

def override_config(cfg: dict, cli_args: dict) -> dict:
    """
    If the CLI provided --epochs, --batch-size etc,
    override the JSON config values.
    """
    final = cfg.copy()
    for k, v in cli_args.items():
        if v is None:
            continue
        final[k] = v
    return final


# ======================================================
# Helper: format timestamp for run folder name
# ======================================================

def timestamp():
    """
    Example: 2025-11-24_18-03
    """
    return time.strftime("%Y-%m-%d_%H-%M")


# ======================================================
# Create run directory
# ======================================================

def make_run_dir(config: dict, exp_name: str = None) -> Path:
    """
    Create a clean run folder inside /runs/.
    Naming rules (Option D):
        - If --exp-name is provided → use it.
        - Otherwise → model_YYYY-mm-dd_HH-MM
    """
    model_name = config.get("model", "model")

    if exp_name:
        run_dir = RUNS_ROOT / exp_name
    else:
        run_dir = RUNS_ROOT / f"{model_name}_{timestamp()}"

    run_dir.mkdir(parents=True, exist_ok=True)

    # Save final resolved config
    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

    (run_dir / "checkpoints").mkdir(exist_ok=True)

    return run_dir


# ======================================================
# Checkpoint save
# ======================================================

def save_checkpoint(run_dir: Path, epoch: int, model, optimizer, scaler, train_state: dict):
    """
    Save model + optimizer + scaler + training state.
    """
    ckpt_path = run_dir / "checkpoints" / f"checkpoint_epoch_{epoch}.pt"

    payload = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "train_state": train_state,
    }

    torch.save(payload, ckpt_path)
    return ckpt_path


# ======================================================
# Checkpoint load
# ======================================================

def load_checkpoint(ckpt_path: str, model, optimizer=None, scaler=None):
    """
    Load checkpoint and restore model, optimizer, scaler.
    """
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location="cpu")

    model.load_state_dict(payload["model_state"])

    if optimizer is not None and payload.get("optimizer_state"):
        optimizer.load_state_dict(payload["optimizer_state"])

    if scaler is not None and payload.get("scaler_state"):
        scaler.load_state_dict(payload["scaler_state"])

    train_state = payload.get("train_state", {})

    return payload["epoch"], train_state


# ======================================================
# Logging utilities
# ======================================================

def log_line(run_dir: Path, text: str):
    """
    Append a line to runs/.../log.txt
    """
    with open(run_dir / "log.txt", "a", encoding="utf-8") as f:
        f.write(text.rstrip() + "\n")


def log_metrics_csv(run_dir: Path, row: dict):
    """
    Append CSV-style metrics:
        epoch,loss,accuracy,duration
    """
    csv_path = run_dir / "metrics.csv"
    new_file = not csv_path.exists()

    with open(csv_path, "a", encoding="utf-8") as f:
        if new_file:
            # Write header
            f.write(",".join(row.keys()) + "\n")
        f.write(",".join(str(v) for v in row.values()) + "\n")
