# utils_train.py

import os
import json
from pathlib import Path
from datetime import datetime
import torch

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PREP = PROJECT_ROOT / "data_preprocessed"
RUNS_ROOT = PROJECT_ROOT / "runs"


def load_config(config_path: str | None, overrides: dict | None = None) -> dict:
    cfg = {}
    if config_path is not None:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

    # defaults
    defaults = {
        "model": "FuzConvNet",
        "train_root": str(DATA_PREP / "train"),
        "test_root": str(DATA_PREP / "test"),
        "batch_size": 64,
        "num_workers": 4,
        "epochs": 10,
        "learning_rate": 1e-3,
        "amp": True,
    }
    for k, v in defaults.items():
        cfg.setdefault(k, v)

    # apply overrides
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                cfg[k] = v

    return cfg


def make_run_dir(cfg: dict, exp_name: str | None, runs_root: str = RUNS_ROOT) -> str:
    Path(runs_root).mkdir(exist_ok=True)
    model_name = cfg.get("model", "model").lower()

    if exp_name:
        run_dir = os.path.join(runs_root, exp_name)
    else:
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M")
        run_dir = os.path.join(runs_root, f"{model_name}_{ts}")

    if os.path.exists(run_dir):
        raise FileExistsError(f"Run dir already exists: {run_dir}")

    Path(run_dir).mkdir(parents=True, exist_ok=False)

    # save the config used for this run
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    return run_dir


def save_checkpoint(run_dir: str, epoch: int, model, optimizer, scaler, cfg: dict):
    ckpt = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "config": cfg,
    }
    path = os.path.join(run_dir, f"checkpoint_epoch_{epoch}.pt")
    torch.save(ckpt, path)
    with open(os.path.join(run_dir, "last_epoch.txt"), "w", encoding="utf-8") as f:
        f.write(str(epoch))
    return path


def load_checkpoint(ckpt_path: str, model, optimizer=None, scaler=None):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    if scaler is not None and ckpt.get("scaler_state") is not None:
        scaler.load_state_dict(ckpt["scaler_state"])
    epoch = ckpt.get("epoch", 0)
    cfg = ckpt.get("config", {})
    return epoch, cfg
