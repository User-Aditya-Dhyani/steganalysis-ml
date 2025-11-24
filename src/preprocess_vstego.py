import os
import csv
import time
import argparse
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
import concurrent.futures

# ==================================
# Paths (relative to project root)
# ==================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data_raw"
DATA_PREP = PROJECT_ROOT / "data_preprocessed"
LOGS_ROOT = PROJECT_ROOT / "logs"

FRAMES = 100
BITS_PER_FRAME = 80
BYTES_PER_FRAME = BITS_PER_FRAME // 8
EXPECTED_BYTES = FRAMES * BYTES_PER_FRAME  # 1000

# High-pass kernels for temporal residuals
HP_KERNELS = [
    np.array([-1, 1], dtype=np.float32),
    np.array([1, -2, 1], dtype=np.float32),
    np.array([-1, 4, -6, 4, -1], dtype=np.float32),
]


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


# ========================
# Bitstream utilities
# ========================

def load_g729a(path: str) -> np.ndarray:
    raw = Path(path).read_bytes()
    if len(raw) < EXPECTED_BYTES:
        raise ValueError(f"{path} too short: {len(raw)} bytes")
    if len(raw) > EXPECTED_BYTES:
        raw = raw[:EXPECTED_BYTES]

    arr = np.frombuffer(raw, dtype=np.uint8)
    bits = np.unpackbits(arr)
    bits = bits[:FRAMES * BITS_PER_FRAME]
    frames = bits.reshape(FRAMES, BITS_PER_FRAME).astype(np.float32)
    return frames


def temporal_residuals(frames: np.ndarray) -> np.ndarray:
    T, F = frames.shape
    residual_maps = []

    for k in HP_KERNELS:
        k_len = k.shape[0]
        pad = k_len // 2
        padded = np.pad(frames, ((pad, pad), (0, 0)), mode="edge")
        out = np.zeros_like(frames, dtype=np.float32)

        for t in range(T):
            window = padded[t:t + k_len]  # [k_len, F]
            out[t] = np.tensordot(k, window, axes=([0, 0]))
        residual_maps.append(out)

    return np.stack(residual_maps, axis=0)  # [3,100,80]


def compute_fuzzy_stats(frames: np.ndarray, residuals: np.ndarray):
    T, F = frames.shape
    ent = np.zeros(T, dtype=np.float32)
    flip = np.zeros(T, dtype=np.float32)
    res_energy = np.zeros(T, dtype=np.float32)

    prev = frames[0]

    for t in range(T):
        fr = frames[t]

        p = fr.mean()
        if p <= 0.0 or p >= 1.0:
            ent[t] = 0.0
        else:
            ent[t] = -p * np.log2(p) - (1 - p) * np.log2(1 - p)

        if t == 0:
            flip[t] = 0.0
        else:
            flip[t] = np.mean(fr != prev)
            prev = fr

        res_energy[t] = np.mean(np.abs(residuals[:, t, :]))

    return ent, flip, res_energy


def normalize(v: np.ndarray) -> np.ndarray:
    mn, mx = float(v.min()), float(v.max())
    if mx - mn < 1e-9:
        return np.zeros_like(v, dtype=np.float32)
    return ((v - mn) / (mx - mn)).astype(np.float32)


def build_tensor(frames: np.ndarray) -> np.ndarray:
    base = frames * 2.0 - 1.0

    residuals = temporal_residuals(frames)
    ent, flip, res_energy = compute_fuzzy_stats(frames, residuals)

    ent_n = normalize(ent)
    flip_n = normalize(flip)
    res_n = normalize(res_energy)

    susp = (ent_n + flip_n + res_n) / 3.0

    fuzzy_map = np.tile(susp[:, None], (1, BITS_PER_FRAME))

    channels = [base] + [r for r in residuals] + [fuzzy_map]
    arr = np.stack(channels, axis=0).astype(np.float32)  # [C,100,80]
    return arr


# ========================
# Label CSV loaders
# ========================

def load_train_labels(train_dir: Path):
    # choose file named properly or the typo version
    for name in ("train_label.csv", "train_lable.csv"):
        p = train_dir / name
        if p.exists():
            csv_path = p
            break
    else:
        raise FileNotFoundError("train_label.csv or train_lable.csv missing.")

    mapping = {}
    with open(csv_path, newline='', encoding='utf-8') as f:
        r = csv.reader(f)
        for row in r:
            if row:
                name, algo, rate, lang = row
                mapping[name] = algo  # ONLY store algo, but we won't save it
    return mapping


def load_test_labels(test_dir: Path):
    csv_path = test_dir / "test_label.csv"
    if not csv_path.exists():
        raise FileNotFoundError("test_label.csv missing.")

    mapping = {}
    with open(csv_path, newline='', encoding='utf-8') as f:
        r = csv.reader(f)
        for row in r:
            if row:
                name, algo, rate, lang = row
                mapping[name] = algo
    return mapping


# ========================
# Worker function
# ========================

def worker_process(args):
    path, label, out_path = args
    path = str(path)
    out_path = Path(out_path)

    if out_path.exists():
        return ("skipped", path)

    try:
        frames = load_g729a(path)
        x = build_tensor(frames)  # float32

        sample = {
            "x": torch.from_numpy(x),     # [C,100,80]
            "label": torch.tensor(label), # 0 or 1
            "filename": Path(path).stem,  # optional
        }
        torch.save(sample, out_path)
        return ("ok", path)

    except Exception as e:
        return (f"error:{e}", path)


# ========================
# Preprocess functions
# ========================

def preprocess_train(limit=None, percent=None):
    split = "train"
    print(f"Preprocessing {split}...")
    start = time.time()

    train_dir = DATA_RAW / split
    labels = load_train_labels(train_dir)

    cover_dir = train_dir / "g729a_0"
    stego_dir = train_dir / "g729a_Steg"

    out_cover = DATA_PREP / split / "cover"
    out_stego = DATA_PREP / split / "stego"
    ensure_dir(out_cover)
    ensure_dir(out_stego)
    ensure_dir(LOGS_ROOT)

    error_log = LOGS_ROOT / f"preprocess_{split}_errors.txt"
    if error_log.exists():
        error_log.unlink()

    # ---------------------------
    # Separate lists for balance
    # ---------------------------
    cover_files = list(cover_dir.glob("*.g729a"))
    stego_files = list(stego_dir.glob("*.g729a"))

    # Random shuffle
    rng = np.random.default_rng()
    rng.shuffle(cover_files)
    rng.shuffle(stego_files)

    # Apply limits BALANCED
    if limit is not None:
        cover_files = cover_files[:limit]
        stego_files = stego_files[:limit]

    # percent mode (balanced)
    if percent is not None:
        n_cover = int(len(cover_files) * percent)
        n_stego = int(len(stego_files) * percent)
        cover_files = cover_files[:n_cover]
        stego_files = stego_files[:n_stego]

    print(f"[train] Using {len(cover_files)} cover samples")
    print(f"[train] Using {len(stego_files)} stego samples")

    # ---------------------------
    # Build task list
    # ---------------------------
    tasks = []

    for p in cover_files:
        name = p.stem
        out_path = out_cover / f"{name}.pt"
        tasks.append((p, 0, out_path))

    for p in stego_files:
        name = p.stem
        algo = labels.get(name, "none")
        label = 0 if algo == "none" else 1
        outdir = out_stego if label == 1 else out_cover
        out_path = outdir / f"{name}.pt"
        tasks.append((p, label, out_path))

    print(f"[train] Total to process: {len(tasks)}")

    failed = 0
    with concurrent.futures.ProcessPoolExecutor() as ex:
        for status, path in tqdm(
            ex.map(worker_process, tasks),
            total=len(tasks),
            desc="train",
        ):
            if status.startswith("error"):
                failed += 1
                with error_log.open("a", encoding="utf-8") as f:
                    f.write(f"{path}\t{status}\n")

    print(f"[train] Done. Failed: {failed}. Time: {time.time() - start:.1f}s")


def preprocess_test(limit=None, percent=None):
    split = "test"
    print(f"Preprocessing {split}...")
    start = time.time()

    test_dir = DATA_RAW / split
    labels = load_test_labels(test_dir)

    cover_dir = test_dir / "g729a_0"
    stego_dir = test_dir / "g729a_Steg"

    out_cover = DATA_PREP / split / "cover"
    out_stego = DATA_PREP / split / "stego"
    ensure_dir(out_cover)
    ensure_dir(out_stego)
    ensure_dir(LOGS_ROOT)

    error_log = LOGS_ROOT / f"preprocess_{split}_errors.txt"
    if error_log.exists():
        error_log.unlink()

    tasks = []

    for name, algo in labels.items():
        lab = 0 if algo == "none" else 1
        src = cover_dir if lab == 0 else stego_dir
        p = src / f"{name}.g729a"

        if not p.exists():
            continue

        out = (out_stego if lab else out_cover) / f"{name}.pt"
        tasks.append((p, lab, out))

    total_all = len(tasks)
    if percent is not None:
        tasks = tasks[: int(total_all * percent)]
    if limit is not None:
        tasks = tasks[:limit]

    total = len(tasks)
    print(f"[test] Processing {total} samples (from {total_all})")

    failed = 0

    with concurrent.futures.ProcessPoolExecutor() as ex:
        for status, path in tqdm(
            ex.map(worker_process, tasks),
            total=total,
            desc="test",
        ):
            if status.startswith("error"):
                failed += 1
                with error_log.open("a", encoding="utf-8") as f:
                    f.write(f"{path}\t{status}\n")

    print(f"[test] Done. Failed: {failed}. Time: {time.time() - start:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-test", type=int, default=None)
    parser.add_argument("--percent-train", type=float, default=None)
    parser.add_argument("--percent-test", type=float, default=None)

    args = parser.parse_args()

    ensure_dir(DATA_PREP)
    ensure_dir(LOGS_ROOT)

    preprocess_train(limit=args.limit_train, percent=args.percent_train)
    preprocess_test(limit=args.limit_test, percent=args.percent_test)

    print("Preprocessing DONE.")
