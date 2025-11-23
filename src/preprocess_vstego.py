# preprocess_vstego.py

import os
import csv
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
import concurrent.futures

# === PATHS (edit if you move things) ===
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data_raw"
OUT_ROOT = PROJECT_ROOT / "data_preprocessed"


FRAMES = 100
BITS_PER_FRAME = 80
BYTES_PER_FRAME = BITS_PER_FRAME // 8
EXPECTED_BYTES = FRAMES * BYTES_PER_FRAME  # 1000

HP_KERNELS = [
    np.array([-1, 1], dtype=np.float32),
    np.array([1, -2, 1], dtype=np.float32),
    np.array([-1, 4, -6, 4, -1], dtype=np.float32),
]


def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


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

    return np.stack(residual_maps, axis=0)  # [K, T, F]


def compute_fuzzy_stats(frames: np.ndarray, residuals: np.ndarray):
    T, F = frames.shape
    ent = np.zeros(T, dtype=np.float32)
    flip = np.zeros(T, dtype=np.float32)
    res_energy = np.zeros(T, dtype=np.float32)

    prev = frames[0]

    for t in range(T):
        fr = frames[t]

        # entropy
        p = fr.mean()
        if p <= 0.0 or p >= 1.0:
            ent[t] = 0.0
        else:
            ent[t] = -p * np.log2(p) - (1 - p) * np.log2(1 - p)

        # flip-rate vs previous
        if t == 0:
            flip[t] = 0.0
        else:
            flip[t] = np.mean(fr != prev)
            prev = fr

        # residual energy
        res_energy[t] = np.mean(np.abs(residuals[:, t, :]))

    return ent, flip, res_energy


def normalize(v: np.ndarray) -> np.ndarray:
    mn, mx = float(v.min()), float(v.max())
    if mx - mn < 1e-9:
        return np.zeros_like(v, dtype=np.float32)
    return ((v - mn) / (mx - mn)).astype(np.float32)


def build_tensor(frames: np.ndarray) -> np.ndarray:
    base = frames * 2.0 - 1.0  # 0 → -1, 1 → +1

    residuals = temporal_residuals(frames)
    ent, flip, res_energy = compute_fuzzy_stats(frames, residuals)

    ent_n = normalize(ent)
    flip_n = normalize(flip)
    res_n = normalize(res_energy)
    susp = (ent_n + flip_n + res_n) / 3.0  # [T]

    fuzzy_map = np.tile(susp[:, None], (1, BITS_PER_FRAME))  # [T, F]

    channels = [base] + [r for r in residuals] + [fuzzy_map]
    arr = np.stack(channels, axis=0).astype(np.float32)  # [C, T, F]
    return arr


# ========================
# Label CSV
# ========================

def load_train_labels(train_dir: str):
    """
    Returns dict: base_name -> (algo, embed_rate, language)
    train CSV may be named train_lable.csv or train_label.csv.
    """
    candidates = [
        os.path.join(train_dir, "train_label.csv"),
        os.path.join(train_dir, "train_lable.csv"),
    ]
    csv_path = None
    for c in candidates:
        if os.path.exists(c):
            csv_path = c
            break
    if csv_path is None:
        raise FileNotFoundError("train_label.csv / train_lable.csv not found")

    mapping = {}
    with open(csv_path, newline='', encoding='utf-8') as f:
        r = csv.reader(f)
        for row in r:
            if not row:
                continue
            name, algo, rate, lang = row
            mapping[name] = (algo, float(rate), lang)
    return mapping


def load_test_labels(test_dir: str):
    """
    Returns dict: base_name -> (algo, embed_rate, language)
    test_label.csv contains both cover (algo='none', rate=0) and stego.
    """
    csv_path = os.path.join(test_dir, "test_label.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(csv_path)

    mapping = {}
    with open(csv_path, newline='', encoding='utf-8') as f:
        r = csv.reader(f)
        for row in r:
            if not row:
                continue
            name, algo, rate, lang = row
            mapping[name] = (algo, float(rate), lang)
    return mapping


# ========================
# Single-file processing
# ========================

def process_and_save(path: str, label: int, algo: str, rate: float, out_path: str):
    if os.path.exists(out_path):
        return  # skip
    frames = load_g729a(path)
    x = build_tensor(frames)
    sample = {
        "x": torch.from_numpy(x),              # [C,100,80]
        "label": torch.tensor(label).long(),   # 0 or 1
        "algorithm": algo,
        "embedding_rate": rate,
        "filename": Path(path).stem,
    }
    torch.save(sample, out_path)


# ========================
# Split-level preprocessing
# ========================

def preprocess_train():
    split = "train"
    print(f"Preprocessing {split}...")
    train_dir = os.path.join(RAW_ROOT, split)
    labels = load_train_labels(train_dir)

    cover_dir = os.path.join(train_dir, "g729a_0")
    stego_dir = os.path.join(train_dir, "g729a_Steg")

    out_cover = os.path.join(OUT_ROOT, split, "cover")
    out_stego = os.path.join(OUT_ROOT, split, "stego")
    ensure_dir(out_cover)
    ensure_dir(out_stego)

    cover_files = list(Path(cover_dir).glob("*.g729a"))
    stego_files = list(Path(stego_dir).glob("*.g729a"))

    # Cover: all files in g729a_0, label=0, algo='none', rate=0
    tasks = []
    for p in cover_files:
        name = p.stem
        out_path = os.path.join(out_cover, name + ".pt")
        tasks.append((str(p), 0, "none", 0.0, out_path))

    # Stego: all files in g729a_Steg, metadata from labels
    missing = 0
    for p in stego_files:
        name = p.stem
        if name not in labels:
            missing += 1
            continue
        algo, rate, lang = labels[name]
        label = 0 if algo.lower() == "none" else 1
        out_path = os.path.join(out_stego if label == 1 else out_cover, name + ".pt")
        tasks.append((str(p), label, algo, rate, out_path))
    if missing:
        print(f"[train] Warning: {missing} stego files missing from label CSV")

    # Parallel execution
    with concurrent.futures.ProcessPoolExecutor() as ex:
        list(tqdm(
            ex.map(lambda args: process_and_save(*args), tasks),
            total=len(tasks),
            desc="train"
        ))


def preprocess_test():
    split = "test"
    print(f"Preprocessing {split}...")
    test_dir = os.path.join(RAW_ROOT, split)
    labels = load_test_labels(test_dir)

    cover_dir = os.path.join(test_dir, "g729a_0")
    stego_dir = os.path.join(test_dir, "g729a_Steg")
    cover_dir_p = Path(cover_dir)
    stego_dir_p = Path(stego_dir)

    out_cover = os.path.join(OUT_ROOT, split, "cover")
    out_stego = os.path.join(OUT_ROOT, split, "stego")
    ensure_dir(out_cover)
    ensure_dir(out_stego)

    tasks = []
    missing_files = 0

    for name, (algo, rate, lang) in labels.items():
        # decide expected folder by algo
        if algo.lower() == "none":
            p = cover_dir_p / f"{name}.g729a"
            label = 0
            out_dir = out_cover
        else:
            p = stego_dir_p / f"{name}.g729a"
            label = 1
            out_dir = out_stego

        if not p.exists():
            # try the other folder just in case
            alt = (stego_dir_p if algo.lower() == "none" else cover_dir_p) / f"{name}.g729a"
            if alt.exists():
                p = alt
            else:
                missing_files += 1
                continue

        out_path = os.path.join(out_dir, name + ".pt")
        tasks.append((str(p), label, algo, rate, out_path))

    if missing_files:
        print(f"[test] Warning: {missing_files} labeled entries had no .g729a file")

    with concurrent.futures.ProcessPoolExecutor() as ex:
        list(tqdm(
            ex.map(lambda args: process_and_save(*args), tasks),
            total=len(tasks),
            desc="test"
        ))


if __name__ == "__main__":
    ensure_dir(OUT_ROOT)
    preprocess_train()
    preprocess_test()
    print("Preprocessing DONE.")
