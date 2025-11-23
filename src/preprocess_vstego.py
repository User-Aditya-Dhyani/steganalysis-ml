import os
import csv
import time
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
    """
    Build final [C,100,80] tensor with:
      - base channel (bits mapped to -1/+1)
      - residual channels
      - fuzzy suspicion map
    """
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
# Label CSV loaders
# ========================

def load_train_labels(train_dir: Path):
    """
    Returns dict: base_name -> (algo, embed_rate, language)
    train CSV may be named train_lable.csv or train_label.csv.
    """
    candidates = [
        train_dir / "train_label.csv",
        train_dir / "train_lable.csv",
    ]
    csv_path = None
    for c in candidates:
        if c.exists():
            csv_path = c
            break
    if csv_path is None:
        raise FileNotFoundError("train_label.csv / train_lable.csv not found in " + str(train_dir))

    mapping = {}
    with open(csv_path, newline='', encoding='utf-8') as f:
        r = csv.reader(f)
        for row in r:
            if not row:
                continue
            name, algo, rate, lang = row
            mapping[name] = (algo, float(rate), lang)
    return mapping


def load_test_labels(test_dir: Path):
    """
    Returns dict: base_name -> (algo, embed_rate, language)
    test_label.csv contains both cover (algo='none', rate=0) and stego.
    """
    csv_path = test_dir / "test_label.csv"
    if not csv_path.exists():
        raise FileNotFoundError(str(csv_path))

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
# Worker function
# ========================

def worker_process(args):
    """
    Runs in a subprocess. Returns (status, filename).
    status ∈ {"ok", "skipped", "error:..."}
    """
    path, label, algo, rate, out_path = args
    path = str(path)
    out_path = Path(out_path)

    if out_path.exists():
        return ("skipped", path)

    try:
        frames = load_g729a(path)
        x = build_tensor(frames)
        sample = {
            "x": torch.from_numpy(x),
            "label": torch.tensor(label, dtype=torch.long),
            "algorithm": algo,
            "embedding_rate": rate,
            "filename": Path(path).stem,
        }
        torch.save(sample, out_path)
        return ("ok", path)
    except Exception as e:
        return (f"error:{e}", path)


# ========================
# Split-level preprocessing
# ========================

def preprocess_train():
    split = "train"
    print(f"Preprocessing {split}...")
    start_time = time.time()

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
        error_log.unlink()  # start fresh

    cover_files = list(cover_dir.glob("*.g729a"))
    stego_files = list(stego_dir.glob("*.g729a"))

    tasks = []

    # Cover: label=0, algo='none', rate=0.0
    for p in cover_files:
        name = p.stem
        out_path = out_cover / f"{name}.pt"
        tasks.append((p, 0, "none", 0.0, out_path))

    # Stego: metadata from labels
    missing_labels = 0
    for p in stego_files:
        name = p.stem
        if name not in labels:
            missing_labels += 1
            continue
        algo, rate, lang = labels[name]
        label = 0 if algo.lower() == "none" else 1
        out_path = (out_stego if label == 1 else out_cover) / f"{name}.pt"
        tasks.append((p, label, algo, rate, out_path))

    if missing_labels:
        print(f"[train] Warning: {missing_labels} stego files missing in label CSV")

    total = len(tasks)
    processed = 0
    skipped = 0
    failed = 0

    with concurrent.futures.ProcessPoolExecutor() as ex:
        for status, path in tqdm(
            ex.map(worker_process, tasks),
            total=total,
            desc="train",
        ):
            processed += 1
            if status == "ok":
                continue
            elif status == "skipped":
                skipped += 1
            elif status.startswith("error:"):
                failed += 1
                with error_log.open("a", encoding="utf-8") as f:
                    f.write(f"{path}\t{status}\n")

    duration = time.time() - start_time
    speed = total / duration if duration > 0 else 0.0
    print(f"[train] Done. Total tasks: {total}")
    print(f"[train] Skipped (already existed): {skipped}")
    print(f"[train] Failed: {failed}")
    print(f"[train] Duration: {duration:.1f}s, Speed: {speed:.1f} files/s")
    if failed:
        print(f"[train] Error log: {error_log}")


def preprocess_test():
    split = "test"
    print(f"Preprocessing {split}...")
    start_time = time.time()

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
    missing_files = 0

    for name, (algo, rate, lang) in labels.items():
        if algo.lower() == "none":
            p = cover_dir / f"{name}.g729a"
            label = 0
            out_dir = out_cover
        else:
            p = stego_dir / f"{name}.g729a"
            label = 1
            out_dir = out_stego

        if not p.exists():
            # try the opposite folder, just in case
            alt = (stego_dir if label == 0 else cover_dir) / f"{name}.g729a"
            if alt.exists():
                p = alt
            else:
                missing_files += 1
                continue

        out_path = out_dir / f"{name}.pt"
        tasks.append((p, label, algo, rate, out_path))

    if missing_files:
        print(f"[test] Warning: {missing_files} labeled entries had no .g729a file")

    total = len(tasks)
    processed = 0
    skipped = 0
    failed = 0

    with concurrent.futures.ProcessPoolExecutor() as ex:
        for status, path in tqdm(
            ex.map(worker_process, tasks),
            total=total,
            desc="test",
        ):
            processed += 1
            if status == "ok":
                continue
            elif status == "skipped":
                skipped += 1
            elif status.startswith("error:"):
                failed += 1
                with error_log.open("a", encoding="utf-8") as f:
                    f.write(f"{path}\t{status}\n")

    duration = time.time() - start_time
    speed = total / duration if duration > 0 else 0.0
    print(f"[test] Done. Total tasks: {total}")
    print(f"[test] Skipped (already existed): {skipped}")
    print(f"[test] Failed: {failed}")
    print(f"[test] Duration: {duration:.1f}s, Speed: {speed:.1f} files/s")
    if failed:
        print(f"[test] Error log: {error_log}")


if __name__ == "__main__":
    ensure_dir(DATA_PREP)
    ensure_dir(LOGS_ROOT)

    preprocess_train()
    preprocess_test()

    print("Preprocessing DONE.")
