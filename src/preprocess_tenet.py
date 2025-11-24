# src/preprocess_tenet.py

import os
import csv
import time
import argparse
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
import concurrent.futures

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data_raw"
DATA_PREP = PROJECT_ROOT / "data_preprocessed_tenet"
LOGS_ROOT = PROJECT_ROOT / "logs"

FRAMES_PER_FILE = 100          # 1000 bytes / 10 bytes per frame
BITS_PER_FRAME = 80
BYTES_PER_FRAME = BITS_PER_FRAME // 8  # 10
EXPECTED_BYTES = FRAMES_PER_FILE * BYTES_PER_FRAME  # 1000

# 15 codewords, in exact order & bit-widths from Table 1
CODEWORD_NAMES = [
    "L0", "L1", "L2", "L3",
    "P1", "P0",
    "C1", "S1",
    "GA1", "GB1",
    "P2",
    "C2", "S2",
    "GA2", "GB2",
]

CODEWORD_BITS = [
    1, 7, 5, 5,   # L0-3
    8, 1,         # P1, P0
    13, 4,        # C1, S1
    3, 4,         # GA1, GB1
    5,            # P2
    13, 4,        # C2, S2
    3, 4,         # GA2, GB2
]

assert len(CODEWORD_NAMES) == len(CODEWORD_BITS) == 15
assert sum(CODEWORD_BITS) == BITS_PER_FRAME


SEGMENT_FRAMES = 30  # 0.3s segments, like the paper


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


# -----------------------------
# Labels
# -----------------------------

def load_train_labels(train_dir: Path):
    # choose correct or typo version
    for name in ("train_label.csv", "train_lable.csv"):
        p = train_dir / name
        if p.exists():
            csv_path = p
            break
    else:
        raise FileNotFoundError("train_label.csv or train_lable.csv missing in train/")

    mapping = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        for row in r:
            if not row:
                continue
            name, algo, rate, lang = row
            mapping[name] = algo
    return mapping


def load_test_labels(test_dir: Path):
    csv_path = test_dir / "test_label.csv"
    if not csv_path.exists():
        raise FileNotFoundError("test_label.csv missing in test/")

    mapping = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        for row in r:
            if not row:
                continue
            name, algo, rate, lang = row
            mapping[name] = algo
    return mapping


# -----------------------------
# Core: bits → codewords
# -----------------------------

def frame_bits_to_codewords(bits_80: np.ndarray) -> np.ndarray:
    """
    bits_80: shape [80], values 0/1, MSB-first.
    Returns: [15] int16, codewords in the exact Table 1 order.
    """
    assert bits_80.shape[0] == BITS_PER_FRAME
    vals = np.zeros(15, dtype=np.int16)

    idx = 0
    for j, n_bits in enumerate(CODEWORD_BITS):
        cw_bits = bits_80[idx:idx + n_bits]
        idx += n_bits
        v = 0
        # interpret as big-endian binary
        for b in cw_bits:
            v = (v << 1) | int(b)
        vals[j] = v

    return vals


def load_g729a_codewords(path: Path) -> np.ndarray:
    """
    Read a .g729a file and convert to [FRAMES_PER_FILE, 15] int16 codewords.
    Enforces the 1000-byte size.
    """
    raw = path.read_bytes()
    if len(raw) != EXPECTED_BYTES:
        raise ValueError(f"{path} size {len(raw)} != {EXPECTED_BYTES} bytes")

    arr = np.frombuffer(raw, dtype=np.uint8)
    bits = np.unpackbits(arr)  # [8000]
    bits = bits.reshape(FRAMES_PER_FILE, BITS_PER_FRAME)

    codewords = np.zeros((FRAMES_PER_FILE, 15), dtype=np.int16)
    for i in range(FRAMES_PER_FILE):
        codewords[i] = frame_bits_to_codewords(bits[i])

    return codewords  # [100, 15]


def segment_codewords(codewords: np.ndarray):
    """
    codewords: [FRAMES_PER_FILE, 15]
    Returns list of [SEGMENT_FRAMES, 15] segments.
    Uses non-overlapping segments; discards trailing frames.
    """
    T = codewords.shape[0]
    assert T == FRAMES_PER_FILE
    n_segs = T // SEGMENT_FRAMES  # 100 // 30 = 3
    segs = []
    for s in range(n_segs):
        start = s * SEGMENT_FRAMES
        end = start + SEGMENT_FRAMES
        segs.append(codewords[start:end])
    return segs


# -----------------------------
# Worker: one base file → N segments
# -----------------------------

def worker_process(args):
    """
    Process a single .g729a file into multiple [SEGMENT_FRAMES, 15] segments.

    args: (filepath, label, out_dir)
    """
    path, label, out_dir = args
    path = Path(path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        cws = load_g729a_codewords(path)
        segs = segment_codewords(cws)
        stem = path.stem

        written = 0
        for seg_idx, seg in enumerate(segs):
            out_path = out_dir / f"{stem}_seg{seg_idx}.pt"
            if out_path.exists():
                continue

            sample = {
                "codewords": torch.from_numpy(seg.astype(np.int64)),  # [T,15]
                "label": torch.tensor(int(label), dtype=torch.long),
                "filename": f"{stem}_seg{seg_idx}",
                "base_filename": stem,
                "segment_index": seg_idx,
            }
            torch.save(sample, out_path)
            written += 1

        return ("ok", str(path), written)

    except Exception as e:
        return (f"error:{e}", str(path), 0)


# -----------------------------
# Split-level preprocessing
# -----------------------------

def preprocess_train(limit_files=None):
    split = "train"
    print(f"Preprocessing {split} for TENet...")
    start = time.time()

    train_dir = DATA_RAW / split
    labels_csv = load_train_labels(train_dir)

    cover_dir = train_dir / "g729a_0"
    stego_dir = train_dir / "g729a_Steg"

    out_cover = DATA_PREP / split / "cover"
    out_stego = DATA_PREP / split / "stego"
    ensure_dir(out_cover)
    ensure_dir(out_stego)
    ensure_dir(LOGS_ROOT)

    error_log = LOGS_ROOT / f"preprocess_tenet_{split}_errors.txt"
    if error_log.exists():
        error_log.unlink()

    cover_files = sorted(cover_dir.glob("*.g729a"))
    stego_files = sorted(stego_dir.glob("*.g729a"))

    if limit_files is not None:
        cover_files = cover_files[:limit_files]
        stego_files = stego_files[:limit_files]

    tasks = []

    # Cover: label=0
    for p in cover_files:
        tasks.append((p, 0, out_cover))

    # Stego: label=1
    for p in stego_files:
        name = p.stem
        algo = labels_csv.get(name, "unknown")
        label = 0 if algo.lower() == "none" else 1
        out_dir = out_stego if label == 1 else out_cover
        tasks.append((p, label, out_dir))

    total_files = len(tasks)
    print(f"[train] Base files to process: {total_files}")

    failed_files = 0
    total_segments = 0

    with concurrent.futures.ProcessPoolExecutor() as ex:
        for status, path, written in tqdm(
            ex.map(worker_process, tasks),
            total=total_files,
            desc="train",
        ):
            total_segments += written
            if status.startswith("error"):
                failed_files += 1
                with error_log.open("a", encoding="utf-8") as f:
                    f.write(f"{path}\t{status}\n")

    duration = time.time() - start
    print(f"[train] Done. Failed files: {failed_files}. Segments written: {total_segments}. "
          f"Time: {duration:.1f}s")


def preprocess_test(limit_files=None):
    split = "test"
    print(f"Preprocessing {split} for TENet...")
    start = time.time()

    test_dir = DATA_RAW / split
    labels_csv = load_test_labels(test_dir)

    cover_dir = test_dir / "g729a_0"
    stego_dir = test_dir / "g729a_Steg"

    out_cover = DATA_PREP / split / "cover"
    out_stego = DATA_PREP / split / "stego"
    ensure_dir(out_cover)
    ensure_dir(out_stego)
    ensure_dir(LOGS_ROOT)

    error_log = LOGS_ROOT / f"preprocess_tenet_{split}_errors.txt"
    if error_log.exists():
        error_log.unlink()

    tasks = []

    for name, algo in labels_csv.items():
        is_cover = (algo.lower() == "none")
        src_dir = cover_dir if is_cover else stego_dir
        path = src_dir / f"{name}.g729a"
        if not path.exists():
            continue
        label = 0 if is_cover else 1
        out_dir = out_cover if is_cover else out_stego
        tasks.append((path, label, out_dir))

    if limit_files is not None:
        tasks = tasks[:limit_files]

    total_files = len(tasks)
    print(f"[test] Base files to process: {total_files}")

    failed_files = 0
    total_segments = 0

    with concurrent.futures.ProcessPoolExecutor() as ex:
        for status, path, written in tqdm(
            ex.map(worker_process, tasks),
            total=total_files,
            desc="test",
        ):
            total_segments += written
            if status.startswith("error"):
                failed_files += 1
                with error_log.open("a", encoding="utf-8") as f:
                    f.write(f"{path}\t{status}\n")

    duration = time.time() - start
    print(f"[test] Done. Failed files: {failed_files}. Segments written: {total_segments}. "
          f"Time: {duration:.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-train", type=int, default=None,
                    help="Max number of train base files (each yields ~3 segments)")
    ap.add_argument("--limit-test", type=int, default=None,
                    help="Max number of test base files")
    args = ap.parse_args()

    ensure_dir(DATA_PREP)
    ensure_dir(LOGS_ROOT)

    preprocess_train(limit_files=args.limit_train)
    preprocess_test(limit_files=args.limit_test)

    print("TENet preprocessing DONE.")
