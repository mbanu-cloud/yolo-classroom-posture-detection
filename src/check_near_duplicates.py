"""Cross-partition near-duplicate check (MD5 + 64-bit difference hash, Hamming distance <= 4).

For every validation image the training partition is searched, and for every test image the
training and validation partitions are searched.

Usage
  python src/check_near_duplicates.py --data <dataset_root>   # expects images/train, images/val, images/test
"""
import argparse, hashlib, os
import numpy as np
from PIL import Image

EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def dhash(path, size=8):
    a = np.asarray(Image.open(path).convert("L").resize((size + 1, size), Image.LANCZOS), dtype=np.int16)
    return int("".join("1" if b else "0" for b in (a[:, 1:] > a[:, :-1]).flatten()), 2)


def md5(path):
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def index(root, split):
    d = os.path.join(root, "images", split)
    files = [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith(EXT)]
    return files, np.array([dhash(f) for f in files], dtype=np.uint64), [md5(f) for f in files]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--thr", type=int, default=4)
    a = ap.parse_args()
    idx = {s: index(a.data, s) for s in ["train", "val", "test"]}
    for target, refs in [("val", ["train"]), ("test", ["train", "val"])]:
        rh = np.concatenate([idx[r][1] for r in refs]); rm = set(m for r in refs for m in idx[r][2])
        files, th, tm = idx[target]; hits = 0
        for h, m in zip(th, tm):
            dist = np.unpackbits(np.bitwise_xor(rh, np.uint64(h)).view(np.uint8).reshape(-1, 8), axis=1).sum(1)
            hits += (m in rm) or dist.min() <= a.thr
        print(f"{target}: {hits} of {len(files)} images ({100 * hits / max(len(files), 1):.2f}%) have a near-duplicate in {refs}")


if __name__ == "__main__":
    main()
