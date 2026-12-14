"""
Look for the same photo in data/train and data/test under different file names.

prepare_dataset.py already guarantees no file is in both folders, but a photo
downloaded twice (photo.jpg and "photo (1).jpg", or a resized copy) would still
leak. This compares tiny 16x16 grayscale fingerprints ("difference hash"): a
distance of 0-5 bits out of 256 means the same picture.

Usage:  python check_duplicates.py
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}
SAME_PICTURE = 5   # max differing bits


def fingerprint(path: Path) -> np.ndarray | None:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    small = cv2.resize(img, (17, 16), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten()


def load(folder: str):
    files = sorted(p for p in (ROOT / "data" / folder).iterdir() if p.suffix.lower() in IMAGE_TYPES)
    prints = [(p.name, fingerprint(p)) for p in files]
    return [(n, f) for n, f in prints if f is not None]


def main():
    argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    ).parse_args()
    for folder in ("train", "test"):
        if not (ROOT / "data" / folder).is_dir():
            sys.exit(f"data/{folder} not found; run prepare_dataset.py first")
    train, test = load("train"), load("test")
    train_bits = np.array([f for _, f in train])

    matches = []
    for name, bits in test:
        distances = (train_bits != bits).sum(axis=1)
        i = int(distances.argmin())
        if distances[i] <= SAME_PICTURE:
            matches.append((name, train[i][0], int(distances[i])))

    print(f"{len(test)} test photos checked against {len(train)} training photos: "
          f"{len(matches)} look like the same picture")
    for test_name, train_name, d in matches:
        print(f"  test/{test_name}  ~  train/{train_name}  ({d} bits differ)")
    sys.exit(1 if matches else 0)


if __name__ == "__main__":
    main()
