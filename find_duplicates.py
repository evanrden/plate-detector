"""
Find photos that come from the same source, so they can't end up on both sides
of the train/test split.

The photos were collected from the web, and many were downloaded more than once:
re-cropped, resized, recoloured, watermarked, put in a collage, or several frames
of the same dashcam video. File names don't show it, and a simple "do they look
alike" score doesn't either (two different black Hondas look alike too).

So every pair of photos is compared on details: ORB keypoints (corners, edges,
plate letters) are matched between the two, and RANSAC checks how many of those
matches fit one consistent geometric mapping. Copies and video frames share
hundreds of such points; different photos of similar cars share fewer than ~45.
50 or more counts as the same source. (Calibrated by eye on pairs around the
boundary: every pair from 12 to 45 matches was a different photo, every pair
from 50 up was the same one.)

Writes groups.csv: one row per labelled photo, with the group it belongs to.
prepare_dataset.py keeps each group on one side of the split.

Usage:  python find_duplicates.py            (about 8-20 minutes for 666 photos, all CPU cores)
"""

import argparse
import csv
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "groups.csv"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}
SAME_SOURCE = 50     # geometrically consistent matches
MAX_SIDE = 640       # photos are compared at this size

_features = None


def load_features(path: Path):
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None, None
    scale = MAX_SIDE / max(img.shape)
    img = cv2.resize(img, (round(img.shape[1] * scale), round(img.shape[0] * scale)))
    keypoints, descriptors = cv2.ORB_create(nfeatures=2000).detectAndCompute(img, None)
    return np.float32([k.pt for k in keypoints]), descriptors


def _init(features):
    global _features
    _features = features


def matches(pair):
    """Number of keypoint matches between two photos that fit one homography."""
    i, j = pair
    (pi, di), (pj, dj) = _features[i], _features[j]
    if di is None or dj is None or len(di) < 10 or len(dj) < 10:
        return i, j, 0
    knn = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(di, dj, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < SAME_SOURCE:
        return i, j, len(good)   # can't reach the threshold anyway
    src = pi[[m.queryIdx for m in good]]
    dst = pj[[m.trainIdx for m in good]]
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    return i, j, int(mask.sum()) if mask is not None else 0


def main():
    argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    ).parse_args()
    photos = sorted(p for p in RAW.iterdir()
                    if p.suffix.lower() in IMAGE_TYPES and p.with_suffix(".xml").exists())
    features = [load_features(p) for p in photos]
    pairs = list(combinations(range(len(photos)), 2))
    print(f"{len(photos)} labelled photos, {len(pairs)} pairs to compare...")

    parent = list(range(len(photos)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    same = 0
    with ProcessPoolExecutor(os.cpu_count(), initializer=_init, initargs=(features,)) as pool:
        for i, j, n in pool.map(matches, pairs, chunksize=500):
            if n >= SAME_SOURCE:
                same += 1
                parent[find(i)] = find(j)

    roots = [find(i) for i in range(len(photos))]
    group_id = {r: g for g, r in enumerate(dict.fromkeys(roots))}
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["photo", "group"])
        for photo, r in zip(photos, roots):
            w.writerow([photo.name, group_id[r]])

    sizes = Counter(roots).values()
    print(f"{same} pairs are the same source -> {len(sizes)} groups "
          f"({sum(s for s in sizes if s > 1)} photos share a group, biggest {max(sizes)})")
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
