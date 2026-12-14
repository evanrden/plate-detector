"""
Turn the hand-made labels (LabelImg, Pascal VOC .xml) into a YOLOv5 dataset.

    data/raw/      photos + one .xml label file per photo (input)
    data/train/    80% of the labelled photos + YOLO .txt labels (output)
    data/test/     the other 20% (output)

Both output folders are emptied first. The first version of this code (the
notebook in git history) didn't, so re-running it with a different set of
photos left old files behind and 144 photos ended up in train AND test.

Copies of the same photo under different names (re-cropped, watermarked,
frames of one video) are kept together: find_duplicates.py puts them in a
group in groups.csv, and a whole group goes to train or to test.

Usage:  python find_duplicates.py    (once, or after adding photos)
        python prepare_dataset.py
"""

import argparse
import csv
import random
import shutil
import sys
from pathlib import Path
from xml.etree import ElementTree as et

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
TRAIN = ROOT / "data" / "train"
TEST = ROOT / "data" / "test"
GROUPS = ROOT / "groups.csv"

LABEL_MAP = {"plat": 0, "mobil": 1}   # plate, car
TEST_SHARE = 0.2
SEED = 42


def parse_xml_to_yolo(xml_file: Path):
    """One LabelImg .xml -> (image file name, ['class cx cy w h', ...]) in YOLO's 0-1 units."""
    root = et.parse(xml_file).getroot()

    filename = root.find("filename").text
    if not (RAW / filename).exists():
        print(f"Warning: image {filename} not found for {xml_file.name}. Skipping.")
        return None, None

    width = int(root.find("size/width").text)
    height = int(root.find("size/height").text)

    yolo_data = []
    for obj in root.findall("object"):
        label = obj.find("name").text
        if label not in LABEL_MAP:
            print(f"Warning: unknown label {label} in {xml_file.name}. Skipping object.")
            continue

        box = obj.find("bndbox")
        xmin, xmax = int(box.find("xmin").text), int(box.find("xmax").text)
        ymin, ymax = int(box.find("ymin").text), int(box.find("ymax").text)

        center_x = ((xmax + xmin) / 2) / width
        center_y = ((ymax + ymin) / 2) / height
        box_width = (xmax - xmin) / width
        box_height = (ymax - ymin) / height
        yolo_data.append(f"{LABEL_MAP[label]} {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f}")

    return filename, yolo_data


def save_to_folder(items, folder: Path):
    for filename, annotation in items:
        shutil.copy2(RAW / filename, folder / filename)
        (folder / (Path(filename).stem + ".txt")).write_text("\n".join(annotation))


def main():
    argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    ).parse_args()

    # Check the input before anything is deleted
    if not RAW.is_dir() or not any(RAW.glob("*.xml")):
        sys.exit(f"No LabelImg .xml files in {RAW}. Put photos + .xml labels there first; "
                 f"nothing was changed.")
    if not GROUPS.is_file():
        sys.exit(f"{GROUPS.name} not found; run find_duplicates.py first. Nothing was changed.")

    data = []
    for xml_file in sorted(RAW.glob("*.xml")):
        filename, annotations = parse_xml_to_yolo(xml_file)
        if annotations:
            data.append((filename, annotations))

    # Same photo twice (two .xml files pointing at it) would leak across the split
    seen = set()
    data = [d for d in data if not (d[0] in seen or seen.add(d[0]))]

    # Split whole groups of copies, not single photos: shuffle the groups, then
    # fill the test side until it holds TEST_SHARE of the photos.
    with GROUPS.open(encoding="utf-8") as f:
        group_of = {row["photo"]: row["group"] for row in csv.DictReader(f)}
    missing = [name for name, _ in data if name not in group_of]
    if missing:
        sys.exit(f"{len(missing)} photos are not in {GROUPS.name}; run find_duplicates.py first")

    groups = {}
    for item in data:
        groups.setdefault(group_of[item[0]], []).append(item)
    order = sorted(groups)
    random.Random(SEED).shuffle(order)

    n_test = round(len(data) * TEST_SHARE)
    test, train = [], []
    for g in order:
        (test if len(test) < n_test else train).extend(groups[g])

    for folder in (TRAIN, TEST):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
    save_to_folder(train, TRAIN)
    save_to_folder(test, TEST)

    overlap = {p.stem for p in TRAIN.iterdir()} & {p.stem for p in TEST.iterdir()}
    shared_groups = {group_of[n] for n, _ in train} & {group_of[n] for n, _ in test}
    boxes = [line.split()[0] for _, ann in data for line in ann]
    print(f"{len(data)} labelled photos from {len(groups)} sources: {len(train)} train, {len(test)} test, "
          f"{len(overlap)} files and {len(shared_groups)} sources in both")
    print(f"boxes: {boxes.count('0')} plates, {boxes.count('1')} cars")
    if overlap or shared_groups:
        sys.exit("Train and test share photos")


if __name__ == "__main__":
    main()
