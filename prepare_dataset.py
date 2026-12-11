"""
Turn the hand-made labels (LabelImg, Pascal VOC .xml) into a YOLOv5 dataset.

    data/raw/      photos + one .xml label file per photo (input)
    data/train/    80% of the labelled photos + YOLO .txt labels (output)
    data/test/     the other 20% (output)

Both output folders are emptied first. The first version of this code (the
notebook in git history) didn't, so re-running it with a different set of
photos left old files behind and 144 photos ended up in train AND test.

Usage:  python prepare_dataset.py
"""

import random
import shutil
import sys
from pathlib import Path
from xml.etree import ElementTree as et

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
TRAIN = ROOT / "data" / "train"
TEST = ROOT / "data" / "test"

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
    data = []
    for xml_file in sorted(RAW.glob("*.xml")):
        filename, annotations = parse_xml_to_yolo(xml_file)
        if annotations:
            data.append((filename, annotations))

    # Same photo twice (two .xml files pointing at it) would leak across the split
    seen = set()
    data = [d for d in data if not (d[0] in seen or seen.add(d[0]))]

    random.Random(SEED).shuffle(data)
    n_test = round(len(data) * TEST_SHARE)
    test, train = data[:n_test], data[n_test:]

    for folder in (TRAIN, TEST):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
    save_to_folder(train, TRAIN)
    save_to_folder(test, TEST)

    overlap = {p.stem for p in TRAIN.iterdir()} & {p.stem for p in TEST.iterdir()}
    boxes = [line.split()[0] for _, ann in data for line in ann]
    print(f"{len(data)} labelled photos: {len(train)} train, {len(test)} test, {len(overlap)} in both")
    print(f"boxes: {boxes.count('0')} plates, {boxes.count('1')} cars")
    if overlap:
        sys.exit(f"Train and test share photos: {sorted(overlap)[:5]}")


if __name__ == "__main__":
    main()
