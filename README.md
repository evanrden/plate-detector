# Indonesian License Plate Detector

Finds cars and their license plates in photos and live webcam video. A YOLOv5 model trained on
Indonesian street photos that I collected and labelled by hand. (Group project, November 2024;
my part was the data: collecting, labelling, converting and training.)

![Training curves](results/training.png)

## The data

- **709 photos** of Indonesian cars, collected from the web: different regions, angles and
  lighting.
- **666 of them labelled** in LabelImg with **922 plate boxes and 1,223 car boxes**. Photos
  without a usable label were left out.
- `prepare_dataset.py` turns the LabelImg `.xml` files into YOLO's format (class, centre x,
  centre y, width, height, all scaled 0–1) and splits the photos 80/20: **533 for training,
  133 for testing**.

The photos themselves are not in this repository (they were collected from the web, and many
show real plate numbers).

## Results, and a mistake I found later

The best run (`results/`) trained YOLOv5s (the small model, starting from the COCO weights) at
640 px. It was set to 50 epochs and stopped after 14:

| | precision | recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| last epoch | 0.90 | 0.75 | 0.84 | 0.47 |

**These numbers are too optimistic.** When I went back to the project I found that 144 of the
210 test photos were also in the training set: the first version of the split (the notebook in
the git history) didn't empty its output folders, and it was run on three different days with a
growing set of photos, so old files stayed behind. Testing a model on photos it trained on
overstates how well it works on new ones.

`prepare_dataset.py` now empties both folders first and checks that no photo is in both
(it prints `0 in both`). The next step is to retrain on that clean split to get honest numbers.

## Run it

```bash
# 1. YOLOv5 itself (the version this was trained with)
git clone https://github.com/ultralytics/yolov5 yolov5
git -C yolov5 checkout 1435a8ee
pip install -r yolov5/requirements.txt

# 2. Put photos + LabelImg .xml files in data/raw/, then build the train/test split
python prepare_dataset.py

# 3. Train
python yolov5/train.py --data data.yaml --weights yolov5s.pt --img 640 --batch 16 --epochs 50

# 4. Live detection from the webcam (q to quit). Your own model is in
#    yolov5/runs/train/exp/weights/; the November model is on the Releases page.
#    Either goes in weights/best.pt
python detect_webcam.py                 # on the CPU
python detect_webcam.py --device 0      # on an NVIDIA GPU
```

`make_chart.py` redraws `results/training.png` from `results/results.csv`.

## Files

```
prepare_dataset.py   LabelImg XML -> YOLO labels, clean 80/20 split, overlap check
detect_webcam.py     live detection with OpenCV: boxes and confidence on each frame
data.yaml            dataset config for YOLOv5: 2 classes, plat (plate) and mobil (car)
make_chart.py        training chart from results.csv
results/             the training run: per-epoch scores, settings, label statistics
```

YOLOv5 is made by Ultralytics (AGPL-3.0) and is not included here; step 1 downloads it.
