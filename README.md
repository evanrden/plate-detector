# Indonesian License Plate Detector

Finds cars and their license plates in photos and live webcam video. A YOLOv5 model trained on
Indonesian street photos that I collected from the web and labelled by hand. (Group project, November 2024;
my part was the data: collecting, labelling, converting and training. Retrained in December
2026 after I found the test set was leaking, see below.)

![Detections on test photos the model never trained on (plates pixelated)](results/demo.jpg)

**On 142 test photos it never saw in training:** precision 0.92, recall 0.85, mAP@0.5 0.91.
For plates alone: precision 0.93, recall 0.88.

## The data

- **709 photos** of Indonesian cars that I collected from the web: different regions, angles and
  lighting, day and night.
- **666 of them labelled** in LabelImg with **922 plate boxes and 1,223 car boxes**.
- Those 666 photos come from **456 different sources**: many were downloaded more than once
  (re-cropped, watermarked, put in a collage) or are frames of the same dashcam video.
- Split 80/20 by source, so all copies of a photo are on the same side: **524 for training,
  142 for testing**.

The photos themselves are not in this repository (they were collected from the web, and many
show real plate numbers). `groups.csv` lists which photos share a source.

## Results

YOLOv5s (the small model, starting from the COCO weights), 640 px, 50 epochs, on an RTX 4090
laptop GPU (about 4 minutes).

| | photos | precision | recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|
| all | 142 | 0.92 | 0.85 | 0.91 | 0.59 |
| plate | 142 (195 plates) | 0.93 | 0.88 | 0.93 | 0.54 |
| car | 142 (262 cars) | 0.90 | 0.82 | 0.90 | 0.64 |

![Training curves](results/training.png)

The box positions are less exact than the detections themselves (mAP@0.5:0.95 0.59): the model
finds the plate, but the box edges are often a few pixels off, which matters if the next step is
reading the characters.

## Two leaks, and how I found them

The first results (November 2024) said mAP@0.5 0.84. When I came back to the project two years
later, the test set turned out to be leaking twice:

1. **The same files in train and test.** The first split (the notebook in the git history)
   never emptied its output folders, and it was run on three days with a growing set of photos.
   144 of the 210 test photos were also training photos. `prepare_dataset.py` now empties both
   folders and stops if any file is on both sides.
2. **The same photo under different names.** With that fixed, a new model scored 0.94, which
   was suspicious. Comparing every photo with every other one showed 319 photos that are copies
   of another: re-crops, recompressed or watermarked versions, collages, and frames of one video.
   File names don't reveal this and "do they look alike" scores don't either (two different
   black Hondas look alike too), so `find_duplicates.py` matches small details between photos
   (ORB keypoints) and keeps pairs where 50 or more of them fit one consistent geometric mapping.
   I set the threshold by looking at pairs around it: every pair from 12 to 45 matches was a
   different photo, every pair from 50 up was the same one.

| split | test photos | epochs | mAP@0.5 | |
|---|---|---|---|---|
| November 2024, leftover files | 210 | 14 of 50 | 0.84 | leaks (1) and (2) |
| files kept apart | 133 | 50 | 0.94 | leak (2) |
| **copies kept apart** | **142** | **50** | **0.91** | honest |

The November number was low for another reason: that run stopped after 14 of its 50 epochs.

## Run it

Needs Python 3.10 or newer. The commands are for a bash-style shell; on Windows see the
training step for `cmd` and PowerShell.

```bash
# 1. YOLOv5 itself (the version this was trained with), its requirements (incl. PyTorch),
#    then this repo's own (OpenCV, NumPy, pandas, matplotlib)
git clone https://github.com/ultralytics/yolov5 yolov5
git -C yolov5 checkout 1435a8ee
pip install -r yolov5/requirements.txt
pip install -r requirements.txt

# 2. Put photos + LabelImg .xml files in data/raw/, then group the copies and split
python find_duplicates.py      # writes groups.csv (about 8-20 minutes for 666 photos)
python prepare_dataset.py      # data/train and data/test (empties both first)
python check_duplicates.py     # quick second check: 0 lookalikes across the split

# 3. Train (PyTorch 2.6+ needs the variable to load YOLOv5's starting weights)
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python yolov5/train.py --data data.yaml --weights yolov5s.pt --img 640 --batch 16 --epochs 50

# 4. Detection. The trained model goes in weights/best.pt (your own run, or the Releases page)
python detect_webcam.py                          # webcam, CPU; q to quit
python detect_webcam.py --device 0               # on an NVIDIA GPU
python detect_webcam.py --source car.jpg --save out.jpg --no-show --blur-plates
```

The same training command on Windows:

```bat
:: cmd
set TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
python yolov5/train.py --data data.yaml --weights yolov5s.pt --img 640 --batch 16 --epochs 50
```

```powershell
# PowerShell
$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
python yolov5/train.py --data data.yaml --weights yolov5s.pt --img 640 --batch 16 --epochs 50
```

Every script prints its usage with `--help`.

### Trained weights

[Releases](https://github.com/evanrden/plate-detector/releases) has the trained model as
`best.pt`; put it in `weights/`. Use **v2-december-2026**, the model whose numbers are above.
The v1 weights (November 2024) came from the leaky split described above and are superseded
by v2. YOLOv5 weights are pickled Python objects, so only load files you trained yourself or
got from this repository's Releases page.

## Files

```
find_duplicates.py   groups photos that come from the same source (groups.csv)
prepare_dataset.py   LabelImg XML -> YOLO labels, 80/20 split by source, overlap check
check_duplicates.py  quick lookalike check between train and test
detect_webcam.py     detection on a webcam, video or photo; can save and pixelate plates
data.yaml            dataset config for YOLOv5: 2 classes, plat (plate) and mobil (car)
make_chart.py        training chart from a results.csv
results/             the final run: per-epoch scores, settings, confusion matrix, PR curve
results/november-2024/  the original run, for comparison
```

YOLOv5 is made by Ultralytics (AGPL-3.0) and is not included here; step 1 downloads it.

## Licence

[AGPL-3.0](LICENSE). Parts of `detect_webcam.py` (the `letterbox` and `scale_coords`
functions) are adapted from YOLOv5, and the weights were trained with it. YOLOv5 is by
[Ultralytics](https://github.com/ultralytics/yolov5).
