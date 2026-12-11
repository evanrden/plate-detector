"""
Live license plate and car detection from a webcam, with the trained YOLOv5 model.

Usage:
    python detect_webcam.py                       # CPU, default webcam
    python detect_webcam.py --device 0            # first NVIDIA GPU
    python detect_webcam.py --source video.mp4    # a video file instead
    python detect_webcam.py --source car.jpg --save out.jpg --no-show
Press q to quit.
"""

import argparse
import os
import sys
from pathlib import Path

# PyTorch 2.6+ refuses to unpickle model files by default; YOLOv5 checkpoints are
# pickled Python objects. Only load weights you trained yourself or got from the
# project's own release page.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--weights", default=str(ROOT / "weights" / "best.pt"))
parser.add_argument("--yolov5", default=str(ROOT / "yolov5"), help="folder of the YOLOv5 code (see README)")
parser.add_argument("--device", default="cpu", help="'cpu', or a GPU number such as 0")
parser.add_argument("--source", default="0", help="webcam number or a video file")
parser.add_argument("--conf", type=float, default=0.4, help="minimum confidence to draw a box")
parser.add_argument("--save", help="also write the result here (.jpg for one frame, .mp4 for video)")
parser.add_argument("--no-show", action="store_true", help="don't open a window (with --save)")
parser.add_argument("--blur-plates", action="store_true", help="pixelate detected plates (for sharing screenshots)")
args = parser.parse_args()

# The YOLOv5 code isn't a pip package: import it from its folder
sys.path.append(args.yolov5)

from models.common import DetectMultiBackend  # noqa: E402
from utils.general import non_max_suppression  # noqa: E402
from utils.torch_utils import select_device  # noqa: E402

# Define the letterbox function
def letterbox(img, new_shape=(640, 640), color=(114, 114, 114), auto=True, scaleFill=False, scaleup=True, stride=32):
    """
    Resize and pad image to meet the specified shape while keeping the aspect ratio.
    """
    shape = img.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old) and padding
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:  # Only scale down, do not scale up
        r = min(r, 1.0)

    # Compute new unpadded dimensions
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    # Compute padding
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # width, height
    if auto:  # Minimum rectangle
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)  # pad to a multiple of the model's stride
    elif scaleFill:  # Stretch
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        r = new_shape[1] / shape[1], new_shape[0] / shape[0]

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # Resize
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)  # Add border
    return img, (r, r), (dw, dh)

# Map boxes from the resized model input back onto the original frame
# (YOLOv5 renamed its own version to scale_boxes, so it lives here)
def scale_coords(img1_shape, coords, img0_shape, ratio_pad=None):
    """
    Rescales coordinates from img1_shape to img0_shape.
    """
    if ratio_pad is None:  # Calculate from shapes
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])  # Gain  = old / new
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2  # Wh padding
    else:
        gain = ratio_pad[0]
        pad = ratio_pad[1]

    coords[:, [0, 2]] -= pad[0]  # x padding
    coords[:, [1, 3]] -= pad[1]  # y padding
    coords[:, :4] /= gain
    coords[:, [0, 2]] = coords[:, [0, 2]].clamp(0, img0_shape[1])  # Clip x
    coords[:, [1, 3]] = coords[:, [1, 3]].clamp(0, img0_shape[0])  # Clip y
    return coords

# Set paths and configurations
weights = args.weights
device = select_device(args.device)
data = str(ROOT / "data.yaml")  # class names

# Load YOLO model
model = DetectMultiBackend(weights, device=device, data=data)
stride, names, pt = model.stride, model.names, model.pt

# Initialize webcam
cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)

# Check if the webcam is opened correctly
if not cap.isOpened():
    print(f"Error: could not open {args.source}.")
    sys.exit()

print("Starting real-time detection... Press 'q' to quit.")

writer = None
frames = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        if frames == 0:
            print(f"Error: unable to read a frame from {args.source}.")
        break  # a video or photo simply ended
    frames += 1

    # Preprocess the frame for YOLOv5
    img, _, _ = letterbox(frame, stride=stride, auto=True)
    img = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1))  # BGR->RGB, HWC->CHW (torch needs it contiguous)
    img = torch.from_numpy(img).to(device).float() / 255.0  # Normalize
    img = img.unsqueeze(0) if len(img.shape) == 3 else img  # Add batch dimension

    # Perform inference
    pred = model(img, augment=False, visualize=False)
    pred = non_max_suppression(pred, conf_thres=args.conf, iou_thres=0.5)

    # Process detections
    for det in pred:
        if len(det):
            # Rescale boxes from YOLO format to image dimensions
            det[:, :4] = scale_coords(img.shape[2:], det[:, :4], frame.shape).round()

            for *xyxy, conf, cls in det:
                if args.blur_plates and names[int(cls)] == "plat":
                    x1, y1, x2, y2 = (int(v) for v in xyxy)
                    plate = frame[y1:y2, x1:x2]
                    if plate.size:
                        small = cv2.resize(plate, (6, 2), interpolation=cv2.INTER_AREA)  # unreadable at any size
                        frame[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
                # Extract class name and confidence score
                label = f"{names[int(cls)]} {conf:.2f}"
                color = (0, 255, 0)  # Green color for bounding boxes
                # Draw bounding box and label on the frame
                cv2.rectangle(frame, (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3])), color, 2)
                cv2.putText(frame, label, (int(xyxy[0]), int(xyxy[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    if args.save and args.save.lower().endswith((".jpg", ".jpeg", ".png")):
        cv2.imwrite(args.save, frame)  # last frame wins
    elif args.save:
        if writer is None:
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, frame.shape[1::-1])
        writer.write(frame)

    if not args.no_show:
        # Display the frame with detections
        cv2.imshow('YOLOv5 Real-Time Detection', frame)

        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Release resources
cap.release()
if writer is not None:
    writer.release()
cv2.destroyAllWindows()
if args.save and frames:
    print(f"Saved {args.save} ({frames} frame{'s' if frames > 1 else ''})")
