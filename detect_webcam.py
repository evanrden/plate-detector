import sys
import cv2
import torch
import numpy as np
from pathlib import Path

# Add YOLOv5 directory to Python path
sys.path.append(r'C:\Users\LEGION\Downloads\scrapper\yolov5')

from models.common import DetectMultiBackend
from utils.general import non_max_suppression
from utils.plots import scale_coords
from utils.torch_utils import select_device

# Define the letterbox function
def letterbox(img, new_shape=(640, 640), color=(114, 114, 114), auto=True, scaleFill=False, scaleup=True):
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
        dw, dh = np.mod(dw, 32), np.mod(dh, 32)  # 32-pixel padding for stride 32 models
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

# Define scale_coords function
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
weights = r'runs/train/exp/weights/best.pt'  # Path to trained YOLO weights
device = select_device('0')  # Use 'cpu' for CPU or '0' for the first GPU
data = r'data.yaml'  # Path to dataset configuration file

# Load YOLO model
model = DetectMultiBackend(weights, device=device, data=data)
stride, names, pt = model.stride, model.names, model.pt

# Initialize webcam
cap = cv2.VideoCapture(0)  # Use 0 for the default webcam

# Check if the webcam is opened correctly
if not cap.isOpened():
    print("Error: Could not open webcam.")
    sys.exit()

print("Starting real-time detection... Press 'q' to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Error: Unable to read frame from webcam.")
        break

    # Preprocess the frame for YOLOv5
    img, _, _ = letterbox(frame, stride=stride, auto=True)
    img = img[:, :, ::-1].transpose(2, 0, 1)  # Convert BGR to RGB and HWC to CHW
    img = torch.from_numpy(img).to(device).float() / 255.0  # Normalize
    img = img.unsqueeze(0) if len(img.shape) == 3 else img  # Add batch dimension

    # Perform inference
    pred = model(img, augment=False, visualize=False)
    pred = non_max_suppression(pred, conf_thres=0.4, iou_thres=0.5)

    # Process detections
    for det in pred:
        if len(det):
            # Rescale boxes from YOLO format to image dimensions
            det[:, :4] = scale_coords(img.shape[2:], det[:, :4], frame.shape).round()

            for *xyxy, conf, cls in det:
                # Extract class name and confidence score
                label = f"{names[int(cls)]} {conf:.2f}"
                color = (0, 255, 0)  # Green color for bounding boxes
                # Draw bounding box and label on the frame
                cv2.rectangle(frame, (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3])), color, 2)
                cv2.putText(frame, label, (int(xyxy[0]), int(xyxy[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Display the frame with detections
    cv2.imshow('YOLOv5 Real-Time Detection', frame)

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
