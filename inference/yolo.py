"""YOLO inference layer."""

from ultralytics import YOLO

from engines.types import Detection

_model = None


def load_model(model_name: str = "yolov8n.pt") -> None:
    """Load the YOLO model once."""
    global _model
    if _model is None:
        _model = YOLO(model_name)


def detect_image(image_path: str) -> list[Detection]:
    """Run YOLO on an image and return VIGIL Detection objects."""
    if _model is None:
        load_model()

    results = _model(
    image_path,
    conf=0.05,
    imgsz=1280,
)
    boxes = results[0].boxes
    names = results[0].names

    detections: list[Detection] = []

    for box in boxes:
        cls = int(box.cls.item())
        conf = float(box.conf.item())
        x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())

        detections.append(
            Detection(
                label=names[cls],
                confidence=conf,
                bbox=(x1, y1, x2, y2),
            )
        )

    return detections

import cv2


def detect_video(video_path: str, frame_stride: int = 30) -> list[tuple[int, list[Detection]]]:
    """Run YOLO on a video and return detections for sampled frames."""
    if _model is None:
        load_model()

    cap = cv2.VideoCapture(video_path)
    results = []

    frame_index = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_index % frame_stride == 0:
            prediction = _model(frame)
            boxes = prediction[0].boxes
            names = prediction[0].names

            detections: list[Detection] = []

            for box in boxes:
                cls = int(box.cls.item())
                conf = float(box.conf.item())
                x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())

                detections.append(
                    Detection(
                        label=names[cls],
                        confidence=conf,
                        bbox=(x1, y1, x2, y2),
                    )
                )

            results.append((frame_index, detections))

        frame_index += 1

    cap.release()
    return results