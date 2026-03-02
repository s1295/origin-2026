from typing import List, Dict, Any

import os
import cv2
from ultralytics import YOLO

from config import config


PERSON_CLASS_ID = 0
VEHICLE_CLASS_IDS = {2, 3, 5, 7}  # car, motorcycle, bus, truck for COCO


class ObjectDetector:
    def __init__(self):
        model_path = config.model.yolo_model_path
        # If the configured path does not exist, fall back to the basename
        # so ultralytics can auto-download official weights like "yolov8n.pt".
        if not os.path.exists(model_path):
            model_path = os.path.basename(model_path)
        self.model = YOLO(model_path)
        self.device = config.model.device
        self.conf = config.model.conf_threshold
        self.iou = config.model.iou_threshold

    def detect(self, frame) -> List[Dict[str, Any]]:
        """
        Run YOLOv8 on a single frame.
        Returns a list of dicts with keys:
        - bbox: (x1, y1, x2, y2)
        - conf: float
        - class_id: int
        - class_name: str
        - label_type: "person" | "vehicle" | "other"
        """
        # Ensure BGR (OpenCV default)
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.model(
            img,
            device=self.device,
            conf=self.conf,
            iou=self.iou,
            verbose=False,
        )

        detections: List[Dict[str, Any]] = []
        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0].item())
                class_id = int(box.cls[0].item())
                class_name = self.model.names.get(class_id, str(class_id))

                if class_id == PERSON_CLASS_ID:
                    label_type = "person"
                elif class_id in VEHICLE_CLASS_IDS:
                    label_type = "vehicle"
                else:
                    label_type = "other"

                detections.append(
                    {
                        "bbox": (x1, y1, x2, y2),
                        "conf": conf,
                        "class_id": class_id,
                        "class_name": class_name,
                        "label_type": label_type,
                    }
                )

        return detections

