from typing import List, Dict, Any

from deep_sort_realtime.deepsort_tracker import DeepSort

from config import config


class ObjectTracker:
    """
    Wrapper around deep-sort-realtime tracker.
    """

    def __init__(self):
        self.tracker = DeepSort(
            max_age=config.tracking.max_age,
            n_init=config.tracking.n_init,
            max_cosine_distance=config.tracking.max_cosine_distance,
            nn_budget=config.tracking.nn_budget,
            nms_max_overlap=1.0,
        )

    def update(self, frame, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Update tracker with current frame detections.
        detections: list of dicts from ObjectDetector.detect
        Returns list of active tracks as dicts:
        - track_id
        - bbox (x1,y1,x2,y2)
        - label_type ("person"/"vehicle"/"other")
        - class_name
        - conf
        - centroid (cx, cy)
        """
        ds_inputs = []
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            conf = det["conf"]
            label_type = det["label_type"]
            ds_inputs.append(
                [ [x1, y1, x2, y2], conf, label_type ]
            )

        tracks_out = self.tracker.update_tracks(ds_inputs, frame=frame)

        tracked_objects: List[Dict[str, Any]] = []
        for t in tracks_out:
            if not t.is_confirmed():
                continue

            track_id = t.track_id
            ltrb = t.to_ltrb()
            x1, y1, x2, y2 = ltrb
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            label_type = t.get_det_class() or "other"

            # Find corresponding detection confidence / class name (best-effort)
            conf = 0.0
            class_name = label_type
            for det in detections:
                bx1, by1, bx2, by2 = det["bbox"]
                if abs(bx1 - x1) < 5 and abs(by1 - y1) < 5:
                    conf = det["conf"]
                    class_name = det["class_name"]
                    break

            tracked_objects.append(
                {
                    "track_id": track_id,
                    "bbox": (x1, y1, x2, y2),
                    "label_type": label_type,
                    "class_name": class_name,
                    "conf": conf,
                    "centroid": (cx, cy),
                }
            )

        return tracked_objects

