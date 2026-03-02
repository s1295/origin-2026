import os
import math
import cv2
from datetime import datetime
from typing import Tuple, List


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def current_timestamp_str() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def compute_speed(p1: Tuple[float, float], p2: Tuple[float, float], dt: float) -> float:
    if dt <= 0:
        return 0.0
    return euclidean_distance(p1, p2) / dt


class IncidentRecorder:
    """
    Helper to store incident images and short clips.
    """

    def __init__(self, evidence_dir: str, clip_seconds: int = 5, fps: int = 25):
        ensure_dir(evidence_dir)
        self.evidence_dir = evidence_dir
        self.clip_seconds = clip_seconds
        self.fps = fps

    def save_incident_image(self, frame) -> str:
        ts = current_timestamp_str()
        path = os.path.join(self.evidence_dir, f"incident_{ts}.jpg")
        cv2.imwrite(path, frame)
        return path

    def save_incident_clip(self, frames: List, frame_size: Tuple[int, int]) -> str:
        ts = current_timestamp_str()
        path = os.path.join(self.evidence_dir, f"incident_{ts}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(path, fourcc, self.fps, frame_size)
        for f in frames[-self.clip_seconds * self.fps :]:
            out.write(f)
        out.release()
        return path

