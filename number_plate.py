import re
from typing import Optional, Tuple

import cv2
import numpy as np
import easyocr

from config import config


class NumberPlateRecognizer:
    def __init__(self):
        self.reader = easyocr.Reader(
            list(config.ocr.lang_list),
            gpu=config.ocr.gpu,
        )

    def _preprocess_crop(self, crop):
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 11, 17, 17)
        gray = cv2.equalizeHist(gray)
        return gray

    def extract_plate_text(self, frame, vehicle_bbox: Tuple[float, float, float, float]) -> Optional[str]:
        """
        Heuristic: run OCR on lower-middle part of vehicle bounding box.
        Returns best-looking license-like text if found.
        """
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = map(int, vehicle_bbox)

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w - 1, x2)
        y2 = min(h - 1, y2)

        if x2 <= x1 or y2 <= y1:
            return None

        crop = frame[y1:y2, x1:x2].copy()
        if crop.size == 0:
            return None

        ch = crop.shape[0]
        y_start = int(ch * 0.4)
        roi = crop[y_start:, :]

        roi = self._preprocess_crop(roi)

        try:
            results = self.reader.readtext(roi, detail=0)
        except Exception:
            return None

        if not results:
            return None

        def looks_like_plate(text: str) -> bool:
            text = text.strip().upper().replace(" ", "")
            if len(text) < 5 or len(text) > 12:
                return False
            return bool(re.match(r"^[A-Z0-9-]+$", text))

        candidates = [t.strip().upper() for t in results if looks_like_plate(t)]
        if not candidates:
            return None

        candidates.sort(key=lambda s: -len(s))
        return candidates[0]

