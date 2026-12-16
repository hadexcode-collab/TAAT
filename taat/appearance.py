"""Small appearance descriptor: HSV colour histogram of the box crop (frame pixels)."""
import cv2
import numpy as np


def describe(frame_bgr: np.ndarray, box) -> np.ndarray | None:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    hsv = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 4], [0, 180, 0, 256]).ravel()
    return (hist / max(float(hist.sum()), 1e-9)).astype(np.float32)


def distance(a, b) -> float | None:
    """Bhattacharyya distance in [0, 1]; None if either descriptor is missing."""
    if a is None or b is None:
        return None
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))
