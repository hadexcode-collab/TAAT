"""Pretrained COCO vehicle detectors behind one interface.

detect(images_bgr, imgsz) -> list of (N, 6) float arrays [x1, y1, x2, y2, score, coco_class] in the
coordinates of each input image. No tracking, no training.
"""
import time
from pathlib import Path

import numpy as np
import torch

PERSON, BICYCLE, CAR, MOTORCYCLE, BUS, TRUCK = 0, 1, 2, 3, 5, 7
TARGET_CLASSES = (BICYCLE, MOTORCYCLE)                 # what TAAT tracks
CONTEXT_CLASSES = (PERSON, CAR, BUS, TRUCK)            # kept as occlusion / scene evidence
KEEP_CLASSES = TARGET_CLASSES + CONTEXT_CLASSES
CLASS_NAMES = {PERSON: "person", BICYCLE: "bicycle", CAR: "car", MOTORCYCLE: "motorcycle", BUS: "bus", TRUCK: "truck"}
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def default_device() -> str:
    """MPS on Apple Silicon, CPU otherwise (assignment: run locally on MPS or CPU)."""
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _sync(device):
    if device == "mps":
        torch.mps.synchronize()


class YoloDetector:
    """Ultralytics YOLO11 (weights from models/, fetched from the Ultralytics Hugging Face repo)."""

    def __init__(self, name: str, device: str | None = None):
        device = device or default_device()
        from ultralytics import YOLO
        self.name, self.device = name, device
        self.model = YOLO(str(MODELS_DIR / f"{name}.pt"))

    def detect(self, images: list, imgsz: int = 640, conf: float = 0.05) -> list[np.ndarray]:
        res = self.model.predict(images, imgsz=imgsz, conf=conf, device=self.device, classes=list(KEEP_CLASSES),
                                 verbose=False)
        out = []
        for r in res:
            b = r.boxes
            out.append(np.hstack([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None],
                                  b.cls.cpu().numpy()[:, None]]).astype(np.float32) if len(b) else np.zeros((0, 6), np.float32))
        return out


class RTDetrDetector:
    """RT-DETR-R18 (PekingU/rtdetr_r18vd via transformers). Processor squashes to 640x640 (its training regime)."""

    def __init__(self, device: str | None = None):
        device = device or default_device()
        from transformers import RTDetrForObjectDetection, RTDetrImageProcessor
        self.name, self.device = "rtdetr_r18", device
        self.proc = RTDetrImageProcessor.from_pretrained("PekingU/rtdetr_r18vd")
        self.model = RTDetrForObjectDetection.from_pretrained("PekingU/rtdetr_r18vd").to(device).eval()

    @torch.inference_mode()
    def detect(self, images: list, imgsz: int = 640, conf: float = 0.05) -> list[np.ndarray]:
        rgb = [np.ascontiguousarray(im[..., ::-1]) for im in images]
        inp = self.proc(images=rgb, size={"height": imgsz, "width": imgsz}, return_tensors="pt").to(self.device)
        out = self.model(**inp)
        res = self.proc.post_process_object_detection(out, target_sizes=[im.shape[:2] for im in images], threshold=conf)
        dets = []
        for r in res:
            d = np.hstack([r["boxes"].cpu().numpy(), r["scores"].cpu().numpy()[:, None],
                           r["labels"].cpu().numpy()[:, None]]).astype(np.float32)
            dets.append(d[np.isin(d[:, 5], KEEP_CLASSES)])
        return dets


def load_detector(name: str, device: str | None = None):
    return RTDetrDetector(device) if name == "rtdetr_r18" else YoloDetector(name, device)


def timed_detect(det, images, imgsz=640, conf=0.05):
    _sync(det.device)
    t = time.perf_counter()
    out = det.detect(images, imgsz, conf)
    _sync(det.device)
    return out, time.perf_counter() - t
