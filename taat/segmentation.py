"""Pretrained SegFormer-B0 (Cityscapes) semantic segmentation wrapper."""
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

MODEL_ID = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"

# Cityscapes train IDs used downstream.
ROAD, SIDEWALK = 0, 1
VEGETATION, TERRAIN = 8, 9
VEHICLE_IDS = (11, 12, 13, 14, 15, 16, 17, 18)  # person, rider, car, truck, bus, train, motorcycle, bicycle


def pick_device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


class RoadSegmenter:
    def __init__(self, device: torch.device | None = None):
        self.device = device or pick_device()
        self.processor = SegformerImageProcessor.from_pretrained(MODEL_ID)
        self.model = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID).to(self.device).eval()
        self.id2label = self.model.config.id2label

    @torch.inference_mode()
    def predict(self, frame_rgb: np.ndarray, hires: bool = False) -> tuple[np.ndarray, float]:
        """Return (HxW uint8 class map at input resolution, wall-clock seconds incl. pre/post-processing).

        hires=False: processor default (squash to 512x512). hires=True: native resolution, aspect kept.
        """
        h, w = frame_rgb.shape[:2]
        _sync(self.device)
        t0 = time.perf_counter()
        inputs = self.processor(images=frame_rgb, do_resize=not hires, return_tensors="pt").to(self.device)
        logits = self.model(**inputs).logits  # (1, 19, H/4, W/4) of the resized input
        logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
        labels = logits.argmax(dim=1)[0].to(torch.uint8).cpu().numpy()
        _sync(self.device)
        return labels, time.perf_counter() - t0
