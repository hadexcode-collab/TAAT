"""Phase 3 step 1: benchmark YOLO11n / YOLO11s / RT-DETR-R18 full-frame on the same frames (MPS).

Usage: .venv/bin/python scripts/phase3_benchmark.py data/AMAT_input10.mp4 data/TAAT_intersection_10fps.mp4
Writes outputs/phase3/benchmark/{benchmark.json, detections.json, <video>_<frame>_<model>.jpg}
"""
import argparse
import json
import platform
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taat.adaptive import class_aware_nms, detect_tiles, uniform_tiles  # noqa: E402
from taat.detection import CLASS_NAMES, TARGET_CLASSES, _sync, load_detector, timed_detect  # noqa: E402
from taat.video import sample_frames  # noqa: E402
from taat.viz import draw_detections  # noqa: E402

RUNS = [("yolo11n", 640), ("yolo11s", 640), ("rtdetr_r18", 640), ("yolo11n", 1280), ("yolo11s", 1280),
        ("yolo11n", "tiles3x3"), ("yolo11s", "tiles3x3"), ("rtdetr_r18", "tiles3x3")]


def run_tiled(det, frame):
    """Selection probe: full frame + uniform 3x3 tiles (each ~1.5x native at 640 input), class-aware merge."""
    import time
    _sync(det.device)
    t = time.perf_counter()
    h, w = frame.shape[:2]
    full = det.detect([frame], 640)[0]
    tiles = detect_tiles(det, frame, uniform_tiles(w, h, 3, 3), 640, 0.05)[:, :6]
    out = class_aware_nms(np.vstack([full, tiles]))
    _sync(det.device)
    return [out], time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--out", default="outputs/phase3/benchmark")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frames = [(Path(v).stem, i, f) for v in args.videos for i, f in sample_frames(v, args.n)]
    dets_all, bench = {}, {"device": "mps", "machine": platform.machine(), "frames": [[v, i] for v, i, _ in frames],
                           "runs": {}}
    models = {}
    for name, imgsz in RUNS:
        key = f"{name}@{imgsz}"
        try:
            det = models.get(name) or load_detector(name)
            models[name] = det
            run = (lambda f: run_tiled(det, f)) if imgsz == "tiles3x3" else (lambda f: timed_detect(det, [f], imgsz))
            for _, _, f in frames[:3] + frames[-3:]:  # warm-up (MPS kernel compile / allocator), not timed
                run(f)
            times, per = [], {}
            for v, i, f in frames:
                d, dt = run(f)
                times.append(dt)
                per[f"{v}:{i}"] = d[0].round(2).tolist()
                tgt = d[0][(d[0][:, 4] >= 0.25) & np.isin(d[0][:, 5], TARGET_CLASSES)]
                if imgsz in (640, "tiles3x3"):
                    cv2.imwrite(str(out / f"{v}_{i:04d}_{name}{'' if imgsz == 640 else '_' + imgsz}.jpg"), draw_detections(f, d[0], names=CLASS_NAMES))
            dets_all[key] = per
            bench["runs"][key] = {"status": "ok", "ms_per_frame": {"mean": round(1000 * float(np.mean(times)), 1),
                                                                   "median": round(1000 * float(np.median(times)), 1),
                                                                   "max": round(1000 * float(np.max(times)), 1)},
                                  "fps": round(1 / float(np.mean(times)), 1)}
        except Exception as e:  # document incompatibility, continue
            bench["runs"][key] = {"status": f"failed: {type(e).__name__}: {e}"}
        print(key, bench["runs"][key])
    (out / "benchmark.json").write_text(json.dumps(bench, indent=2))
    (out / "detections.json").write_text(json.dumps(dets_all))


if __name__ == "__main__":
    main()
