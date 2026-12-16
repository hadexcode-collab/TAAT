"""Phase 1: SegFormer-B0 road segmentation on N evenly spaced frames + temporal road mask."""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taat.road_mask import aggregate_road_mask, mask_stats  # noqa: E402
from taat.segmentation import MODEL_ID, ROAD, SIDEWALK, VEHICLE_IDS, RoadSegmenter, pick_device  # noqa: E402
from taat.video import sample_frames, video_info  # noqa: E402
from taat.viz import overlay_labels, overlay_mask  # noqa: E402


def self_check() -> None:
    """Tiny assert-based check of the occlusion-aware vote."""
    car = VEHICLE_IDS[2]
    maps = [np.full((100, 100), ROAD, np.uint8) for _ in range(3)]
    maps[0][:50] = car          # top half occluded in one frame -> still road
    for m in maps:
        m[:, 40:60] = SIDEWALK  # central strip (wider than the 15px kernel) never road
    mask, ratio = aggregate_road_mask(maps, min_area_frac=0.0)
    assert ratio[10, 20] == 1.0 and ratio[10, 50] == 0.0
    assert mask[10, 20] == 255 and mask[10, 50] == 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="data/AMAT_input10.mp4")
    ap.add_argument("--out", default="outputs/phase1")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--cpu-benchmark", action="store_true", help="also time the same frames on CPU")
    args = ap.parse_args()
    self_check()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    info = video_info(args.video)
    frames = sample_frames(args.video, args.n)

    t_load = time.perf_counter()
    seg = RoadSegmenter(pick_device())
    load_s = time.perf_counter() - t_load
    seg.predict(cv2.cvtColor(frames[0][1], cv2.COLOR_BGR2RGB))  # warm-up (MPS kernel compile), not timed

    labels, times, per_frame = [], [], []
    for idx, frame in frames:
        lab, dt = seg.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        labels.append(lab)
        times.append(dt)
        cv2.imwrite(str(out / f"frame_{idx:04d}.png"), frame)
        cv2.imwrite(str(out / f"seg_overlay_{idx:04d}.png"), overlay_labels(frame, lab))
        classes, counts = np.unique(lab, return_counts=True)
        top = sorted(zip(counts.tolist(), classes.tolist()), reverse=True)[:6]
        per_frame.append({
            "frame_index": idx, "seconds": round(dt, 4),
            "road_fraction": round(float((lab == ROAD).mean()), 4),
            "vehicle_fraction": round(float(np.isin(lab, VEHICLE_IDS).mean()), 4),
            "top_classes": {seg.id2label[c]: round(n / lab.size, 4) for n, c in top},
        })

    mask, ratio = aggregate_road_mask(labels)
    cv2.imwrite(str(out / "road_mask.png"), mask)
    cv2.imwrite(str(out / "road_ratio_heatmap.png"),
                cv2.applyColorMap((ratio * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS))
    cv2.imwrite(str(out / "road_mask_overlay.png"), overlay_mask(frames[len(frames) // 2][1], mask))

    cpu_times = None
    if args.cpu_benchmark and seg.device.type != "cpu":
        cpu = RoadSegmenter(torch.device("cpu"))
        cpu.predict(cv2.cvtColor(frames[0][1], cv2.COLOR_BGR2RGB))
        cpu_times = [cpu.predict(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))[1] for _, f in frames]

    report = {
        "video": {"path": args.video, **info},
        "hardware": {"machine": platform.machine(), "processor": platform.processor(),
                     "python": platform.python_version(), "torch": torch.__version__,
                     "device": str(seg.device)},
        "model": MODEL_ID,
        "model_load_seconds": round(load_s, 2),
        "inference_seconds_per_frame": {"mean": round(float(np.mean(times)), 4),
                                        "min": round(float(np.min(times)), 4),
                                        "max": round(float(np.max(times)), 4),
                                        "note": "after 1 warm-up frame; includes preprocessing, "
                                                "upsampling to 1280x720 and argmax"},
        "cpu_inference_seconds_per_frame": None if cpu_times is None else {
            "mean": round(float(np.mean(cpu_times)), 4), "min": round(float(np.min(cpu_times)), 4),
            "max": round(float(np.max(cpu_times)), 4)},
        "frames": per_frame,
        "aggregated_mask": mask_stats(mask),
    }
    (out / "phase1_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
