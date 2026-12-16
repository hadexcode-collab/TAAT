"""Phase 3: full-frame vs topology-aware adaptive detection on whole videos, with detection caches.

Usage: .venv/bin/python scripts/phase3_detect.py data/AMAT_input10.mp4 [data/TAAT_intersection_10fps.mp4 ...]
Needs Phase 2 outputs (outputs/phase2/<video>/). Writes outputs/phase3/<video>/.
The full-frame pass is the first stage of the adaptive pass, so both are measured in one run:
  full-only cost = full stage; adaptive cost = full + motion + tiles + merge.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taat.adaptive import (SizeModel, class_aware_nms, detect_tiles, dynamic_tiles, plan_tiles,  # noqa: E402
                           size_tier, uniform_tiles)
from taat.config import DETECTION_CONFIG  # noqa: E402
from taat.detection import (CLASS_NAMES, CONTEXT_CLASSES, TARGET_CLASSES, _sync, load_detector)  # noqa: E402
from taat.reliability import road_prior  # noqa: E402
from taat.video import MotionReference, sample_frames, video_info  # noqa: E402
from taat.viz import draw_detections  # noqa: E402

TIER_NAMES = ["tiny", "small", "medium", "large"]


def map_tile(tile, H_ref_to_frame, w, h):
    if H_ref_to_frame is None:
        return list(tile)
    x1, y1, x2, y2 = tile
    c = cv2.perspectiveTransform(np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2), H_ref_to_frame)
    c = c.reshape(-1, 2)
    return [int(max(0, c[:, 0].min())), int(max(0, c[:, 1].min())), int(min(w, c[:, 0].max())), int(min(h, c[:, 1].max()))]


def to_ref(dets, H):
    if H is None or not len(dets):
        return dets
    d = dets.copy()
    for cols in ((0, 1), (2, 3)):
        d[:, cols] = cv2.perspectiveTransform(d[:, cols].reshape(-1, 1, 2).astype(np.float32), H).reshape(-1, 2)
    return d


def calibrate(det, video, cfg, motion):
    """Observed box sizes: full frame + uniform probe tiles on a few frames (reference coordinates)."""
    boxes = []
    for _, f in sample_frames(video, cfg["calib_frames"]):
        h, w = f.shape[:2]
        H = motion.homography(f)[0] if motion else None
        full = det.detect([f], cfg["imgsz"])[0]
        tiles = detect_tiles(det, f, uniform_tiles(w, h, *cfg["calib_probe_grid"]), cfg["imgsz"], 0.05)[:, :6]
        d = class_aware_nms(np.vstack([full, tiles]), cfg["nms_iou"], cfg["nms_ioa"])
        d = d[np.isin(d[:, 5], TARGET_CLASSES) & (d[:, 4] >= 0.3)]
        boxes.append(to_ref(d, H))
    boxes = np.vstack(boxes) if boxes else np.zeros((0, 6))
    size = SizeModel.fit(boxes, cfg["size_model_min_boxes"], "observed: full frame + 3x3 probe tiles")
    if size is None:  # shortcut: constant fallback; upgrade if a scene yields < min boxes (e.g. road-width prior)
        size = SizeModel(source=f"default (only {len(boxes)} target boxes observed)")
    small = boxes[size_tier(boxes, cfg["size_tiers_px"]) <= 1]
    return size, boxes, np.c_[(small[:, 0] + small[:, 2]) / 2, (small[:, 1] + small[:, 3]) / 2]


def draw_regions(bg, prior, size, calib_boxes, tiles, plan, cfg):
    h, w = prior.shape
    s_full = cfg["imgsz"] / max(h, w)
    need = np.clip((2 * cfg["min_eff_px"] - size.height(np.arange(h)) * s_full) / cfg["min_eff_px"], 0, 1)
    heat = cv2.applyColorMap((255 * prior * need[:, None]).astype(np.uint8), cv2.COLORMAP_INFERNO)
    out = cv2.addWeighted(bg, 0.5, heat, 0.5, 0)
    for x1, y1, x2, y2, *_ in calib_boxes:
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 1)
    for t, inf in zip(tiles, plan["tiles"]):
        cv2.rectangle(out, tuple(t[:2]), tuple(t[2:]), (255, 255, 0), 2)
        c = inf["core"]
        cv2.rectangle(out, tuple(c[:2]), tuple(c[2:]), (255, 255, 0), 1, cv2.LINE_4)
        cv2.putText(out, f"x{inf['zoom_vs_native']} gain {inf['gain_frac']:.2f}", (t[0] + 4, t[1] + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
    for y in range(40, h, 80):
        cv2.putText(out, f"h~{float(size.height(y)):.0f}px", (w - 95, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    lines = ["heat = road prior x zoom need (from size model)", "green = observed target boxes (calibration)",
             "cyan = static tiles (thin = core, thick = with context margin)"]
    for i, t in enumerate(lines):
        cv2.putText(out, t, (10, 20 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def summarize(frames, key, cfg):
    tiers = {n: 0 for n in TIER_NAMES}
    cls = {CLASS_NAMES[c]: 0 for c in TARGET_CLASSES + CONTEXT_CLASSES}
    for f in frames:
        d = np.array(f[key], np.float32).reshape(-1, 7)
        d = d[d[:, 4] >= cfg["display_conf"]]
        for c in np.unique(d[:, 5]).astype(int):
            cls[CLASS_NAMES[c]] += int((d[:, 5] == c).sum())
        t = d[np.isin(d[:, 5], TARGET_CLASSES)]
        for k, n in zip(*np.unique(size_tier(t, cfg["size_tiers_px"]), return_counts=True)):
            tiers[TIER_NAMES[k]] += int(n)
    return {"targets_by_size_tier": tiers, "by_class": cls,
            "note": f"counts over all frames at score >= {cfg['display_conf']}; counts are not accuracy"}


def process(video, cfg, det, out_root):
    name = Path(video).stem
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    p2 = Path("outputs/phase2") / name
    state = cv2.imread(str(p2 / "uncertainty_states.png"), cv2.IMREAD_UNCHANGED)
    prior = road_prior(state)
    unstable = json.loads((p2 / "phase2_report.json").read_text())["camera_stability"]["unstable_registered"]
    info = video_info(video)
    w, h = info["width"], info["height"]
    cap = cv2.VideoCapture(video)
    ok, ref = cap.read()
    motion = MotionReference(ref) if unstable else None  # Phase 2 reference = frame 0

    t = time.perf_counter()
    size, calib_boxes, small_xy = calibrate(det, video, cfg, motion)
    static_ref, plan = plan_tiles(prior, size, small_xy, cfg)
    t_plan = time.perf_counter() - t

    tmp = out / "annotated_tmp.mp4"
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), info["fps"], (w, h))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    T = {"full": [], "motion": [], "tiles": [], "merge": []}
    frames_full, frames_adapt, n_tiles = [], [], []
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        _sync(det.device)
        t0 = time.perf_counter()
        full = det.detect([f], cfg["imgsz"], cfg["cache_conf"])[0]
        _sync(det.device)
        t1 = time.perf_counter()
        Hinv = H = None
        if motion:
            H = motion.homography(f)[0]
            Hinv = np.linalg.inv(H)
        static = [map_tile(tl, Hinv, w, h) for tl in static_ref]
        dyn = dynamic_tiles(full, static, size, cfg, w, h)
        t2 = time.perf_counter()
        tiles_d = detect_tiles(det, f, static + dyn, cfg["imgsz"], cfg["cache_conf"])
        _sync(det.device)
        t3 = time.perf_counter()
        merged = class_aware_nms(np.vstack([np.hstack([full, np.zeros((len(full), 1), np.float32)]), tiles_d]),
                                 cfg["nms_iou"], cfg["nms_ioa"])
        t4 = time.perf_counter()
        T["full"].append(t1 - t0)
        T["motion"].append(t2 - t1)
        T["tiles"].append(t3 - t2)
        T["merge"].append(t4 - t3)
        n_tiles.append(len(static) + len(dyn))
        fr_full = {"frame": i, "dets": np.hstack([full, np.zeros((len(full), 1))]).round(2).tolist()}
        fr_ad = {"frame": i, "dets": merged.round(2).tolist(), "static_tiles": static, "dynamic_tiles": dyn}
        if H is not None:
            fr_full["H_to_ref"] = fr_ad["H_to_ref"] = np.round(H, 6).tolist()
        frames_full.append(fr_full)
        frames_adapt.append(fr_ad)
        vis = draw_detections(f, merged[:, :6], cfg["display_conf"], names=CLASS_NAMES)
        for tl in static:
            cv2.rectangle(vis, tuple(tl[:2]), tuple(tl[2:]), (255, 255, 0), 1)
        for tl in dyn:
            cv2.rectangle(vis, tuple(tl[:2]), tuple(tl[2:]), (255, 0, 255), 1)
        nt = lambda d: int((np.isin(d[:, 5], TARGET_CLASSES) & (d[:, 4] >= cfg["display_conf"])).sum())
        cv2.putText(vis, f"frame {i}  targets full={nt(full)} adaptive={nt(merged)}  tiles={len(static)}+{len(dyn)}",
                    (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        vw.write(vis)
        i += 1
    vw.release()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "23", str(out / "annotated_adaptive.mp4")], check=True)
    tmp.unlink()

    header = {"video": name, "model": det.name, "imgsz": cfg["imgsz"], "conf_min": cfg["cache_conf"],
              "columns": ["x1", "y1", "x2", "y2", "score", "coco_class", "source(0=full,k=tile k)"],
              "classes": {"target": {c: CLASS_NAMES[c] for c in TARGET_CLASSES},
                          "context": {c: CLASS_NAMES[c] for c in CONTEXT_CLASSES}},
              "coords": "frame pixels; H_to_ref maps frame -> Phase 2 reference frame (only if camera moves)",
              "stationary": "kept; moving/stationary filtering belongs to the tracking lifecycle"}
    (out / "detections_full.json").write_text(json.dumps({**header, "source": f"{det.name}@full", "frames": frames_full}))
    (out / "detections_adaptive.json").write_text(json.dumps({**header, "source": f"{det.name}@adaptive", "frames": frames_adapt}))
    bg = cv2.imread(str(p2 / "background.png"))
    cv2.imwrite(str(out / "adaptive_regions.png"), draw_regions(bg, prior, size, calib_boxes, static_ref, plan, cfg))

    ms = {k: round(1000 * float(np.mean(v)), 1) for k, v in T.items()}
    full_ms = ms["full"]
    ad_ms = round(sum(ms.values()), 1)
    report = {
        "video": {"path": video, **info}, "detector": det.name, "device": det.device, "config": cfg,
        "camera_motion_compensated": bool(unstable),
        "size_model": size.to_dict(), "calibration_target_boxes": int(len(calib_boxes)),
        "tile_plan": plan, "static_tiles_ref": static_ref, "planning_s": round(t_plan, 2),
        "tiles_per_frame": {"mean": round(float(np.mean(n_tiles)), 2), "max": int(np.max(n_tiles)),
                            "static": len(static_ref)},
        "timing_ms_per_frame": {**ms, "full_only_total": full_ms, "adaptive_total": ad_ms,
                                "adaptive_overhead_x": round(ad_ms / full_ms, 2)},
        "throughput_fps": {"full_only": round(1000 / full_ms, 2), "adaptive": round(1000 / ad_ms, 2)},
        "frames": i,
        "detections_full": summarize(frames_full, "dets", cfg),
        "detections_adaptive": summarize(frames_adapt, "dets", cfg),
    }
    (out / "phase3_report.json").write_text(json.dumps(report, indent=2))
    print(name, json.dumps({k: report[k] for k in ("size_model", "tiles_per_frame", "timing_ms_per_frame", "throughput_fps")}))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--detector", default=DETECTION_CONFIG["detector"])
    ap.add_argument("--out", default="outputs/phase3")
    a = ap.parse_args()
    cfg = {**DETECTION_CONFIG, "detector": a.detector}
    det = load_detector(a.detector)
    warm = np.zeros((720, 1280, 3), np.uint8)
    for _ in range(3):  # MPS warm-up for full-frame and tile batches, not timed
        det.detect([warm], cfg["imgsz"])
        det.detect([warm[:480, :480]] * 4, cfg["imgsz"])
    for v in a.videos:
        process(v, cfg, det, Path(a.out))


if __name__ == "__main__":
    main()
