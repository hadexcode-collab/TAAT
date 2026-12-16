"""TAAT end-to-end entry point (frozen Phase 4.1 implementation).

    python run_taat.py --input path/to/video.mp4 --output path/to/out_dir

Timed stages: initialisation | scene analysis | detector calibration + tile planning | per-frame pass (decode, camera
compensation, detection, merge, tracking) | annotation. Writes the annotated video, tracks, trajectories, overlay,
detections, evidence trajectories, run_report.json and scene/.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from phase2_topology import process as scene_analysis  # noqa: E402
from phase3_detect import calibrate, map_tile  # noqa: E402
from phase4_track import diagnostics, overlay, render, save_tracks  # noqa: E402
from taat.adaptive import class_aware_nms, detect_tiles, dynamic_tiles, plan_tiles  # noqa: E402
from taat.config import DEFAULT_CONFIG, DETECTION_CONFIG, TRACKING_CONFIG  # noqa: E402
from taat.detection import _sync, load_detector  # noqa: E402
from taat.motion import MotionContext  # noqa: E402
from taat.reliability import motion_zones, road_prior  # noqa: E402
from taat.segmentation import RoadSegmenter, pick_device  # noqa: E402
from taat.topology_evidence import TrajectoryEvidence  # noqa: E402
from taat.tracker import TAATTracker, evidence_trajectories  # noqa: E402


def run(video: str, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    T = {}
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {video}")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps, n_frames = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 1. initialisation: load models, warm up (MPS kernel compilation) — reported separately
    t0 = time.perf_counter()
    seg = RoadSegmenter(pick_device())
    det = load_detector(DETECTION_CONFIG["detector"])
    warm = np.zeros((h, w, 3), np.uint8)
    seg.predict(warm), seg.predict(warm, hires=True)
    for _ in range(3):
        det.detect([warm], DETECTION_CONFIG["imgsz"])
        det.detect([warm[: min(h, 480), : min(w, 480)]] * 4, DETECTION_CONFIG["imgsz"])
    _sync(det.device)
    T["initialisation_s"] = time.perf_counter() - t0

    # 2. scene analysis (Phase 2): road segmentation, uncertainty, topology, camera stability
    t0 = time.perf_counter()
    scene_dir = out / "scene"
    scene_analysis(video, scene_dir, seg, dict(DEFAULT_CONFIG))
    topo = json.loads((scene_dir / "topology.json").read_text())
    state = cv2.imread(str(scene_dir / "uncertainty_states.png"), cv2.IMREAD_UNCHANGED)
    moving = json.loads((scene_dir / "phase2_report.json").read_text())["camera_stability"]["unstable_registered"]
    zone, bmap, _ = motion_zones(topo, state, DEFAULT_CONFIG)
    T["scene_analysis_s"] = time.perf_counter() - t0

    # 3. detector calibration (observed sizes) + topology-aware tile plan (Phase 3)
    t0 = time.perf_counter()
    cfg_d = dict(DETECTION_CONFIG)
    ok, ref = cap.read()
    from taat.video import MotionReference
    motion = MotionReference(ref) if moving else None
    size, _, small_xy = calibrate(det, video, cfg_d, motion)
    static_ref, plan = plan_tiles(road_prior(state), size, small_xy, cfg_d)
    T["calibration_planning_s"] = time.perf_counter() - t0

    # 4. per-frame pass: detection + camera compensation + tracking
    trk = TAATTracker(MotionContext(topo, zone, bmap, DEFAULT_CONFIG), TRACKING_CONFIG, (w, h), moving)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    S = {k: [] for k in ("decode", "camera", "detect_full", "detect_tiles", "merge", "track")}
    frames_out, i = [], 0
    t_pass = time.perf_counter()
    while True:
        t = time.perf_counter()
        ok, f = cap.read()
        if not ok:
            break
        S["decode"].append(time.perf_counter() - t)
        t = time.perf_counter()
        H = motion.homography(f)[0] if motion else None
        static = [map_tile(tl, np.linalg.inv(H) if H is not None else None, w, h) for tl in static_ref]
        S["camera"].append(time.perf_counter() - t)
        t = time.perf_counter()
        full = det.detect([f], cfg_d["imgsz"], cfg_d["cache_conf"])[0]
        _sync(det.device)
        S["detect_full"].append(time.perf_counter() - t)
        t = time.perf_counter()
        tiles = detect_tiles(det, f, static + dynamic_tiles(full, static, size, cfg_d, w, h), cfg_d["imgsz"], cfg_d["cache_conf"])
        _sync(det.device)
        S["detect_tiles"].append(time.perf_counter() - t)
        t = time.perf_counter()
        dets = class_aware_nms(np.vstack([np.hstack([full, np.zeros((len(full), 1), np.float32)]), tiles]),
                               cfg_d["nms_iou"], cfg_d["nms_ioa"])
        S["merge"].append(time.perf_counter() - t)
        t = time.perf_counter()
        trk.step(i, dets, H, f)
        S["track"].append(time.perf_counter() - t)
        fr = {"frame": i, "dets": dets.round(2).tolist()}
        if H is not None:
            fr["H_to_ref"] = np.round(H, 6).tolist()
        frames_out.append(fr)
        i += 1
    trk.finish()
    T["per_frame_pass_s"] = time.perf_counter() - t_pass

    # 5. outputs + annotation pass
    t0 = time.perf_counter()
    keys = save_tracks(trk, out, None)
    render(video, trk, keys, out / "annotated_tracking.mp4", fps)
    overlay(cv2.imread(str(scene_dir / "background.png")), trk, keys, out / "trajectory_overlay.png")
    T["annotation_s"] = time.perf_counter() - t0
    ev = evidence_trajectories(trk)
    TrajectoryEvidence(state.shape).queue_tracks(ev)
    (out / "evidence_tracks.json").write_text(json.dumps({"note": "queued for future incremental traffic learning; "
                                                                  "not learned from", "tracks": ev}))
    (out / "detections_adaptive.json").write_text(json.dumps({"video": Path(video).name, "model": det.name,
        "columns": ["x1", "y1", "x2", "y2", "score", "coco_class", "source(0=full,k=tile k)"], "frames": frames_out}))

    ms = {k: round(1000 * float(np.mean(v)), 2) for k, v in S.items()}
    e2e = T["scene_analysis_s"] + T["calibration_planning_s"] + T["per_frame_pass_s"] + T["annotation_s"]
    rep = {
        "video": video, "frames": i, "resolution": [w, h], "video_fps": fps,
        "hardware": {"machine": platform.machine(), "device_detector": det.device, "device_segmentation": str(seg.device),
                     "torch": torch.__version__, "python": platform.python_version()},
        "camera_motion_compensated": bool(moving), "static_tiles": len(static_ref),
        "timings_s": {k: round(v, 2) for k, v in T.items()}, "per_frame_ms": ms,
        "throughput_fps": {
            "per_frame_pass (decode+camera+detection+merge+tracking)": round(i / T["per_frame_pass_s"], 2),
            "end_to_end_excl_initialisation (scene+calibration+per-frame+annotation)": round(i / e2e, 2),
            "end_to_end_incl_initialisation": round(i / (e2e + T["initialisation_s"]), 2),
            "tracking_only": round(1000 / ms["track"], 1)},
        "tracking_diagnostics": diagnostics(trk, None, [1000 * x for x in S["track"]], w, h, i),
        "evidence_trajectories_queued": len(ev),
        "config_frozen": "Phase 4.1 (taat/config.py)",
    }
    (out / "run_report.json").write_text(json.dumps(rep, indent=2))
    return rep


def main():
    ap = argparse.ArgumentParser(description="TAAT small-vehicle detection and tracking")
    ap.add_argument("--input", required=True, help="input video file")
    ap.add_argument("--output", required=True, help="output directory")
    a = ap.parse_args()
    rep = run(a.input, Path(a.output))
    print(json.dumps({k: rep[k] for k in ("frames", "timings_s", "throughput_fps")}, indent=1))
    print(f"visible target tracks: {rep['tracking_diagnostics']['visible_target_tracks']}  -> {a.output}")


if __name__ == "__main__":
    main()
