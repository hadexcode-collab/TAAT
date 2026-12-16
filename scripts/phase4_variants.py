"""Phase 4 component ablation: run the tracker with individual topology components switched off and score every
variant against the frozen ground-truth boxes. Tracks only (no video rendering).

Usage: .venv/bin/python scripts/phase4_variants.py
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase4_track import diagnostics, save_tracks  # noqa: E402
from phase4_verify import score_gt  # noqa: E402
from taat.config import DEFAULT_CONFIG, TRACKING_CONFIG  # noqa: E402
from taat.motion import MotionContext  # noqa: E402
from taat.reliability import motion_zones  # noqa: E402
from taat.tracker import TAATTracker  # noqa: E402

VARIANTS = {
    "all_on": {},
    "no_topo_motion": {"topo_motion": False},
    "no_topo_cost": {"topo_cost": False},
    "no_exit_gates": {"exit_gates": False},
    "exit_gates_only": {"topo_motion": False, "topo_cost": False},
    "topology_off": None,                      # MotionContext(None): same as the no_topology ablation run
}


def run(video):
    p2 = Path("outputs/phase2") / video
    topo = json.loads((p2 / "topology.json").read_text())
    state = cv2.imread(str(p2 / "uncertainty_states.png"), cv2.IMREAD_UNCHANGED)
    zone, bmap, _ = motion_zones(topo, state, DEFAULT_CONFIG)
    det = json.loads((Path("outputs/phase3") / video / "detections_adaptive.json").read_text())["frames"]
    moving = "H_to_ref" in det[0]
    cap = cv2.VideoCapture(f"data/{video}.mp4")
    w, h = int(cap.get(3)), int(cap.get(4))
    trackers = {k: TAATTracker(MotionContext(topo, zone, bmap, DEFAULT_CONFIG) if v is not None else None,
                               {**TRACKING_CONFIG, **(v or {})}, (w, h), moving) for k, v in VARIANTS.items()}
    ms = {k: [] for k in trackers}
    for fr in det:
        ok, img = cap.read()
        H = np.asarray(fr["H_to_ref"]) if moving else None
        for k, t in trackers.items():
            t0 = time.perf_counter()
            t.step(fr["frame"], fr["dets"], H, img)
            ms[k].append(1000 * (time.perf_counter() - t0))
    out = {}
    for k, t in trackers.items():
        t.finish()
        save_tracks(t, Path("outputs/phase4") / video / "variants" / k, None)
        out[k] = diagnostics(t, None, ms[k], w, h, len(det))
    return out


if __name__ == "__main__":
    diag = {v: run(v) for v in ("AMAT_input10", "TAAT_intersection_10fps")}
    scores = score_gt(runs={k: f"variants/{k}" for k in VARIANTS}, out_name="variant_scores_gt.json")
    Path("outputs/phase4/variant_diagnostics.json").write_text(json.dumps(diag, indent=1))
    for k in VARIANTS:
        print(k, {v: (d[k]["visible_target_tracks"], d[k]["visible_track_length_frames"]["mean"], d[k]["tracking_fps"]) for v, d in diag.items()})
