"""Phase 4: run the TAAT tracker (and the same tracker with topology disabled) on cached Phase 3 detections.

Usage: .venv/bin/python scripts/phase4_track.py data/AMAT_input10.mp4 data/TAAT_intersection_10fps.mp4
Needs outputs/phase2/<video>/ and outputs/phase3/<video>/detections_adaptive.json. Writes outputs/phase4/<video>/.
Tracking-only time = tracker.step() (detection prep incl. appearance descriptors, prediction, association,
lifecycle); video decoding, drawing and file I/O are excluded.
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taat.config import DEFAULT_CONFIG, TRACKING_CONFIG  # noqa: E402
from taat.motion import MotionContext  # noqa: E402
from taat.reliability import motion_zones  # noqa: E402
from taat.topology_evidence import TrajectoryEvidence  # noqa: E402
from taat.tracker import TAATTracker, evidence_trajectories  # noqa: E402

CLASS_NAMES = {1: "bicycle", 3: "motorcycle", 2: "car", 5: "bus", 7: "truck"}


def color(tid):
    rng = np.random.default_rng(tid * 7919)
    return tuple(int(c) for c in rng.integers(60, 256, 3))


def diagnostics(trk, info, step_ms, w, h, n_frames):
    vis = trk.visible_tracks()
    keys = trk.visible_keys()
    vfr = {t.id: [i for i, f in enumerate(t.t) if (t.id, f) in keys] for t in vis}
    lens = [len(vfr[t.id]) for t in vis]
    m = 0.06 * min(w, h)
    near_edge = lambda p: p[0] < m or p[1] < m or p[0] > w - m or p[1] > h - m
    mid_start = sum(1 for t in vis if t.t[vfr[t.id][0]] > 3 and not near_edge(t.foot[vfr[t.id][0]]))
    mid_end = sum(1 for t in vis if t.t[vfr[t.id][-1]] < n_frames - 4 and not near_edge(t.foot[vfr[t.id][-1]])
                  and t.end_reason not in ("exit_gate", "left_view"))
    reasons = {}
    for t in vis:
        r = (t.end_reason or "video_end").split(" (")[0]
        reasons[r] = reasons.get(r, 0) + 1
    states = {}
    for r in trk.records:
        states[r["state"]] = states.get(r["state"], 0) + 1
    confirmed = [t for t in trk.tracks if any(s for s in [t.state != "tentative" or t.end_reason != "unconfirmed"])]
    return {
        "note": "diagnostic only (no ground truth)",
        "tracks_created": len(trk.tracks),
        "tracks_unconfirmed": sum(1 for t in trk.tracks if t.end_reason == "unconfirmed"),
        "tracks_confirmed": sum(1 for t in trk.tracks if t.end_reason != "unconfirmed"),
        "confirmed_never_moved (parked/stationary, hidden)": sum(1 for t in trk.tracks if t.end_reason != "unconfirmed" and not t.moved),
        "moved_but_non_target (hidden)": sum(1 for t in trk.tracks if t.end_reason != "unconfirmed" and t.moved and t.target_prob < trk.cfg["target_off"]),
        "visible_target_tracks": len(vis),
        "visible_track_length_frames": {"mean": round(float(np.mean(lens)), 1) if lens else 0, "median": float(np.median(lens)) if lens else 0,
                                        "max": int(max(lens)) if lens else 0},
        "visible_observations": int(sum(lens)),
        "visible_observations_hidden_later_by_class": int(sum(1 for t in vis for f in t.t if (t.id, f) not in keys)),
        "fragmentation_proxy": {"visible_tracks_starting_mid_scene": mid_start, "visible_tracks_ending_mid_scene": mid_end,
                                "definition": "start after frame 3 / end before last 4 frames, >6% of min(W,H) from the border, and (end) not by exit/left_view"},
        "end_reasons_visible": reasons,
        "observation_states": states,
        "prediction_modes_used_on_matches": trk.mode_counts,
        "tracking_ms_per_frame": {"mean": round(float(np.mean(step_ms)), 2), "median": round(float(np.median(step_ms)), 2),
                                  "max": round(float(np.max(step_ms)), 2)},
        "tracking_fps": round(1000 / float(np.mean(step_ms)), 1),
    }


def save_tracks(trk, out, H_list):
    out.mkdir(parents=True, exist_ok=True)
    keys = trk.visible_keys()
    vis_ids = {i for i, _ in keys}
    tracks = []
    for t in trk.tracks:
        tracks.append({"id": t.id, "visible": t.id in vis_ids, "visible_frames": [int(f) for f in t.t if (t.id, f) in keys],
                       "moved": t.moved, "end_reason": t.end_reason,
                       "frames": [int(f) for f in t.t], "boxes_frame": np.round(np.asarray(t.boxes_frame), 1).tolist(),
                       "foot_ref": np.round(np.asarray(t.foot), 1).tolist(), "scores": np.round(t.scores, 3).tolist(),
                       "class_probs": dict(zip([CLASS_NAMES[c] for c in trk.cfg["track_classes"]], np.round(t.class_probs, 3).tolist())),
                       "target_prob": round(t.target_prob, 3), "modes": t.modes, "route_votes": t.route_votes})
    (out / "tracks.json").write_text(json.dumps({"coords": "boxes_frame = frame pixels; foot_ref = reference-frame pixels",
                                                 "tracks": tracks}))
    with open(out / "trajectories.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["track_id", "frame", "x1", "y1", "x2", "y2", "foot_x_ref", "foot_y_ref", "state", "class",
                     "target_prob", "score", "mode", "visible_online", "visible_offline"])  # offline = per observation
        for r in trk.records:
            wr.writerow([r["id"], r["frame"], *[round(v, 1) for v in r["box_frame"]], *[round(v, 1) for v in r["foot_ref"]],
                         r["state"], CLASS_NAMES[r["class"]], round(r["target_prob"], 3), round(r["score"], 3), r["mode"],
                         int(r["visible_online"]), int((r["id"], r["frame"]) in keys)])
    return keys


def render(video, trk, keys, out_path, fps):
    by_frame = {}
    for r in trk.records:
        if (r["id"], r["frame"]) in keys:
            by_frame.setdefault(r["frame"], []).append(r)
    cap = cv2.VideoCapture(video)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tmp = out_path.with_suffix(".tmp.mp4")
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    trails, i = {}, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        rows = by_frame.get(i, [])
        for r in rows:
            x1, y1, x2, y2 = (int(v) for v in r["box_frame"])
            trails.setdefault(r["id"], []).append(((x1 + x2) // 2, y2))
            c = color(r["id"])
            cv2.polylines(f, [np.int32(trails[r["id"]][-25:])], False, c, 1, cv2.LINE_AA)
            cv2.rectangle(f, (x1, y1), (x2, y2), c, 2)
            tag = f"{r['id']}{' S' if r['state'] == 'stopped' else ''}"
            cv2.putText(f, tag, (x1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(f, tag, (x1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
        cv2.putText(f, f"frame {i}  visible tracks {len(rows)}  (S = temporarily stopped)", (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        vw.write(f)
        i += 1
    vw.release()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                    str(out_path)], check=True)
    tmp.unlink()


def overlay(bg, trk, keys, path):
    out = (bg * 0.6).astype(np.uint8)
    vis_ids = {i for i, _ in keys}
    for t in trk.tracks:
        idx = [i for i, f in enumerate(t.t) if (t.id, f) in keys]
        if idx:
            p = np.int32(np.asarray(t.foot)[idx])
            cv2.polylines(out, [p], False, color(t.id), 2, cv2.LINE_AA)
            cv2.circle(out, tuple(p[-1]), 3, color(t.id), -1)
            cv2.putText(out, str(t.id), tuple(p[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color(t.id), 1, cv2.LINE_AA)
    cv2.putText(out, f"{len(vis_ids)} visible target trajectories (reference frame, foot points)", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), out)


def process(video, out_root):
    name = Path(video).stem
    out = out_root / name
    p2 = Path("outputs/phase2") / name
    topo = json.loads((p2 / "topology.json").read_text())
    state = cv2.imread(str(p2 / "uncertainty_states.png"), cv2.IMREAD_UNCHANGED)
    zone, bmap, _ = motion_zones(topo, state, DEFAULT_CONFIG)
    det = json.loads((Path("outputs/phase3") / name / "detections_adaptive.json").read_text())
    moving = "H_to_ref" in det["frames"][0]
    cap = cv2.VideoCapture(video)
    w, h, fps = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), cap.get(cv2.CAP_PROP_FPS)
    runs = {"taat": TAATTracker(MotionContext(topo, zone, bmap, DEFAULT_CONFIG), TRACKING_CONFIG, (w, h), moving),
            "no_topology": TAATTracker(None, TRACKING_CONFIG, (w, h), moving)}
    ms = {k: [] for k in runs}
    for fr in det["frames"]:
        ok, img = cap.read()
        if not ok:
            break
        H = np.asarray(fr["H_to_ref"]) if moving else None
        for k, trk in runs.items():
            t0 = time.perf_counter()
            trk.step(fr["frame"], fr["dets"], H, img)
            ms[k].append(1000 * (time.perf_counter() - t0))
    n = len(ms["taat"])
    reports = {}
    for k, trk in runs.items():
        trk.finish()
        sub = out if k == "taat" else out / "ablation_no_topology"
        keys = save_tracks(trk, sub, None)
        reports[k] = diagnostics(trk, None, ms[k], w, h, n)
        if k == "taat":
            render(video, trk, keys, out / "annotated_tracking.mp4", fps)
            overlay(cv2.imread(str(p2 / "background.png")), trk, keys, out / "trajectory_overlay.png")
            ev = evidence_trajectories(trk)
            box = TrajectoryEvidence(state.shape)
            box.queue_tracks(ev)
            (out / "evidence_tracks.json").write_text(json.dumps({"note": "queued in TrajectoryEvidence.pending; no learning yet",
                                                                  "tracks": ev}))
            reports[k]["evidence_trajectories_queued"] = len(box.pending)
        else:
            render(video, trk, keys, sub / "annotated_tracking.mp4", fps)
    rep = {"video": name, "frames": n, "camera_motion_compensated": moving, "config": TRACKING_CONFIG,
           "detections": "outputs/phase3/%s/detections_adaptive.json (RT-DETR-R18 adaptive)" % name,
           "taat": reports["taat"], "no_topology": reports["no_topology"]}
    (out / "tracking_report.json").write_text(json.dumps(rep, indent=2))
    print(name, json.dumps({k: {kk: reports[k][kk] for kk in ("visible_target_tracks", "visible_track_length_frames",
                                                               "fragmentation_proxy", "tracking_fps")} for k in reports}))
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", default="outputs/phase4_1")   # Phase 4 results in outputs/phase4 are frozen
    a = ap.parse_args()
    for v in a.videos:
        process(v, Path(a.out))
