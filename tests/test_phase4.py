"""Phase 4 synthetic scenario tests for the TAAT tracker (no video). Run: .venv/bin/python tests/test_phase4.py"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taat.config import DEFAULT_CONFIG, TRACKING_CONFIG as CFG  # noqa: E402
from taat.exoskeleton import extract_topology  # noqa: E402
from taat.motion import MotionContext, predict  # noqa: E402
from taat.reliability import annotate, motion_zones  # noqa: E402
from taat.road_mask import NON_ROAD, ROAD_CONFIRMED  # noqa: E402
from taat.tracker import STOPPED, TAATTracker, Track  # noqa: E402

MOTO, CAR, BUS = 3, 2, 5
W, H = 640, 480


def det(cx, foot_y, w=20, h=30, score=0.7, cls=MOTO):
    return [cx - w / 2, foot_y - h, cx + w / 2, foot_y, score, cls, 0]


def run(frames, ctx=None, Hs=None, size=(W, H)):
    trk = TAATTracker(ctx, CFG, size, moving_camera=Hs is not None)
    for i, d in enumerate(frames):
        trk.step(i, d, None if Hs is None else Hs[i])
    trk.finish()
    return trk


def ids_at(trk, frame):
    return {r["id"]: r for r in trk.records if r["frame"] == frame}


def test_straight_motion_single_id():
    trk = run([[det(100 + 4 * i, 300)] for i in range(30)])
    vis = trk.visible_tracks()
    assert len(vis) == 1 and len(vis[0].t) == 30, [(t.id, len(t.t), t.state) for t in trk.tracks]


def curved_ctx():
    m = np.zeros((H, W), np.uint8)
    cv2.circle(m, (0, H), 300, 255, -1)
    cv2.circle(m, (0, H), 200, 0, -1)
    state = np.where(m > 0, ROAD_CONFIRMED, NON_ROAD).astype(np.uint8)
    topo = annotate(extract_topology(m, DEFAULT_CONFIG, state)[0], state, DEFAULT_CONFIG)
    zone, bmap, _ = motion_zones(topo, state, DEFAULT_CONFIG)
    return MotionContext(topo, zone, bmap, DEFAULT_CONFIG)


def arc(i, r=250, w0=-1.45, dw=0.025):
    a = w0 + dw * i
    return r * np.cos(a), H + r * np.sin(a)


def test_curved_motion_survives_gap():
    ctx = curved_ctx()
    frames = [[det(*arc(i), w=16, h=24)] if not 20 <= i < 24 else [] for i in range(50)]
    trk = run(frames, ctx)
    vis = trk.visible_tracks()
    assert len(vis) == 1, [(t.id, len(t.t), t.end_reason) for t in trk.tracks]
    assert "curvature_aware" not in vis[0].modes and "linear" not in vis[0].modes, "no forced centreline projection"


def _track(points, frames=None, score=0.9):
    mk = lambda p: {"foot": np.asarray(p, float), "box_ref": np.array(det(*p, 16, 24)[:4]), "box_frame": np.zeros(4),
                    "score": score, "cls": np.eye(5)[1]}
    frames = frames or list(range(len(points)))
    t = Track(1, frames[0], mk(points[0]), CFG)
    for f, p in zip(frames[1:], points[1:]):
        t.update(f, mk(p), None)
    return t


def test_acceleration_only_when_justified():
    rng = np.random.default_rng(0)
    cv = _track([(100 + 4 * i + rng.normal(0, 0.5), 300 + rng.normal(0, 0.5)) for i in range(10)])
    assert predict(cv, MotionContext(None), 10, CFG)[0].mode == "image_cv"
    acc_pts = [(100 + 2 * i + 0.6 * i * i, 300.0) for i in range(10)]
    assert predict(_track(acc_pts), MotionContext(None), 10, CFG)[0].mode == "image_accel"
    gappy = _track(acc_pts[::2], frames=list(range(0, 10, 2)))          # not consecutive -> not justified
    assert predict(gappy, MotionContext(None), 10, CFG)[0].mode == "image_cv"
    weak = _track(acc_pts, score=0.2)                                    # unconfident observations -> not justified
    assert predict(weak, MotionContext(None), 10, CFG)[0].mode == "image_cv"


def test_crossing_trajectories_keep_ids():
    frames = [[det(100 + 8 * i, 200 + 5 * i), det(420 - 8 * i, 200 + 5 * i, cls=MOTO)] for i in range(40)]
    trk = run(frames)
    first, last = ids_at(trk, 2), ids_at(trk, 39)
    a0 = min(first.values(), key=lambda r: r["foot_ref"][0])["id"]    # starts left, moves right
    a1 = max(last.values(), key=lambda r: r["foot_ref"][0])["id"]
    assert a0 == a1 and len(trk.visible_tracks()) == 2, (a0, a1)


def test_parked_vehicle_hidden():
    rng = np.random.default_rng(1)
    trk = run([[det(300 + rng.normal(0, 0.5), 300 + rng.normal(0, 0.5))] for _ in range(40)])
    assert trk.tracks[0].state != "tentative" and not trk.tracks[0].moved and trk.visible_tracks() == []


def test_temporary_stop_keeps_identity():
    xs = [100 + 5 * i for i in range(15)] + [170] * 15 + [170 + 5 * i for i in range(15)]
    trk = run([[det(x, 300)] for x in xs])
    vis = trk.visible_tracks()
    assert len(vis) == 1 and len(vis[0].t) == 45
    assert any(r["state"] == STOPPED for r in trk.records), "stop state not reached"


def test_class_flip_identity_kept_and_no_retrospective_erasure():
    frames = []
    for i in range(40):  # approaches the camera: grows; far = 'motorcycle', near = 'car' (auto-rickshaw pattern)
        h = 12 + i * 1.5
        cls, sc = (MOTO, 0.45) if i < 15 else (CAR, 0.8)
        frames.append([det(300, 150 + 6 * i, w=h, h=h, score=sc, cls=cls)])
    trk = run(frames)
    assert len(trk.tracks) == 1, [(t.id, len(t.t)) for t in trk.tracks]
    t = trk.tracks[0]
    keys = trk.visible_keys()
    assert t.target_prob < CFG["target_off"] and all((t.id, f) not in keys for f in range(30, 40)), "late car part hidden"
    assert any((t.id, f) in keys for f in range(0, 15)), "earlier two-wheeler observations are not erased"
    # a real motorcycle with a few 'car' flips stays a target throughout
    flips = [[det(100 + 4 * i, 300, cls=CAR if i % 7 == 3 else MOTO)] for i in range(35)]
    assert len(run(flips).visible_tracks()) == 1


def test_missed_detections_short_gap_recovered_long_gap_terminated():
    short = [[det(100 + 4 * i, 300)] if not 10 <= i < 14 else [] for i in range(30)]
    assert len(run(short).visible_tracks()) == 1
    long = [[det(100 + 4 * i, 300)] if not 10 <= i < 18 else [] for i in range(30)]
    trk = run(long)
    assert trk.tracks[0].end_reason.startswith("missed>5"), trk.tracks[0].end_reason
    assert len(trk.tracks) == 2


def test_occlusion_behind_bus_recovered():
    bus = [200, 200, 330, 310, 0.9, BUS, 0]
    frames = []
    for i in range(45):
        x = 100 + 5 * i
        hidden = 220 <= x <= 320
        frames.append(([] if hidden else [det(x, 300)]) + [bus])
    trk = run(frames)
    motos = [t for t in trk.tracks if t.target_prob > 0.5]
    assert len(motos) == 1, [(t.id, len(t.t), t.end_reason) for t in trk.tracks]
    unexplained = [[det(100 + 5 * i, 300)] if not 24 <= 100 + 5 * i - 100 < 125 else [] for i in range(45)]
    assert len([t for t in run(unexplained).tracks if t.target_prob > 0.5]) == 2, "no evidence -> 5-frame limit"


def test_camera_drift_compensated():
    drift = [np.array([3.0 * i, 1.0 * i]) for i in range(40)]
    frames = [[det(300 + dx, 300 + dy)] for dx, dy in drift]       # parked car, camera drifting
    Hs = [np.array([[1, 0, -dx], [0, 1, -dy], [0, 0, 1]], float) for dx, dy in drift]
    assert not run(frames, Hs=Hs).tracks[0].moved, "compensated: parked stays parked"
    assert run(frames).tracks[0].moved, "uncompensated drift looks like motion"


def test_low_confidence_recovers_but_never_births():
    frames = [[det(100 + 4 * i, 300, score=0.7 if i < 10 else 0.2)] for i in range(20)]
    trk = run(frames)
    assert len(trk.tracks) == 1 and len(trk.tracks[0].t) == 20
    assert run([[det(300, 300, score=0.2)] for _ in range(10)]).tracks == []


def test_leaving_view_terminates_quickly():
    trk = run([[det(560 + 8 * i, 300)] if 560 + 8 * i < 630 else [] for i in range(20)])
    assert trk.tracks[0].end_reason == "left_view", trk.tracks[0].end_reason


def t_junction_ctx():
    m = np.zeros((H, W), np.uint8)
    m[200:280, :] = 255          # horizontal road
    m[240:, 280:360] = 255       # road going down from the junction
    state = np.where(m > 0, ROAD_CONFIRMED, NON_ROAD).astype(np.uint8)
    topo = annotate(extract_topology(m, DEFAULT_CONFIG, state)[0], state, DEFAULT_CONFIG)
    zone, bmap, _ = motion_zones(topo, state, DEFAULT_CONFIG)
    return MotionContext(topo, zone, bmap, DEFAULT_CONFIG)


def test_junction_turn_single_id():
    ctx = t_junction_ctx()
    pts = [(40 + 8 * i, 250) for i in range(35)] + [(320, 250 + 8 * i) for i in range(1, 25)]
    trk = run([[det(x, y, w=16, h=24)] for x, y in pts], ctx)
    assert len(trk.visible_tracks()) == 1, [(t.id, len(t.t), t.end_reason) for t in trk.tracks]


def test_routes_only_on_ambiguity_or_occlusion():
    cfg = {**CFG, "topo_motion": True}   # utility is off by default (Phase 4.1 check); test the gating logic itself
    ctx = t_junction_ctx()
    cl = min(ctx.topo["junction_clusters"], key=lambda c: c["radius_px"])
    cx, cy = cl["center"]
    # approaching the junction from the left: straight-on and turn-down routes diverge -> ambiguous -> routes
    amb = _track([(cx - 60 + 6 * i, 240) for i in range(8)])
    hy = predict(amb, ctx, amb.t[-1] + 1, cfg)
    assert any(h.mode == "multi_route" for h in hy) and hy[0].mode.startswith("image"), [h.mode for h in hy]
    assert all(h.weight < hy[0].weight for h in hy[1:]), "routes rank below image-space"
    # already heading down the side road: every plausible route goes the same way -> no routes while observed ...
    down = _track([(cx, cy - 12 + 4 * i) for i in range(8)])   # stays inside the junction disc
    assert [h.mode for h in predict(down, ctx, down.t[-1] + 1, cfg)] == [predict(down, ctx, down.t[-1] + 1, cfg)[0].mode]
    # ... but during an occlusion (missed frames) route hypotheses are offered
    assert any(h.mode == "multi_route" for h in predict(down, ctx, down.t[-1] + 4, cfg))
    # away from the junction: image-space only
    far = _track([(40 + 6 * i, 240) for i in range(8)])
    assert len(predict(far, ctx, far.t[-1] + 1, cfg)) == 1


def test_evidence_export_and_queue():
    from taat.topology_evidence import TrajectoryEvidence
    from taat.tracker import evidence_trajectories
    trk = run([[det(100 + 4 * i, 300)] for i in range(30)])
    ev = evidence_trajectories(trk)
    assert len(ev) == 1 and len(ev[0]["frames"]) == 30
    box = TrajectoryEvidence((H, W))
    assert box.queue_tracks(ev) == 1
    try:
        box.add_track(ev[0], {})
        raise AssertionError("learning must stay unimplemented in Phase 4")
    except NotImplementedError:
        pass


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.perf_counter()
            try:
                fn()
                print(f"PASS {name} ({time.perf_counter() - t0:.2f}s)")
            except AssertionError as e:
                failed += 1
                print(f"FAIL {name}: {e}")
    sys.exit(1 if failed else 0)
