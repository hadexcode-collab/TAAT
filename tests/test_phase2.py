"""Synthetic validation for Phase 2 geometry. Run: .venv/bin/python tests/test_phase2.py"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taat.config import DEFAULT_CONFIG as CFG  # noqa: E402
from taat.exoskeleton import extract_topology  # noqa: E402
from taat.road_mask import (NON_ROAD, REMOVED_BOUNDARY, ROAD_CONFIRMED, ROAD_INFERRED, UNKNOWN,  # noqa: E402
                            refine_boundary, resolve_unknown, three_state, vote_counts)
from taat.segmentation import ROAD, SIDEWALK, VEHICLE_IDS  # noqa: E402

H, W = 400, 600
CAR = VEHICLE_IDS[2]


def main_branches(topo):
    return [b for b in topo["branches"] if b["kind"] != "connector"]


def test_straight():
    topo, _ = extract_topology(_band(), CFG)
    bs = main_branches(topo)
    assert len(topo["junction_clusters"]) == 0, topo["junction_clusters"]
    assert len(bs) == 1 and bs[0]["kind"] == "straight", [(b["kind"], b["turn_deg"]) for b in bs]
    assert abs(bs[0]["width_px"]["median"] - 80) <= 4, bs[0]["width_px"]
    assert len(topo["gates"]) == 2 and all(g["type"] == "image_border" for g in topo["gates"])
    assert len(topo["routes"]) == 2 and all(r["maneuver"] == "straight" for r in topo["routes"])


def curved_mask():
    m = np.zeros((H, W), np.uint8)
    cv2.circle(m, (0, H), 280, 255, -1)
    cv2.circle(m, (0, H), 200, 0, -1)
    return m


def test_curved():
    topo, cls = extract_topology(curved_mask(), CFG)
    bs = main_branches(topo)
    assert len(bs) == 1 and bs[0]["kind"] == "curved", [(b["kind"], b["turn_deg"]) for b in bs]
    k = abs(bs[0]["mean_curvature_per_px"])
    assert abs(k - 1 / 240) / (1 / 240) < 0.15, k
    # 90 deg arc minus ~half a width (40 px / 240 px = 9.5 deg) excluded at each image-border end
    assert abs(abs(bs[0]["turn_deg"]) - 71) < 6, bs[0]["turn_deg"]
    assert len(topo["gates"]) == 2


def test_frenet_roundtrip():
    topo, cls = extract_topology(curved_mask(), CFG)
    cl = cls[main_branches(topo)[0]["id"]]
    rng = np.random.default_rng(0)
    ang = rng.uniform(-np.pi / 2 + 0.3, -0.3, 200)
    rad = rng.uniform(205, 275, 200)
    pts = np.stack([rad * np.cos(ang), H + rad * np.sin(ang)], 1)
    f = cl.to_frenet(pts)
    back = cl.to_image(f["s"], f["d"])
    err = np.linalg.norm(back - pts, axis=1).max()
    assert err < 1.0, err
    assert np.abs(f["d_norm"]).max() <= 1.15, np.abs(f["d_norm"]).max()
    # d sign: points at larger radius lie on the same side for all samples
    outer = rad > 250
    assert len(set(np.sign(f["d"][outer]))) == 1


def cross_mask(arms=4):
    m = np.zeros((H, W), np.uint8)
    m[160:240, :] = 255
    m[200:, 260:340] = 255
    if arms == 4:
        m[:, 260:340] = 255
    return m


def test_t_junction():
    topo, _ = extract_topology(cross_mask(3), CFG)
    assert len(topo["junction_clusters"]) == 1, topo["junction_clusters"]
    assert len(topo["gates"]) == 3, [g["center"] for g in topo["gates"]]
    assert len(topo["routes"]) == 6 and all(r["through_junction"] for r in topo["routes"])
    man = sorted(r["maneuver"] for r in topo["routes"])
    assert man.count("straight") == 2 and man.count("image_left") == 2 and man.count("image_right") == 2, man


def test_four_way():
    topo, _ = extract_topology(cross_mask(4), CFG)
    assert len(topo["junction_clusters"]) == 1, topo["junction_clusters"]
    assert len(topo["gates"]) == 4
    assert len(topo["routes"]) == 12


def test_three_state_and_unknown():
    maps = [np.full((60, 60), ROAD, np.uint8) for _ in range(5)]
    for m in maps:
        m[:, :15] = SIDEWALK
        m[20:30, 30:40] = CAR          # occluded in every frame, enclosed by road -> inferred
        m[:10, :15] = CAR              # occluded in every frame, enclosed by non-road + border -> unknown
    maps[0][40:50, 40:50] = CAR        # occluded once -> confirmed
    v = vote_counts(maps)
    st = three_state(v, CFG)
    assert st[25, 35] == UNKNOWN and st[5, 5] == UNKNOWN, "unobserved pixels must never be road"
    assert st[45, 45] == ROAD_CONFIRMED and st[30, 5] == NON_ROAD
    st2 = resolve_unknown(st, CFG)
    assert st2[25, 35] == ROAD_INFERRED and st2[5, 5] == UNKNOWN


def test_curb_refinement():
    n = 5
    maps = [np.full((H, W), SIDEWALK, np.uint8) for _ in range(n)]
    for m in maps:
        m[:, 100:500] = ROAD           # segmenter says road incl. curb strip 460..500
    bg = np.full((H, W, 3), (60, 140, 90), np.uint8)      # green verge
    bg[:, 100:460] = (110, 110, 110)                       # asphalt
    bg[:, 295:305] = (240, 240, 240)                       # interior lane marking
    bg[:, 460:500] = (0, 200, 230)                         # yellow curb (BGR)
    v = vote_counts(maps)
    st = three_state(v, CFG)
    st2, info = refine_boundary(st, v, bg, CFG)
    assert (st2[:, 465:495] == REMOVED_BOUNDARY).mean() > 0.95, info
    assert (st2[:, 296:304] == ROAD_CONFIRMED).all(), "interior marking must survive"
    assert (st2[:, 150:450] == ROAD_CONFIRMED).mean() > 0.99


def test_controller_and_prior():
    from taat.controller import decide, traffic_side_weight
    scene = {"fps": 10, "camera_unstable": False, "median_disp_px": 0, "disp_threshold_px": 7,
             "road_vehicle_occupancy": 0.0, "unknown_frac": 0.0}
    st, _ = extract_topology(_band(), CFG)
    a = decide(st, scene, CFG)
    assert a["scene_class"] == "straight_road" and a["utilities"]["motion_linear"]["enabled"]
    assert not a["utilities"]["motion_multi_route"]["enabled"]
    b = decide(extract_topology(cross_mask(4), CFG)[0], scene, CFG)
    assert b["scene_class"] == "intersection" and b["utilities"]["motion_multi_route"]["enabled"]
    c = decide(extract_topology(curved_mask(), CFG)[0], scene, CFG)
    assert c["scene_class"] == "curved_road" and c["utilities"]["motion_curvature_aware"]["enabled"]
    # soft prior: left of travel favoured, right never zero, symmetric under direction flip
    assert traffic_side_weight(0.5, 1, CFG) > 1 > traffic_side_weight(-0.5, 1, CFG) > 0
    assert abs(traffic_side_weight(0.5, 1, CFG) - traffic_side_weight(-0.5, -1, CFG)) < 1e-9
    assert traffic_side_weight(0.5, 1, {**CFG, "traffic_side_strength": 0}) == 1.0


def _band():
    m = np.zeros((H, W), np.uint8)
    m[:, 260:340] = 255
    return m


def test_duplicate_terminals_merged():
    from taat.exoskeleton import _dedup_terminals
    # junction 0; terminals 1 and 2 end 22 px apart (< mean width 60) = one exit seen twice; terminal 3 elsewhere
    nodes = [{"id": i, "xy": xy} for i, xy in enumerate([[100, 100], [100, 300], [120, 310], [100, 0]])]
    edges = [{"a": 0, "b": 1, "path": np.array([[100, 100], [100, 300]], float)},              # 200 px
             {"a": 0, "b": 2, "path": np.array([[100, 100], [105, 200], [120, 310]], float)},  # ~211 px
             {"a": 0, "b": 3, "path": np.array([[100, 100], [100, 0]], float)}]
    _, e = _dedup_terminals(nodes, edges, lambda xy: 30.0)
    # shorter duplicate (0-1) dropped, junction 0 becomes degree 2 and is merged away
    assert [tuple(sorted((x["a"], x["b"]))) for x in e] == [(2, 3)], [(x["a"], x["b"]) for x in e]
    # isolated fragment shorter than its own width is dropped; a long isolated road is kept
    nodes2 = [{"id": i, "xy": xy} for i, xy in enumerate([[50, 396], [50, 399], [300, 0], [300, 399]])]
    edges2 = [{"a": 0, "b": 1, "path": np.array([[50, 396], [50, 399]], float)},
              {"a": 2, "b": 3, "path": np.linspace([300, 0], [300, 399], 50)}]
    _, e2 = _dedup_terminals(nodes2, edges2, lambda xy: 30.0)
    assert [(x["a"], x["b"]) for x in e2] == [(2, 3)]


def _state_from(mask, unknown=None):
    st = np.where(mask > 0, ROAD_CONFIRMED, NON_ROAD).astype(np.uint8)
    if unknown is not None:
        st[unknown] = UNKNOWN
    return st


def test_gate_kinds_and_reliability():
    from taat.reliability import annotate
    # road from the bottom border ending inside the image where segmentation stops (unknown above)
    m = np.zeros((H, W), np.uint8)
    m[150:, 260:340] = 255
    unk = np.zeros((H, W), bool)
    unk[60:150, 250:350] = True
    topo = annotate(extract_topology(m, CFG)[0], _state_from(m, unk), CFG)
    kinds = sorted(g["kind"] for g in topo["gates"])
    assert kinds == ["image_exit", "uncertain_endpoint"], kinds
    assert not next(g for g in topo["gates"] if g["kind"] == "uncertain_endpoint")["confirmed_exit"]
    # tapering road ending inside the image with no unknown around: perspective vanishing point
    t = np.zeros((H, W), np.uint8)
    cv2.fillPoly(t, [np.int32([[150, H - 1], [450, H - 1], [305, 60], [295, 60]])], 255)
    topo2 = annotate(extract_topology(t, CFG)[0], _state_from(t), CFG)
    kinds2 = sorted(g["kind"] for g in topo2["gates"])
    assert kinds2 == ["far_field_vanishing", "image_exit"], kinds2
    assert all(0 < g["reliability"] <= 1 for g in topo2["gates"])


def test_soft_priors_and_zones():
    from taat.reliability import annotate, motion_zones, road_prior, select_motion_model
    m = cross_mask(4)
    st = _state_from(m)
    topo = annotate(extract_topology(m, CFG)[0], st, CFG)
    for g in topo["gates"]:
        tot = sum(r["prior_prob"] for r in topo["routes"] if r["from_gate"] == g["id"]) + topo["off_topology_prob"][g["id"]]
        assert abs(tot - 1) < 1e-3 and topo["off_topology_prob"][g["id"]] >= CFG["off_topology_floor"]
    pr = road_prior(st)
    assert pr.min() > 0 and pr.max() < 1, "road prior must stay soft"
    zone, bid, cover = motion_zones(topo, st, CFG)
    assert select_motion_model(zone, bid, 300, 200)["model"] == "multi_route"
    assert select_motion_model(zone, bid, 30, 200)["model"] == "frenet"
    assert select_motion_model(zone, bid, 30, 30)["model"] == "image_kinematic", "off-road still predicted"


def test_image_kinematic_fallback():
    from taat.motion_fallback import predict_image_kinematic
    track = [[10 + 3 * i, 50 - 2 * i] for i in range(6)]
    pred, sig = predict_image_kinematic(track, 3)
    assert np.allclose(pred, [[28, 38], [31, 36], [34, 34]], atol=1e-6), pred
    assert np.all(np.diff(sig) > 0), "uncertainty grows with horizon"
    p1, s1 = predict_image_kinematic([[5, 5]], 2)
    assert np.allclose(p1, [[5, 5], [5, 5]]) and s1[1] > s1[0]


def test_evidence_interfaces():
    from taat.topology_evidence import (TrajectoryEvidence, fuse_road_confidence, gate_entry_probability,
                                        route_posterior)
    prior = np.array([0.05, 0.5, 0.95])
    assert np.allclose(fuse_road_confidence(prior, np.zeros(3)), prior), "no vehicles is not negative evidence"
    f = fuse_road_confidence(prior, np.full(3, 20.0))
    assert np.all(f > prior) and np.all(f < 1)
    post = route_posterior({(0, 1): 0.6, (0, 2): 0.3, (0, None): 0.1}, {(0, 2): 30})
    assert abs(sum(post.values()) - 1) < 1e-9 and post[(0, 2)] > post[(0, 1)] and post[(0, None)] > 0
    assert gate_entry_probability({}) == 0.5 and gate_entry_probability({"inward": 9, "outward": 1}) > 0.8
    try:
        TrajectoryEvidence((H, W)).add_track({}, {})
        raise AssertionError("trajectory ingestion must not be implemented yet")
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
