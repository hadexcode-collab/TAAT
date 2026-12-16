"""Topology reliability and soft priors.

Topology is a prior, never a constraint: every probability here is kept strictly inside (0, 1), detections
are never masked by it, and unreliable regions fall back to image-space kinematics.
"""
import cv2
import numpy as np

from .road_mask import (MANUAL_REMOVED, MANUAL_ROAD, NON_ROAD, REMOVED_BOUNDARY, ROAD_CONFIRMED, ROAD_INFERRED,
                        UNKNOWN)

# soft per-pixel road prior by state; never 0 or 1
STATE_PRIOR = {NON_ROAD: 0.05, ROAD_CONFIRMED: 0.95, ROAD_INFERRED: 0.75, UNKNOWN: 0.5, REMOVED_BOUNDARY: 0.2,
               MANUAL_ROAD: 0.9, MANUAL_REMOVED: 0.1}
ZONE_OFF_ROAD, ZONE_FRENET, ZONE_JUNCTION, ZONE_FALLBACK = 0, 1, 2, 3
ZONE_NAMES = {ZONE_OFF_ROAD: "off_road_prior", ZONE_FRENET: "frenet_branch", ZONE_JUNCTION: "junction_multi_route",
              ZONE_FALLBACK: "image_kinematic_fallback"}


def road_prior(state: np.ndarray) -> np.ndarray:
    lut = np.full(256, 0.5, np.float32)
    for k, v in STATE_PRIOR.items():
        lut[k] = v
    return lut[state]


def _corridor(shape, xy, widths) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    p = np.int32(np.round(xy))
    for i in range(len(p) - 1):
        cv2.line(m, tuple(map(int, p[i])), tuple(map(int, p[i + 1])), 1, max(1, int(widths[i])))
    return m > 0


def _disc(shape, center, r) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.circle(m, tuple(int(round(c)) for c in center), max(1, int(r)), 1, -1)
    return m > 0


def unknown_beyond(state: np.ndarray, tip_xy, inward_dir, width: float) -> float:
    """UNKNOWN share just beyond a skeleton tip (skeleton ends ~half a width inside the mask end)."""
    probe = np.asarray(tip_xy, float) - np.asarray(inward_dir, float) * width / 2
    d = _disc(state.shape, probe, max(0.75 * width, 15))
    return float((state[d] == UNKNOWN).sum() / max(int(d.sum()), 1))


def annotate(topo: dict, state: np.ndarray, cfg: dict) -> dict:
    """Add reliability (0..1) to branches, junctions and gates; gate kind; soft route priors. In place."""
    unk = state == UNKNOWN
    inferred = np.isin(state, (ROAD_INFERRED, MANUAL_ROAD))
    for b in topo["branches"]:
        cor = _corridor(state.shape, np.array(b["centerline"]), 1.5 * np.array(b["widths"]))
        n = max(int(cor.sum()), 1)
        uf, inf = float(unk[cor].sum() / n), float(inferred[cor].sum() / n)
        b["reliability"] = round((1 - uf) * (1 - 0.5 * inf), 3)
        b["unknown_frac_corridor"] = round(uf, 3)
    for c in topo["junction_clusters"]:
        d = _disc(state.shape, c["center"], c["radius_px"])
        c["reliability"] = round(1 - float(unk[d].sum() / max(int(d.sum()), 1)), 3)
    for g in topo["gates"]:
        b = topo["branches"][g["branch"]]
        uf = unknown_beyond(state, g["center"], g["inward_dir"], g["width_px"])
        if g["type"] == "image_border":
            kind, base = "image_exit", 1.0          # road provably leaves the field of view here
        elif (b["length_outside_junction_widths"] >= 2 and b["width_px"]["median_outside_junction"]
              and g["width_px"] < cfg["vanishing_width_frac"] * b["width_px"]["median_outside_junction"]):
            kind, base = "far_field_vanishing", 0.8  # road narrows into the distance: an exit by perspective
        elif uf >= cfg["uncertain_unknown_frac"]:
            kind, base = "uncertain_endpoint", 0.3   # skeleton stops where segmentation stops, not the road
        else:
            kind, base = "interior_end", 0.5         # dead end, occluder or truncated mask
        g["kind"] = kind
        g["confirmed_exit"] = kind in ("image_exit", "far_field_vanishing")
        g["unknown_frac_around"] = round(uf, 3)
        g["reliability"] = round(base * b["reliability"], 3)

    # soft route priors per source gate; mass reserved for moves the topology does not contain
    rel_g = {g["id"]: g["reliability"] for g in topo["gates"]}
    topo["off_topology_prob"] = {}
    for g in topo["gates"]:
        rs = [r for r in topo["routes"] if r["from_gate"] == g["id"]]
        wts = [rel_g[r["to_gate"]] * min(topo["branches"][i]["reliability"] for i in r["branches"]) for r in rs]
        p_off = max(cfg["off_topology_floor"], 1 - max(wts, default=0.0))
        tot = sum(wts)
        for r, wt in zip(rs, wts):
            r["prior_prob"] = round((1 - p_off) * wt / tot, 4) if tot > 0 else 0.0
        topo["off_topology_prob"][g["id"]] = round(p_off if tot > 0 else 1.0, 4)
    return topo


def motion_zones(topo: dict, state: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """Per-pixel motion-model zone + branch id. Road-ish = prior >= 0.5 (road or unknown)."""
    prior = road_prior(state)
    roadish = prior >= 0.5
    zone = np.where(roadish, ZONE_FALLBACK, ZONE_OFF_ROAD).astype(np.uint8)
    bid = np.full(state.shape, -1, np.int16)
    for b in sorted(topo["branches"], key=lambda b: b["reliability"]):
        if b["kind"] == "connector" or b["reliability"] < cfg["reliable_branch_min"]:
            continue
        cor = _corridor(state.shape, np.array(b["centerline"]), np.array(b["widths"])) & roadish
        zone[cor], bid[cor] = ZONE_FRENET, b["id"]
    for c in topo["junction_clusters"]:
        zone[_disc(state.shape, c["center"], c["radius_px"]) & roadish] = ZONE_JUNCTION
    n = max(int(roadish.sum()), 1)
    cover = {ZONE_NAMES[z]: round(float((zone[roadish] == z).sum() / n), 4) for z in (ZONE_FRENET, ZONE_JUNCTION, ZONE_FALLBACK)}
    return zone, bid, cover


def select_motion_model(zone: np.ndarray, bid: np.ndarray, x: float, y: float) -> dict:
    """Interface for the tracker: which predictor to use at an image position. Off-road positions are still
    predicted (image-space fallback): topology never forbids a state."""
    h, w = zone.shape
    xi, yi = int(np.clip(round(x), 0, w - 1)), int(np.clip(round(y), 0, h - 1))
    z = int(zone[yi, xi])
    return {"zone": ZONE_NAMES[z],
            "model": {ZONE_FRENET: "frenet", ZONE_JUNCTION: "multi_route"}.get(z, "image_kinematic"),
            "branch": int(bid[yi, xi]) if z == ZONE_FRENET else None}
