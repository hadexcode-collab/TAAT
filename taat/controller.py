"""Topology-aware adaptive controller: decides which utilities later phases run, and why.

Decisions only. Every utility gets {enabled, reason, evidence, params}; nothing is video-specific.
"""
import math

import numpy as np


def _d(enabled, reason, evidence=None, params=None):
    return {"enabled": bool(enabled), "reason": reason, "evidence": evidence or {}, "params": params or {}}


def classify_scene(topo: dict) -> str:
    main = [b for b in topo["branches"] if b["kind"] != "connector"]
    if topo["junction_clusters"] and len(topo["gates"]) >= 3:
        return "intersection"
    if any(b["kind"] == "curved" for b in main):
        return "curved_road"
    return "straight_road"


def decide(topo: dict, scene: dict, cfg: dict) -> dict:
    """scene: {fps, camera_unstable, median_disp_px, road_vehicle_occupancy, unknown_frac}"""
    w, h = topo["image_size"]
    main = [b for b in topo["branches"] if b["kind"] != "connector"]
    straight = [b["id"] for b in main if b["kind"] == "straight"]
    curved = [b["id"] for b in main if b["kind"] == "curved"]
    n_j = len(topo["junction_clusters"])
    gates = topo["gates"]
    jroutes = [r for r in topo["routes"] if r["through_junction"]]
    exits_per_gate = {g["id"]: len({r["to_gate"] for r in jroutes if r["from_gate"] == g["id"]}) for g in gates}

    # widths along main branches, ignoring samples cut by the frame border or inside junction discs
    # (clearance there measures the junction area, not road width)
    ws = []
    for b in main:
        xy, wd = np.array(b["centerline"]), np.array(b["widths"])
        ok = (xy[:, 0] > wd / 2) & (xy[:, 1] > wd / 2) & (xy[:, 0] < w - wd / 2) & (xy[:, 1] < h - wd / 2)
        for c in topo["junction_clusters"]:
            ok &= np.hypot(*(xy - c["center"]).T) > c["radius_px"]
        ws.extend(wd[ok])
    ws = np.array(ws) if ws else np.array([0.0])
    p10, p50, p90 = (float(np.percentile(ws, q)) for q in (10, 50, 90))
    width_ratio = p90 / max(p10, 1e-6)
    coast = int(round(cfg["coast_seconds"] * scene["fps"]))
    occ = scene["road_vehicle_occupancy"]
    persp = width_ratio >= cfg["perspective_width_ratio"]

    d = {}
    d["camera_motion_compensation"] = _d(
        scene["camera_unstable"],
        "median frame-to-reference displacement exceeds threshold; register frames before using static geometry"
        if scene["camera_unstable"] else "camera static within threshold; static geometry valid without registration",
        {"median_disp_px": scene["median_disp_px"], "threshold_px": scene["disp_threshold_px"]})
    d["motion_linear"] = _d(
        straight, f"{len(straight)} straight branch(es)" if straight else "no straight branches",
        {"branches": straight}, {"model": "constant velocity along s_w (road widths/frame), lateral d_norm mean-reverting"})
    d["motion_curvature_aware"] = _d(
        curved, f"{len(curved)} curved branch(es)" if curved else "no curved branches",
        {"branches": curved, "turn_deg": {b["id"]: b["turn_deg"] for b in main if b["kind"] == "curved"}},
        {"model": "constant speed along centerline arc (Frenet s), heading from centerline tangent"})
    d["motion_multi_route"] = _d(
        n_j > 0 and any(v >= 2 for v in exits_per_gate.values()),
        f"{n_j} junction cluster(s); gates with >=2 reachable exits" if n_j else "no junctions: single route per branch",
        {"junction_clusters": n_j, "exits_per_gate": exits_per_gate},
        {"hypotheses": "one per candidate route from the entry gate; prune by lateral/heading consistency"})
    d["perspective_aware_detection"] = _d(
        persp,
        f"road width varies {width_ratio:.1f}x across the image (>= {cfg['perspective_width_ratio']}): scale changes with depth"
        if persp else f"road width ratio {width_ratio:.1f}x < {cfg['perspective_width_ratio']}: near-uniform scale",
        {"width_px_p10": round(p10, 1), "width_px_p50": round(p50, 1), "width_px_p90": round(p90, 1),
         "width_ratio_p90_p10": round(width_ratio, 2)},
        {"far_field_upscale": round(min(3.0, p90 / max(p10, 1e-6)), 2),
         "far_field_rule": "regions where local road width < p50 get tiled/upscaled detection"} if persp else {})
    occl = occ >= cfg["occupancy_enable_frac"] or n_j > 0
    d["occlusion_recovery"] = _d(
        occl,
        "; ".join(filter(None, [f"vehicle occupancy of road {occ:.3f} >= {cfg['occupancy_enable_frac']}"
                                if occ >= cfg["occupancy_enable_frac"] else "",
                                "junction(s) present: crossing trajectories occlude each other" if n_j else ""]))
        or "low occupancy and no junctions",
        {"road_vehicle_occupancy": round(occ, 4), "unknown_road_frac": round(scene["unknown_frac"], 4)},
        {"branch_max_coast_frames": coast,
         "junction_max_coast_frames": int(round(coast * 1.5)) if n_j else None,
         "far_field_max_coast_frames": int(round(coast * 1.5)) if persp else None,
         "reacquire_along": "predicted Frenet path / candidate routes"} if occl else {})
    d["gate_monitoring"] = _d(
        len(gates) > 0, f"{len(gates)} gate(s) found" if gates else "no gates",
        {"gates": [{"id": g["id"], "kind": g.get("kind", g["type"]), "reliability": g.get("reliability"),
                    "center": g["center"]} for g in gates]},
        {"direction": "unknown a priori; learned from observed crossings"})
    d["behavior_learning"] = {
        "gate_direction": _d(len(gates) >= 2, "learn which gates act as entries/exits from crossings",
                             {"gates": len(gates)}),
        "route_frequency": _d(bool(jroutes), "multiple candidate routes through junctions" if jroutes
                              else "no junction routes to learn", {"junction_routes": len(jroutes)}),
        "lateral_lane_profile": _d(p50 >= cfg["min_width_px_lane_profile"],
                                   f"median road width {p50:.0f}px vs min {cfg['min_width_px_lane_profile']}px",
                                   {"width_px_p50": round(p50, 1)}),
        "speed_profile": _d(any(b["length_widths"] >= 3 for b in main),
                            "branches long enough (>=3 widths) to learn speed along s_w",
                            {"max_branch_length_widths": max([b["length_widths"] for b in main], default=0)}),
    }
    cover = scene.get("zone_coverage", {})
    weak_b = [b["id"] for b in main if b.get("reliability", 1.0) < cfg["reliable_branch_min"]]
    weak_g = [g["id"] for g in gates if not g.get("confirmed_exit", True)]
    fb = cover.get("image_kinematic_fallback", 0.0)
    d["image_kinematic_fallback"] = _d(
        fb >= 0.01 or weak_b or weak_g,
        f"{fb:.1%} of road-ish area has no reliable topology; {len(weak_b)} weak branch(es), "
        f"{len(weak_g)} unconfirmed gate(s)" if (fb >= 0.01 or weak_b or weak_g) else "topology reliable everywhere",
        {"zone_coverage": cover, "weak_branches": weak_b, "unconfirmed_gates": weak_g},
        {"model": "least-squares constant velocity in image px (taat/motion_fallback.py), no Kalman",
         "selector": "taat.reliability.select_motion_model(zone, branch_map, x, y)"})
    d["topology_soft_prior"] = _d(
        True, "topology only re-weights: detection runs on the full frame, off-road/unknown pixels keep prior "
              ">= 0.05, every source gate reserves off-topology route mass",
        {"off_topology_prob": topo.get("off_topology_prob", {})},
        {"road_prior_by_state": "taat.reliability.STATE_PRIOR", "never_masks_detections": True})
    d["trajectory_topology_refinement"] = _d(
        False, "interface ready (taat/topology_evidence.py); needs vehicle detection + custom tracking first",
        {}, {"updates": ["road confidence", "gate entry/exit probability", "route posteriors", "new gate candidates"]})
    d["traffic_side_prior"] = _d(
        cfg["traffic_side_strength"] > 0,
        f"configurable soft prior: {cfg['traffic_side']}-hand traffic; weights lateral offset per travel direction, "
        "never forbids a state; outweighed by learned gate directions",
        {}, {"side": cfg["traffic_side"], "strength": cfg["traffic_side_strength"]})
    return {"scene_class": classify_scene(topo), "utilities": d}


def traffic_side_weight(d_norm: float, direction: int, cfg: dict) -> float:
    """Soft prior weight in [1-strength, 1+strength] for a vehicle at lateral d_norm moving in +s (1) or -s (-1).

    d > 0 is left of +s. Left-hand traffic favours the left side of the travel direction. Never 0.
    """
    side = 1 if cfg["traffic_side"] == "left" else -1
    s = min(max(cfg["traffic_side_strength"], 0.0), 0.99)
    return 1.0 + s * math.tanh(2.0 * d_norm * direction * side)
