"""Association: normalised multi-cue costs with adaptive weights, solved with SciPy's Hungarian assignment.

Every term is in [0, 1]. The only hard constraint is the uncertainty gate; topology and class never veto a pair.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from .appearance import distance

INF = 1e6


def iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)


def box_at_foot(foot, w, h):
    return np.array([foot[0] - w / 2, foot[1] - h, foot[0] + w / 2, foot[1]])


def adaptive_weights(cfg, side_px, topo_rel, missed, crowded, junction, moving) -> dict:
    """Scene complexity, vehicle size, topology reliability and occlusion change the cue mix."""
    w = dict(cfg["weights"])
    if side_px < cfg["tiny_side_px"]:
        w["app"] *= 0.2                         # a few pixels of colour say little about identity
    elif side_px < cfg["small_side_px"]:
        w["app"] *= 0.5
    w["topo"] *= topo_rel                       # unreliable topology fades out, never vetoes
    if missed > 0:
        w["iou"] *= 0.5                         # stale box after occlusion
        w["pos"] *= 1.2
    if crowded:
        w["app"] *= 1.5                         # several candidates inside the gate: disambiguate
        w["dir"] *= 1.5
    if junction:
        w["dir"] *= 1.3                         # crossing trajectories
    if not moving:
        w["dir"] = 0.0                          # no reliable heading
    s = sum(w.values())
    return {k: v / s for k, v in w.items()}


def pair_cost(trk, hyps, det, ctx, cfg, crowded):
    """Best cost over the track's motion hypotheses, with the per-term breakdown (or INF if outside all gates)."""
    best = None
    for hp in hyps:
        dist = float(np.linalg.norm(det["foot"] - hp.xy))
        gate = cfg["gate_k"] * (hp.sigma + 0.5 * trk.h)
        if dist > gate:
            continue
        c_pos = min(1.0, dist / gate + 0.3 * (1.0 - hp.weight))
        if best is None or c_pos < best[0]:
            best = (c_pos, hp)
    if best is None:
        return INF, None
    c_pos, hp = best
    pred_box = box_at_foot(hp.xy, trk.w, trk.h)
    c = {"pos": c_pos, "iou": 1.0 - iou(pred_box, det["box_ref"])}
    hd, wd = det["box_ref"][3] - det["box_ref"][1], det["box_ref"][2] - det["box_ref"][0]
    c["scale"] = min(1.0, (abs(np.log(max(hd, 1) / trk.h)) + abs(np.log(max(wd, 1) / trk.w))) / (2 * np.log(2)))
    speed = float(np.linalg.norm(hp.vel))
    moving = speed > 0.05 * trk.h
    disp = det["foot"] - trk.foot[-1]
    if moving and np.linalg.norm(disp) > 0.1 * trk.h:
        c["dir"] = (1.0 - float(disp @ hp.vel) / (np.linalg.norm(disp) * speed)) / 2
    else:
        c["dir"] = 0.0
        moving = False
    d_app = distance(trk.app, det.get("feat"))
    c["app"] = d_app if d_app is not None else 0.0
    # topology = weak contextual cue: lateral consistency when both lie on the same reliable branch, a small cost
    # for a branch change; it never makes a pair infeasible and its base weight is small
    topo_rel = 0.0
    c["topo"] = 0.0
    if ctx.enabled and cfg.get("topo_cost", True):
        z_d, b_d, r_d = ctx.locate(det["foot"])
        z_t, b_t, r_t = ctx.locate(trk.foot[-1])
        if z_d == "branch" and z_t == "branch":
            topo_rel = min(r_d, r_t)
            if b_d == b_t:
                dn = ctx.centerlines[b_t].to_frenet(np.vstack([trk.foot[-1], det["foot"]]))["d_norm"]
                c["topo"] = min(1.0, abs(float(dn[1] - dn[0])))
            else:
                c["topo"] = 0.3
    c["cls"] = 1.0 - float(trk.class_probs @ det["cls"])
    side = float(np.sqrt(max(hd, 1) * max(wd, 1)))
    wts = adaptive_weights(cfg, side, topo_rel, trk.missed, crowded, hp.mode == "multi_route", moving)
    if d_app is None:
        wts["app"] = 0.0
        s = sum(wts.values())
        wts = {k: v / s for k, v in wts.items()}
    return float(sum(wts[k] * c[k] for k in c)), {"hyp": hp, "terms": c, "weights": wts}


def associate(tracks, hyps, dets, ctx, cfg, max_cost):
    """Hungarian assignment (SciPy is only the solver). Returns matches [(ti, di, info)], unmatched t, unmatched d."""
    if not tracks or not dets:
        return [], list(range(len(tracks))), list(range(len(dets)))
    feet = np.array([d["foot"] for d in dets])
    C = np.full((len(tracks), len(dets)), INF)
    infos = {}
    for i, trk in enumerate(tracks):
        reach = max(cfg["gate_k"] * (hp.sigma + 0.5 * trk.h) for hp in hyps[i])
        near = np.flatnonzero(np.min([np.linalg.norm(feet - hp.xy, axis=1) for hp in hyps[i]], axis=0) <= reach)
        crowded = len(near) > 1
        for j in near:
            cost, info = pair_cost(trk, hyps[i], dets[j], ctx, cfg, crowded)
            if cost < INF:
                C[i, j] = cost
                infos[(i, j)] = info
    rows, cols = linear_sum_assignment(C)
    matches = [(i, j, infos[(i, j)]) for i, j in zip(rows, cols) if C[i, j] <= max_cost]
    mt, md = {m[0] for m in matches}, {m[1] for m in matches}
    return matches, [i for i in range(len(tracks)) if i not in mt], [j for j in range(len(dets)) if j not in md]
