"""TAAT motion model (least squares, no Kalman filter).

Default is image-space constant velocity on the track's foot points (reference-frame pixels). Two utilities switch on
only when justified:
  image_accel  quadratic fit, if the last `accel_min_obs` observations are consecutive, confident and fit clearly better
  multi_route  route hypotheses in a reliable junction during occlusion or real directional ambiguity (off by default)
The image hypothesis is always kept, so topology never blocks a match. Sigma grows with horizon, speed, residual and
missed frames.
"""
from dataclasses import dataclass

import numpy as np

from .frenet import Centerline
from .reliability import ZONE_FRENET, ZONE_JUNCTION


@dataclass
class Hypothesis:
    xy: np.ndarray          # predicted foot point (ref px)
    vel: np.ndarray         # predicted image-space velocity (px / frame) at the target time
    sigma: float            # position uncertainty (px)
    mode: str
    weight: float = 1.0     # prior weight in [0, 1]; used as a soft penalty in association
    route: int | None = None


class MotionContext:
    """Topology seen by the tracker. Built from Phase 2 outputs; `None` topology = image-space only."""

    def __init__(self, topo: dict | None = None, zone: np.ndarray | None = None, branch_map: np.ndarray | None = None,
                 cfg: dict | None = None):
        self.topo, self.zone, self.bmap, self.cfg = topo, zone, branch_map, cfg or {}
        self.centerlines, self.routes = {}, []
        if topo is None:
            return
        for b in topo["branches"]:
            self.centerlines[b["id"]] = Centerline(np.array(b["centerline"]), np.array(b["widths"]))
        seen = {}
        for r in topo["routes"]:  # one polyline per undirected route; direction comes from the track velocity
            key = tuple(sorted((r["from_gate"], r["to_gate"])))
            if key in seen or not r["through_junction"]:
                continue
            pts, wds = _route_polyline(topo, r)
            if len(pts) < 3:
                continue
            rel = min(topo["branches"][b]["reliability"] for b in r["branches"])
            back = next((q for q in topo["routes"] if q["from_gate"] == r["to_gate"] and q["to_gate"] == r["from_gate"]), r)
            seen[key] = len(self.routes)
            self.routes.append({"id": len(self.routes), "gates": (r["from_gate"], r["to_gate"]), "cl": Centerline(pts, wds),
                                "reliability": rel, "prior_fwd": r.get("prior_prob", 0.0), "prior_back": back.get("prior_prob", 0.0)})

    @property
    def enabled(self) -> bool:
        return self.topo is not None

    def locate(self, xy) -> tuple[str, int | None, float]:
        """(zone name, branch id, reliability) at a point; outside topology -> ('image', None, 0)."""
        if not self.enabled:
            return "image", None, 0.0
        h, w = self.zone.shape
        x, y = int(np.clip(round(xy[0]), 0, w - 1)), int(np.clip(round(xy[1]), 0, h - 1))
        z = int(self.zone[y, x])
        if z == ZONE_FRENET:
            b = int(self.bmap[y, x])
            return "branch", b, float(self.topo["branches"][b]["reliability"])
        if z == ZONE_JUNCTION:
            c = min(self.topo["junction_clusters"], key=lambda c: np.hypot(*(np.subtract(c["center"], xy))))
            return "junction", None, float(c["reliability"])
        return "image", None, 0.0


def _route_polyline(topo, route):
    cur = topo["gates"][route["from_gate"]]["node"]
    P, Wd = [], []
    for bid in route["branches"]:
        b = topo["branches"][bid]
        xy, wd = np.array(b["centerline"]), np.array(b["widths"])
        fwd = b["nodes"][0] == cur
        P.append(xy if fwd else xy[::-1])
        Wd.append(wd if fwd else wd[::-1])
        cur = b["nodes"][1] if fwd else b["nodes"][0]
    P, Wd = np.vstack(P), np.concatenate(Wd)
    keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-6]  # drop repeated joint points
    return P[keep], Wd[keep]


def fit_motion(t: np.ndarray, x: np.ndarray, max_acc: float, window: int, deg: int | None = None):
    """Least-squares fit of x(t) (N x D) over the last `window` samples. Returns (x_last_fit, v, a, resid_px).
    deg=None: quadratic when >= 5 samples (acceleration clipped), linear when >= 2, static otherwise."""
    t, x = np.asarray(t, float)[-window:], np.asarray(x, float)[-window:]
    if len(t) < 2:
        return x[-1], np.zeros(x.shape[1]), np.zeros(x.shape[1]), 0.0
    tc = t - t[-1]
    deg = (2 if len(t) >= 5 else 1) if deg is None else min(deg, len(t) - 1)
    A = np.stack([tc ** k for k in range(deg + 1)], 1)
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    resid = float(np.sqrt(np.mean(np.sum((A @ coef - x) ** 2, 1))))
    a = np.clip(2 * coef[2], -max_acc, max_acc) if deg == 2 else np.zeros(x.shape[1])
    return coef[0], coef[1], a, resid


def accel_justified(track, cfg: dict, r_lin: float, r_quad: float) -> bool:
    """Observed behaviour justifies acceleration / turning: recent, consecutive, confident observations whose
    quadratic fit is clearly better than the linear one (and the linear misfit is above localisation noise)."""
    n = cfg["accel_min_obs"]
    if len(track.t) < n:
        return False
    t = np.asarray(track.t[-n:])
    if np.any(np.diff(t) != 1) or min(track.scores[-n:]) < cfg["high_conf"]:
        return False
    return r_lin > cfg["loc_sigma_h"] * track.h and r_quad < cfg["accel_resid_ratio"] * r_lin


def predict(track, ctx: MotionContext, frame: int, cfg: dict) -> list[Hypothesis]:
    """Hypotheses for `track` at `frame` (track.t: observed frames, track.foot: ref-px foot points, track.h)."""
    k = frame - track.t[-1]                                # frames since last observation (>= 1)
    miss = max(k - 1, 0)
    h = track.h
    w = cfg["fit_window"]
    p0, v, a, resid = fit_motion(track.t, track.foot, 0.0, w, deg=1)
    mode = "image_cv"
    if len(track.t) >= cfg["accel_min_obs"]:
        pq, vq, aq, rq = fit_motion(track.t, track.foot, cfg["max_accel_h"] * h, cfg["accel_min_obs"], deg=2)
        _, _, _, rl = fit_motion(track.t, track.foot, 0.0, cfg["accel_min_obs"], deg=1)
        if accel_justified(track, cfg, rl, rq):
            p0, v, a, resid, mode = pq, vq, aq, rq, "image_accel"
    speed_h = float(np.linalg.norm(v)) / max(h, 1.0)
    sigma = h * (cfg["sigma_base_h"] + cfg["sigma_speed_growth"] * speed_h * k + cfg["sigma_miss_growth_h"] * miss) + resid
    image = Hypothesis(p0 + v * k + 0.5 * a * k * k, v + a * k, sigma, mode)
    if not cfg.get("topo_motion", True) or not ctx.enabled:
        return [image]
    zone, _, rel = ctx.locate(track.foot[-1])
    if zone == "junction" and rel >= cfg["reliable_min"] and ctx.routes:
        routes = _predict_routes(track, ctx, v, p0, k, sigma, cfg, occluded=miss > 0)
        return [image] + routes
    return [image]


def _predict_routes(track, ctx, v, p0, k, sigma, cfg, occluded: bool):
    """Route hypotheses through a junction, only during occlusion or genuine directional ambiguity. Candidates are
    limited by continuity (|d_norm|), heading and reliability; each moves the observed position along its route
    (displacement only, the position is not snapped to the centreline)."""
    speed = float(np.linalg.norm(v))
    if speed < 0.05 * track.h:
        return []                                            # no direction to disambiguate
    look = max(speed * max(k, 5), track.h)                   # look-ahead distance for divergence
    cands = []
    for r in ctx.routes:
        cl = r["cl"]
        f = cl.to_frenet(p0)
        dn, s, d = float(f["d_norm"][0]), float(f["s"][0]), float(f["d"][0])
        if abs(dn) > cfg["route_max_dnorm"]:
            continue                                         # continuity: track is not on this route
        ahead = cl.to_image(min(s + 1, cl.length), 0)[0] - cl.to_image(max(s - 1, 0), 0)[0]
        tan = ahead / max(np.linalg.norm(ahead), 1e-9)
        cos = float(v @ tan) / speed
        if abs(cos) < cfg["route_min_cos"]:
            continue                                         # heading inconsistent with the route
        direction = 1.0 if cos >= 0 else -1.0
        s_look = float(np.clip(s + direction * look, 0, cl.length))
        fut = cl.to_image(s_look, d)[0] - cl.to_image(s, d)[0]
        prior = r["prior_fwd"] if direction > 0 else r["prior_back"]
        score = r["reliability"] * abs(cos) * (0.5 + prior) * (1 - abs(dn) / (2 * cfg["route_max_dnorm"]))
        cands.append((score, r, s, d, direction, fut / max(np.linalg.norm(fut), 1e-9)))
    if not cands:
        return []
    cands.sort(key=lambda c: -c[0])
    top = cands[:cfg["route_max_hypotheses"]]
    spread = max(np.degrees(np.arccos(np.clip(a[5] @ b[5], -1, 1))) for a in top for b in top)
    if not occluded and (len(top) < 2 or spread < cfg["route_ambiguity_deg"]):
        return []                                            # unambiguous and observed: image-space is enough
    out = []
    for score, r, s, d, direction, _ in top:
        cl = r["cl"]
        s1 = float(np.clip(s + direction * speed * k, 0, cl.length))
        disp = cl.to_image(s1, d)[0] - cl.to_image(s, d)[0]
        xy = p0 + disp                                       # anchored on the observed position
        nxt = cl.to_image(float(np.clip(s1 + direction, 0, cl.length)), d)[0] - cl.to_image(s1, d)[0]
        out.append(Hypothesis(xy, nxt / max(np.linalg.norm(nxt), 1e-9) * speed, sigma, "multi_route",
                              weight=cfg["route_weight"] * float(np.clip(score, 0.1, 1.0)), route=r["id"]))
    return out
