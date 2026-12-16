"""Road exoskeleton: skeleton graph -> branches (centerline, width, curvature), junctions, gates, routes."""
import heapq
import math

import cv2
import numpy as np
from skimage.morphology import skeletonize

from .frenet import Centerline

_RING = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]  # (dy, dx), circular order


def _crossing_number(sk: np.ndarray) -> np.ndarray:
    """Number of 0->1 transitions around each pixel: 1 = endpoint, 2 = path, >=3 = junction (staircase-safe)."""
    p = np.pad(sk, 1)
    h, w = sk.shape
    ring = [p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] for dy, dx in _RING]
    cn = sum(((ring[i] == 0) & (ring[(i + 1) % 8] == 1)).astype(np.int32) for i in range(8))
    nb = sum(r.astype(np.int32) for r in ring)
    cn[(nb == 1)] = 1
    return cn * sk


def skeleton_graph(sk: np.ndarray) -> tuple[list[dict], list[dict]]:
    """Nodes [{id, xy}] and edges [{a, b, path (N,2) xy}] of a 1-px skeleton."""
    sk = (sk > 0).astype(np.uint8)
    cn = _crossing_number(sk)
    nodepx = ((cn == 1) | (cn >= 3)).astype(np.uint8)
    n, lab, _, cent = cv2.connectedComponentsWithStats(nodepx, connectivity=8)
    nodes = [{"id": i - 1, "xy": cent[i].tolist()} for i in range(1, n)]
    h, w = sk.shape
    visited = np.zeros_like(sk, bool)
    edges, direct = [], set()

    def nbrs(y, x):
        for dy, dx in ((-1, 0), (0, 1), (1, 0), (0, -1), (-1, 1), (1, 1), (1, -1), (-1, -1)):  # 4-conn first
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w and sk[yy, xx]:
                yield yy, xx

    for y0, x0 in zip(*np.nonzero(nodepx)):
        a = lab[y0, x0]
        for y1, x1 in nbrs(y0, x0):
            b = lab[y1, x1]
            if b == a:
                continue
            if b > 0:
                key = (min(a, b), max(a, b))
                if key not in direct:
                    direct.add(key)
                    edges.append({"a": a - 1, "b": b - 1, "path": np.array([[x0, y0], [x1, y1]], float)})
                continue
            if visited[y1, x1]:
                continue
            path, prev, cur, end = [(y0, x0), (y1, x1)], (y0, x0), (y1, x1), None
            visited[y1, x1] = True
            while True:
                nb = [q for q in nbrs(*cur) if q != prev]
                hit = [q for q in nb if lab[q] > 0 and (lab[q] != a or len(path) > 3)]
                if hit:
                    end = hit[0]
                    path.append(end)
                    break
                nxt = [q for q in nb if lab[q] == 0 and not visited[q]]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
                visited[cur] = True
                path.append(cur)
            if end is not None:
                edges.append({"a": a - 1, "b": lab[end] - 1,
                              "path": np.array([[x, y] for y, x in path], float)})
    return nodes, edges


def _degrees(n_nodes, edges):
    deg = np.zeros(n_nodes, int)
    for e in edges:
        deg[e["a"]] += 1
        deg[e["b"]] += 1
    return deg


def _prune(sk: np.ndarray, dt: np.ndarray, factor: float, iters: int = 15) -> np.ndarray:
    """Remove terminal spurs shorter than factor * local half-width at their junction."""
    sk = sk.copy()
    for _ in range(iters):
        nodes, edges = skeleton_graph(sk)
        deg = _degrees(len(nodes), edges)
        removed = False
        for e in edges:
            da, db = deg[e["a"]], deg[e["b"]]
            if (da == 1) == (db == 1):
                continue  # not a spur (both ends terminal, or both junction)
            tn = e["a"] if da == 1 else e["b"]
            tx, ty = nodes[tn]["xy"]
            if tx < 2 or ty < 2 or tx > sk.shape[1] - 3 or ty > sk.shape[0] - 3:
                continue  # leaves through the crop edge: a real exit, not a spur
            jn = e["b"] if da == 1 else e["a"]
            jx, jy = np.round(nodes[jn]["xy"]).astype(int)
            length = np.linalg.norm(np.diff(e["path"], axis=0), axis=1).sum()
            if length < factor * dt[jy, jx]:
                pts = e["path"].astype(int)
                end_j = pts[-1] if da == 1 else pts[0]
                for x, y in pts:
                    if (x, y) != tuple(end_j):
                        sk[y, x] = 0
                removed = True
        if not removed:
            break
        sk = skeletonize(sk > 0).astype(np.uint8)
    return sk


def _merge_degree2(nodes, edges):
    """Concatenate edges through degree-2 nodes."""
    while True:
        deg = _degrees(len(nodes), edges)
        cand = [i for i in range(len(nodes)) if deg[i] == 2 and not nodes[i].get("dead")]
        done = True
        for i in cand:
            es = [e for e in edges if i in (e["a"], e["b"])]
            if len(es) != 2 or es[0] is es[1] or es[0]["a"] == es[0]["b"]:
                continue
            e1, e2 = es
            p1 = e1["path"] if e1["b"] == i else e1["path"][::-1]
            o1 = e1["a"] if e1["b"] == i else e1["b"]
            p2 = e2["path"] if e2["a"] == i else e2["path"][::-1]
            o2 = e2["b"] if e2["a"] == i else e2["a"]
            edges = [e for e in edges if e is not e1 and e is not e2]
            edges.append({"a": o1, "b": o2, "path": np.vstack([p1, p2[1:]])})
            nodes[i]["dead"] = True
            done = False
            break
        if done:
            return nodes, edges


def _end_halfwidth(e, terminal, clearance) -> float:
    """Median clearance over the last 30 % of a terminal edge (the tip itself sits next to the boundary)."""
    p = e["path"] if e["a"] == terminal else e["path"][::-1]
    return float(np.median([clearance(q) for q in p[:max(3, int(0.3 * len(p)))]]))


def _dedup_terminals(nodes, edges, clearance, factor: float = 1.0):
    """Two terminal branches ending closer than their mean local width describe the same exit (a split
    skeleton end): drop the shorter one, but only if it hangs off a junction so nothing gets disconnected."""
    plen = lambda e: float(np.linalg.norm(np.diff(e["path"], axis=0), axis=1).sum())
    deg = _degrees(len(nodes), edges)
    # isolated fragment (both ends terminal) shorter than its own width: clipping/border artefact
    edges = [e for e in edges if not (deg[e["a"]] == 1 and deg[e["b"]] == 1 and
                                      plen(e) < 2 * float(np.median([clearance(q) for q in e["path"]])))]
    while True:
        deg = _degrees(len(nodes), edges)
        terms = [i for i in range(len(nodes)) if deg[i] == 1]
        edge_of = {i: next(e for e in edges if i in (e["a"], e["b"])) for i in terms}
        drop = None
        for k, a in enumerate(terms):
            for b in terms[k + 1:]:
                ea, eb = edge_of[a], edge_of[b]
                if ea is eb:
                    continue
                pa, pb = np.array(nodes[a]["xy"]), np.array(nodes[b]["xy"])
                # sum of half-widths = mean local width; tips must see each other through the road mask
                limit = factor * (_end_halfwidth(ea, a, clearance) + _end_halfwidth(eb, b, clearance))
                if np.linalg.norm(pa - pb) >= limit or min(clearance(q) for q in np.linspace(pa, pb, 10)) <= 0:
                    continue
                e, t = (ea, a) if plen(ea) < plen(eb) else (eb, b)
                if deg[e["b"] if e["a"] == t else e["a"]] >= 3:
                    drop = e
                    break
            if drop is not None:
                break
        if drop is None:
            return nodes, edges
        edges = [e for e in edges if e is not drop]
        nodes, edges = _merge_degree2(nodes, edges)


def _ends_in_unknown(state, xy, wid, tip_is_start, cfg) -> bool:
    if state is None:
        return False
    from .reliability import unknown_beyond
    pts, ws = (xy, wid) if tip_is_start else (xy[::-1], wid[::-1])
    k = min(len(pts) - 1, max(1, int(ws[0] / cfg["resample_step_px"] / 2)))
    t = pts[k] - pts[0]
    return unknown_beyond(state, pts[0], t / max(np.linalg.norm(t), 1e-9), ws[0]) >= cfg["uncertain_unknown_frac"]


def _clip_to_image(nodes, edges, pad, w, h):
    """Shift padded-coordinate graph to image coordinates; edges leaving the image end at new border nodes."""
    out_nodes = [{"id": n["id"], "xy": [n["xy"][0] - pad, n["xy"][1] - pad]} for n in nodes]
    inside = lambda p: (p[:, 0] >= 0) & (p[:, 0] <= w - 1) & (p[:, 1] >= 0) & (p[:, 1] <= h - 1)
    out_edges = []
    for e in edges:
        p = e["path"] - pad
        ins = inside(p)
        if not ins.any():
            continue
        idx = np.flatnonzero(ins)
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        for r in runs:
            if len(r) < 2:
                continue
            ends = []
            for k, orig in ((r[0], e["a"]), (r[-1], e["b"])):
                at_path_end = k in (0, len(p) - 1)
                if at_path_end:
                    ends.append(orig)
                else:
                    out_nodes.append({"id": len(out_nodes), "xy": p[k].tolist()})
                    ends.append(len(out_nodes) - 1)
            out_edges.append({"a": ends[0], "b": ends[1], "path": p[r]})
    return out_nodes, out_edges


def _smooth_branch(path, dt_pad, pad, cfg):
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    if s[-1] < 2:
        return None
    step = cfg["resample_step_px"] / 2.5  # fine resample before smoothing
    ss = np.arange(0, s[-1] + 1e-9, step)
    xy = np.stack([np.interp(ss, s, path[:, 0]), np.interp(ss, s, path[:, 1])], 1)
    wid = 2 * dt_pad[np.clip(np.round(xy[:, 1] + pad).astype(int), 0, dt_pad.shape[0] - 1),
                     np.clip(np.round(xy[:, 0] + pad).astype(int), 0, dt_pad.shape[1] - 1)]
    sigma = max(2.0, cfg["smooth_sigma_widths"] * float(np.median(wid)) / step)
    r = int(3 * sigma)
    if len(xy) > 2 * r + 1:
        g = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
        g /= g.sum()
        padded = np.pad(xy, ((r, r), (0, 0)), mode="reflect", reflect_type="odd")
        xy = np.stack([np.convolve(padded[:, i], g, "valid") for i in range(2)], 1)
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    n = max(3, int(round(s[-1] / cfg["resample_step_px"])) + 1)
    ss = np.linspace(0, s[-1], n)
    xy = np.stack([np.interp(ss, s, xy[:, 0]), np.interp(ss, s, xy[:, 1])], 1)
    wid = 2 * dt_pad[np.clip(np.round(xy[:, 1] + pad).astype(int), 0, dt_pad.shape[0] - 1),
                     np.clip(np.round(xy[:, 0] + pad).astype(int), 0, dt_pad.shape[1] - 1)]
    dx, dy = np.gradient(xy[:, 0], ss), np.gradient(xy[:, 1], ss)
    ddx, ddy = np.gradient(dx, ss), np.gradient(dy, ss)
    curv = (dx * ddy - dy * ddx) / np.maximum((dx ** 2 + dy ** 2) ** 1.5, 1e-9)  # 1/px, + = clockwise on screen
    heading = np.unwrap(np.arctan2(dy, dx))
    return xy, np.maximum(wid, 1.0), curv, heading


def extract_topology(mask: np.ndarray, cfg: dict, state: np.ndarray | None = None) -> dict:
    """state (optional three-state map): stubs ending at UNKNOWN are kept (truncated arms, not artefacts)."""
    h, w = mask.shape
    binm = (mask > 0).astype(np.uint8)
    # pad with ROAD: the image border is not a road boundary, so clearance (and the medial axis) ignores it.
    # Full-res clearance (cheap) is used for widths; the skeleton runs at reduced scale (thinning cost grows
    # with region thickness, and the padding is thick).
    pad = int(cfg["pad_frac"] * max(h, w))
    dt_pad = cv2.distanceTransform(cv2.copyMakeBorder(binm, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=1),
                                   cv2.DIST_L2, 5)
    sc = cfg["skeleton_scale"]
    small = (cv2.resize(binm.astype(np.float32), None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8)
    hs, ws_ = small.shape
    ps = int(cfg["pad_frac"] * max(hs, ws_))
    m = cv2.copyMakeBorder(small, ps, ps, ps, ps, cv2.BORDER_CONSTANT, value=1)
    m = (cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(1.0, 3 * sc)) > 0.5).astype(np.uint8)
    sk = skeletonize(m > 0).astype(np.uint8)
    mg = 3  # only the image (+ small margin) matters from here on
    sk, m = sk[ps - mg:ps + hs + mg, ps - mg:ps + ws_ + mg], m[ps - mg:ps + hs + mg, ps - mg:ps + ws_ + mg]
    # pruning scale must not see the padding (clearance there is unbounded): image border = boundary
    inner = np.zeros_like(m)
    inner[mg:mg + hs, mg:mg + ws_] = m[mg:mg + hs, mg:mg + ws_]
    sk = _prune(sk, cv2.distanceTransform(inner, cv2.DIST_L2, 5), cfg["spur_length_factor"])
    nodes, edges = skeleton_graph(sk)
    nodes, edges = _merge_degree2(nodes, edges)
    to_img = lambda a: (np.asarray(a, float) - mg + 0.5) / sc - 0.5
    for n in nodes:
        n["xy"] = to_img(n["xy"]).tolist()
    for e in edges:
        e["path"] = to_img(e["path"])
    nodes, edges = _clip_to_image(nodes, edges, 0, w, h)
    nodes, edges = _merge_degree2(nodes, edges)
    clear = lambda xy: float(dt_pad[int(np.clip(round(xy[1]), 0, h - 1)) + pad, int(np.clip(round(xy[0]), 0, w - 1)) + pad])
    nodes, edges = _dedup_terminals(nodes, edges, clear, cfg["dedup_width_factor"])
    deg = _degrees(len(nodes), edges)
    alive = [i for i in range(len(nodes)) if deg[i] > 0]
    remap = {old: new for new, old in enumerate(alive)}
    nodes = [{"id": remap[i], "xy": nodes[i]["xy"], "degree": int(deg[i])} for i in alive]
    for e in edges:
        e["a"], e["b"] = remap[e["a"]], remap[e["b"]]

    # junctions and clusters (one physical intersection often yields several skeleton junctions)
    margin = cfg["gate_border_margin_px"]
    on_border = lambda xy: xy[0] <= margin or xy[1] <= margin or xy[0] >= w - 1 - margin or xy[1] >= h - 1 - margin
    radius = lambda xy: float(dt_pad[int(round(xy[1])) + pad, int(round(xy[0])) + pad])
    junctions = [n for n in nodes if n["degree"] >= 3]
    parent = {j["id"]: j["id"] for j in junctions}

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for i, a in enumerate(junctions):
        for b in junctions[i + 1:]:
            if np.hypot(*np.subtract(a["xy"], b["xy"])) < cfg["junction_merge_factor"] * (radius(a["xy"]) + radius(b["xy"])):
                parent[find(a["id"])] = find(b["id"])
    clusters = {}
    for j in junctions:
        clusters.setdefault(find(j["id"]), []).append(j)
    junction_clusters = []
    for k, members in enumerate(clusters.values()):
        c = np.mean([m["xy"] for m in members], 0)
        r = max(np.hypot(*(np.subtract(m["xy"], c))) + radius(m["xy"]) for m in members)
        for m in members:
            m["cluster"] = k
        junction_clusters.append({"id": k, "center": c.round(1).tolist(), "radius_px": round(float(r), 1),
                                  "node_ids": [m["id"] for m in members],
                                  "arms": int(sum(m["degree"] for m in members) - 2 * (len(members) - 1))})

    # branches
    branches, centerlines, dropped = [], {}, []
    for k, e in enumerate(edges):
        res = _smooth_branch(e["path"], dt_pad, pad, cfg)
        if res is None:
            continue
        xy, wid, curv, heading = res
        ok = np.ones(len(xy), bool)  # samples used for shape statistics
        for nid in (e["a"], e["b"]):
            nd = nodes[nid]
            if nd["degree"] >= 3:
                cl = junction_clusters[nd["cluster"]]
                ok &= np.hypot(*(xy - cl["center"]).T) > cl["radius_px"]
        outside = ok.copy()  # outside junction discs
        ok &= (xy[:, 0] > 0.5 * wid) & (xy[:, 1] > 0.5 * wid) & (xy[:, 0] < w - 0.5 * wid) & (xy[:, 1] < h - 0.5 * wid)
        ds = np.r_[0, np.linalg.norm(np.diff(xy, axis=0), axis=1)]
        out_len_w = float((ds[outside] / wid[outside]).sum())
        degs = (nodes[e["a"]]["degree"], nodes[e["b"]]["degree"])
        tip = nodes[e["a"] if degs[0] == 1 else e["b"]]
        if 1 in degs and max(degs) >= 3 and not on_border(tip["xy"]) and out_len_w < cfg["artificial_spur_widths"] \
                and not _ends_in_unknown(state, xy, wid, tip_is_start=degs[0] == 1, cfg=cfg):
            dropped.append({"nodes": [e["a"], e["b"]], "length_outside_junction_widths": round(out_len_w, 2)})
            continue  # interior stub that barely leaves a junction: ragged-boundary artefact, not a road
        cline = Centerline(xy, wid)
        length_w = float(cline.sw[-1])
        both_junction = nodes[e["a"]]["degree"] >= 3 and nodes[e["b"]]["degree"] >= 3
        if ok.sum() < 3 or (both_junction and length_w < cfg["connector_max_widths"]):
            kind, turn, p90 = "connector", 0.0, 0.0
        else:
            turn = float(np.degrees(heading[ok][-1] - heading[ok][0]))
            p90 = float(np.percentile(np.abs(curv[ok] * wid[ok]), 90))
            kind = "straight" if abs(turn) < cfg["straight_max_turn_deg"] and p90 < cfg["straight_max_norm_curv"] else "curved"
        bid = len(branches)
        centerlines[bid] = cline
        branches.append({
            "id": bid, "nodes": [e["a"], e["b"]], "kind": kind,
            "length_px": round(cline.length, 1), "length_widths": round(length_w, 2),
            "turn_deg": round(turn, 1), "p90_norm_curvature": round(p90, 4),
            "mean_curvature_per_px": round(float(np.mean(curv[ok])) if ok.any() else 0.0, 6),
            "width_px": {"min": round(float(wid.min()), 1), "median": round(float(np.median(wid)), 1),
                         "max": round(float(wid.max()), 1),
                         "median_outside_junction": round(float(np.median(wid[outside])), 1) if outside.any() else None},
            "length_outside_junction_widths": round(out_len_w, 2),
            "centerline": xy.round(1).tolist(), "widths": wid.round(1).tolist(),
            "curvature": curv.round(6).tolist(),
        })

    # degrees after dropping artificial stubs
    deg2 = _degrees(len(nodes), [{"a": b["nodes"][0], "b": b["nodes"][1]} for b in branches])
    for n in nodes:
        n["degree"] = int(deg2[n["id"]])
    for c in junction_clusters:
        c["arms"] = int(sum(nodes[i]["degree"] for i in c["node_ids"]) - 2 * (len(c["node_ids"]) - 1))

    # gates: terminal nodes; direction unknown, only geometry
    gates = []
    for n in nodes:
        if n["degree"] != 1:
            continue
        b = next(b for b in branches if n["id"] in b["nodes"])
        xy = np.array(b["centerline"])
        wid = np.array(b["widths"])
        start = b["nodes"][0] == n["id"]
        pts = xy if start else xy[::-1]
        ws = wid if start else wid[::-1]
        k = min(len(pts) - 1, max(1, int(ws[0] / cfg["resample_step_px"] / 2)))
        t = pts[k] - pts[0]
        t = t / max(np.linalg.norm(t), 1e-9)
        nrm = np.array([t[1], -t[0]])
        c = pts[0]
        gates.append({"id": len(gates), "node": n["id"], "branch": b["id"],
                      "type": "image_border" if on_border(c) else "interior_end",
                      "center": c.round(1).tolist(), "inward_dir": t.round(3).tolist(),
                      "width_px": round(float(ws[0]), 1),
                      "segment": [(c - nrm * ws[0] / 2).round(1).tolist(), (c + nrm * ws[0] / 2).round(1).tolist()]})

    routes = _routes(nodes, branches, gates)
    return {"image_size": [w, h], "nodes": nodes, "branches": branches, "dropped_artificial_branches": dropped,
            "junction_clusters": junction_clusters, "gates": gates, "routes": routes}, centerlines


def _routes(nodes, branches, gates):
    """Shortest path (in road widths) between every ordered gate pair. Direction of travel is NOT assumed:
    both orderings are listed as candidates."""
    adj = {}
    for b in branches:
        a, c = b["nodes"]
        adj.setdefault(a, []).append((c, b["id"], b["length_widths"]))
        adj.setdefault(c, []).append((a, b["id"], b["length_widths"]))
    routes = []
    for g1 in gates:
        dist, prev = {g1["node"]: 0.0}, {}
        pq = [(0.0, g1["node"])]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist.get(u, math.inf):
                continue
            for v, bid, wgt in adj.get(u, []):
                if d + wgt < dist.get(v, math.inf):
                    dist[v], prev[v] = d + wgt, (u, bid)
                    heapq.heappush(pq, (d + wgt, v))
        for g2 in gates:
            if g2["id"] == g1["id"] or g2["node"] not in dist:
                continue
            seq, v = [], g2["node"]
            while v != g1["node"]:
                u, bid = prev[v]
                seq.append(bid)
                v = u
            seq = seq[::-1]
            h0 = math.atan2(g1["inward_dir"][1], g1["inward_dir"][0])
            h1 = math.atan2(-g2["inward_dir"][1], -g2["inward_dir"][0])
            dh = math.degrees((h1 - h0 + math.pi) % (2 * math.pi) - math.pi)
            via = sorted({n for bid in seq for n in branches[bid]["nodes"]} - {g1["node"], g2["node"]})
            through = any(nodes[n]["degree"] >= 3 for n in via)
            maneuver = ("straight" if abs(dh) < 30 else "u_turn" if abs(dh) > 150
                        else "image_right" if dh > 0 else "image_left")
            routes.append({"from_gate": g1["id"], "to_gate": g2["id"], "branches": seq,
                           "length_widths": round(dist[g2["node"]], 2), "heading_change_deg": round(dh, 1),
                           "maneuver": maneuver, "through_junction": through})
    return routes
