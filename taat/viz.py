"""Visualisation helpers."""
import cv2
import numpy as np

# Official Cityscapes palette (RGB) for the 19 train IDs.
CITYSCAPES_PALETTE = np.array([
    [128, 64, 128], [244, 35, 232], [70, 70, 70], [102, 102, 156], [190, 153, 153],
    [153, 153, 153], [250, 170, 30], [220, 220, 0], [107, 142, 35], [152, 251, 152],
    [70, 130, 180], [220, 20, 60], [255, 0, 0], [0, 0, 142], [0, 0, 70],
    [0, 60, 100], [0, 80, 100], [0, 0, 230], [119, 11, 32]], dtype=np.uint8)


def overlay_labels(frame_bgr: np.ndarray, labels: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    color_bgr = CITYSCAPES_PALETTE[labels][..., ::-1]
    return cv2.addWeighted(frame_bgr, 1 - alpha, color_bgr, alpha, 0)


def overlay_mask(frame_bgr: np.ndarray, mask: np.ndarray, color=(0, 255, 0), alpha: float = 0.45) -> np.ndarray:
    out = frame_bgr.copy()
    sel = mask > 0
    out[sel] = (out[sel] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (0, 0, 255), 2)
    return out


STATE_COLORS = {0: (60, 60, 60), 1: (0, 200, 0), 2: (255, 160, 0), 3: (0, 0, 255), 4: (255, 0, 255),
                5: (0, 255, 255), 6: (128, 0, 128)}  # BGR
STATE_NAMES = {0: "non-road", 1: "road confirmed", 2: "road inferred (interpolated)", 3: "unknown",
               4: "removed by boundary refinement", 5: "manual: road", 6: "manual: removed"}
GATE_COLORS = {"image_exit": (0, 255, 255), "far_field_vanishing": (0, 200, 120),
               "uncertain_endpoint": (0, 0, 255), "interior_end": (200, 120, 255)}
ZONE_COLORS = {0: (40, 40, 40), 1: (0, 200, 0), 2: (0, 0, 230), 3: (0, 165, 255)}
KIND_COLORS = {"straight": (0, 255, 0), "curved": (0, 165, 255), "connector": (200, 200, 200)}


def _legend(img, items, x=10, y=10):
    for i, (txt, col) in enumerate(items):
        yy = y + 22 * i
        cv2.rectangle(img, (x, yy), (x + 16, yy + 16), col, -1)
        cv2.putText(img, txt, (x + 22, yy + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, txt, (x + 22, yy + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def draw_states(bg: np.ndarray, state: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    color = np.zeros_like(bg)
    for k, c in STATE_COLORS.items():
        color[state == k] = c
    out = cv2.addWeighted(bg, 1 - alpha, color, alpha, 0)
    _legend(out, [(STATE_NAMES[k], STATE_COLORS[k]) for k in STATE_COLORS if k < 5 or (state == k).any()])
    return out


def _label(img, txt, xy, col):
    p = (int(xy[0]), int(xy[1]))
    cv2.putText(img, txt, p, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, txt, p, cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)


def draw_exoskeleton(bg: np.ndarray, mask: np.ndarray, topo: dict) -> np.ndarray:
    out = (bg * 0.55).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, (255, 255, 0), 2)
    for b in topo["branches"]:
        xy, wd = np.array(b["centerline"]), np.array(b["widths"])
        col = KIND_COLORS[b["kind"]]
        step = max(1, len(xy) // 8)
        for i in range(0, len(xy) - 1, step):  # width ticks
            t = xy[min(i + 1, len(xy) - 1)] - xy[max(i - 1, 0)]
            t = t / max(np.linalg.norm(t), 1e-9)
            n = np.array([t[1], -t[0]]) * wd[i] / 2
            cv2.line(out, tuple((xy[i] - n).astype(int)), tuple((xy[i] + n).astype(int)), (180, 180, 180), 1, cv2.LINE_AA)
        cv2.polylines(out, [xy.astype(np.int32)], False, col, 3, cv2.LINE_AA)
        m = xy[len(xy) // 2]
        _label(out, f"B{b['id']}", m + 6, col)
    for c in topo["junction_clusters"]:
        cv2.circle(out, tuple(np.int32(c["center"])), int(c["radius_px"]), (0, 0, 255), 2, cv2.LINE_AA)
        _label(out, f"J{c['id']} ({c['arms']} arms)", np.array(c["center"]) + 8, (0, 0, 255))
    for g in topo["gates"]:
        col = GATE_COLORS.get(g.get("kind"), (0, 255, 255))
        a, b = np.int32(g["segment"])
        cv2.line(out, tuple(a), tuple(b), col, 4, cv2.LINE_AA)
        c = np.array(g["center"])
        cv2.arrowedLine(out, tuple(c.astype(int)), tuple((c + np.array(g["inward_dir"]) * 40).astype(int)),
                        col, 2, cv2.LINE_AA, tipLength=0.3)
        rel = f" {g['reliability']:.2f}" if "reliability" in g else ""
        _label(out, f"G{g['id']}{rel}", np.clip(c + 10, 10, np.array(topo["image_size"]) - 110), col)
    _legend(out, [("road boundary", (255, 255, 0)), ("straight branch", KIND_COLORS["straight"]),
                  ("curved branch", KIND_COLORS["curved"]), ("junction connector", KIND_COLORS["connector"]),
                  ("junction cluster", (0, 0, 255))] +
            [(f"gate: {k} (reliability)", c) for k, c in GATE_COLORS.items()])
    return out


def draw_routes(bg: np.ndarray, topo: dict) -> np.ndarray:
    out = (bg * 0.5).astype(np.uint8)
    cols = {"straight": (0, 255, 0), "image_left": (255, 128, 0), "image_right": (0, 128, 255), "u_turn": (255, 0, 255)}
    seen = set()
    for r in topo["routes"]:
        key = tuple(sorted((r["from_gate"], r["to_gate"])))
        if key in seen:
            continue  # draw each undirected connection once
        seen.add(key)
        pts = route_polyline(topo, r)
        cv2.polylines(out, [pts.astype(np.int32)], False, cols[r["maneuver"]], 2, cv2.LINE_AA)
    for g in topo["gates"]:
        _label(out, f"G{g['id']}", np.clip(np.array(g["center"]) + 10, 10, np.array(topo["image_size"]) - 60), (0, 255, 255))
    _legend(out, [(f"{k} (as drawn from lower gate id)", c) for k, c in cols.items()])
    return out


def route_polyline(topo: dict, route: dict) -> np.ndarray:
    """Concatenate route branches, each oriented in travel order from the start gate."""
    cur, parts = topo["gates"][route["from_gate"]]["node"], []
    for bid in route["branches"]:
        b = topo["branches"][bid]
        xy = np.array(b["centerline"])
        parts.append(xy if b["nodes"][0] == cur else xy[::-1])
        cur = b["nodes"][1] if b["nodes"][0] == cur else b["nodes"][0]
    return np.vstack(parts)


def draw_zones(bg: np.ndarray, zone: np.ndarray, names: dict) -> np.ndarray:
    color = np.zeros_like(bg)
    for k, c in ZONE_COLORS.items():
        color[zone == k] = c
    out = cv2.addWeighted(bg, 0.45, color, 0.55, 0)
    _legend(out, [(names[k], ZONE_COLORS[k]) for k in ZONE_COLORS])
    return out


def draw_detections(img: np.ndarray, dets: np.ndarray, conf: float = 0.25, target=(1, 3), names=None,
                    thickness: int = 2) -> np.ndarray:
    """Targets (bicycle/motorcycle) in colour, context classes thin grey."""
    out = img.copy()
    for x1, y1, x2, y2, s, c in dets:
        if s < conf:
            continue
        tgt = int(c) in target
        col = ((0, 255, 255) if int(c) == 3 else (255, 0, 255)) if tgt else (170, 170, 170)
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), col, thickness if tgt else 1, cv2.LINE_AA)
        if names and tgt:
            cv2.putText(out, f"{names.get(int(c), c)[:4]} {s:.2f}", (int(x1), int(y1) - 3), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35, col, 1, cv2.LINE_AA)
    return out
