"""Topology-aware adaptive-resolution detection.

Full-frame detection always runs; extra upscaled tiles go where small vehicles are likely, using the soft road prior
(nothing excluded) and a size model fitted to observed boxes. Detections are never filtered by the road mask;
duplicates are merged per class.
"""
import cv2
import numpy as np

from .detection import TARGET_CLASSES


# ----------------------------------------------------------------------------------------------- merge
def _iou_matrix(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda d: (d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1])
    union = area(a)[:, None] + area(b)[None, :] - inter
    small = np.minimum(area(a)[:, None], area(b)[None, :])
    return inter / np.maximum(union, 1e-9), inter / np.maximum(small, 1e-9)


def class_aware_nms(dets: np.ndarray, iou_thr: float = 0.5, ioa_thr: float = 0.8) -> np.ndarray:
    """Greedy suppression within each class. A box is suppressed by a higher-scoring same-class box if
    IoU >= iou_thr or if one lies mostly inside the other (IoA >= ioa_thr: partial boxes from tiles)."""
    if len(dets) == 0:
        return dets
    keep = []
    for c in np.unique(dets[:, 5]):
        d = dets[dets[:, 5] == c]
        d = d[np.argsort(-d[:, 4])]
        iou, ioa = _iou_matrix(d, d)
        alive = np.ones(len(d), bool)
        for i in range(len(d)):
            if alive[i]:
                keep.append(d[i])
                alive[i + 1:] &= ~((iou[i, i + 1:] >= iou_thr) | (ioa[i, i + 1:] >= ioa_thr))
    return np.array(keep, dtype=dets.dtype)


def drop_cut_boxes(dets: np.ndarray, tile, img_w: int, img_h: int, margin: float = 2.0) -> np.ndarray:
    """Remove tile detections touching a tile edge that is not an image edge (object cut by the tile)."""
    x1, y1, x2, y2 = tile
    cut = np.zeros(len(dets), bool)
    if x1 > 0:
        cut |= dets[:, 0] <= x1 + margin
    if y1 > 0:
        cut |= dets[:, 1] <= y1 + margin
    if x2 < img_w:
        cut |= dets[:, 2] >= x2 - margin
    if y2 < img_h:
        cut |= dets[:, 3] >= y2 - margin
    return dets[~cut]


def detect_tiles(detector, frame, tiles, imgsz: int, conf: float) -> np.ndarray:
    """Run tiles as one batch; return boxes in frame coordinates with a source column (tile index + 1)."""
    if not tiles:
        return np.zeros((0, 7), np.float32)
    h, w = frame.shape[:2]
    crops = [frame[int(t[1]):int(t[3]), int(t[0]):int(t[2])] for t in tiles]
    out = []
    for k, (t, d) in enumerate(zip(tiles, detector.detect(crops, imgsz, conf))):
        if len(d):
            d = d.copy()
            d[:, [0, 2]] += t[0]
            d[:, [1, 3]] += t[1]
            d = drop_cut_boxes(d, t, w, h)
            out.append(np.hstack([d, np.full((len(d), 1), k + 1, np.float32)]))
    return np.vstack(out) if out else np.zeros((0, 7), np.float32)


def uniform_tiles(w: int, h: int, nx: int, ny: int, overlap: float = 0.15) -> list:
    tw, th = w / nx, h / ny
    ox, oy = tw * overlap, th * overlap
    return [[max(0, int(i * tw - ox)), max(0, int(j * th - oy)), min(w, int((i + 1) * tw + ox)), min(h, int((j + 1) * th + oy))]
            for j in range(ny) for i in range(nx)]


# ------------------------------------------------------------------------------------------ size model
class SizeModel:
    """Expected target box height (px) as a linear function of the box's bottom row (flat-ground perspective).
    Fitted robustly (iterative 2-sigma rejection); falls back to a constant when slope is not supported."""

    def __init__(self, coef=(0.0, 40.0), n=0, source="default", resid=None):
        self.coef, self.n, self.source, self.resid = tuple(coef), n, source, resid

    @classmethod
    def fit(cls, boxes: np.ndarray, min_n: int = 8, source: str = "observed"):
        if len(boxes) < min_n:
            return None
        y, hgt = boxes[:, 3], boxes[:, 3] - boxes[:, 1]
        keep = np.ones(len(y), bool)
        for _ in range(3):
            a, b = np.polyfit(y[keep], hgt[keep], 1) if np.ptp(y[keep]) > 20 else (0.0, float(np.median(hgt[keep])))
            r = hgt - (a * y + b)
            s = max(float(np.std(r[keep])), 1.0)
            keep = np.abs(r) <= 2 * s
        return cls((float(a), float(b)), int(keep.sum()), source, round(s, 2))

    def height(self, y):
        return np.maximum(self.coef[0] * np.asarray(y, float) + self.coef[1], 4.0)

    def to_dict(self):
        return {"slope": round(self.coef[0], 4), "intercept": round(self.coef[1], 2), "n": self.n,
                "source": self.source, "residual_std_px": self.resid}


# -------------------------------------------------------------------------------------------- planning
def tile_side_for(exp_h: float, cfg: dict) -> int:
    """Square tile side (source px) that brings an expected box height to target_eff_px at detector input."""
    want = exp_h * cfg["imgsz"] / cfg["target_eff_px"]
    sides = sorted(cfg["tile_sides"])
    return min(sides, key=lambda s: abs(s - want)) if want >= sides[0] else sides[0]


def plan_tiles(prior: np.ndarray, size: SizeModel, small_xy: np.ndarray, cfg: dict) -> tuple[list, dict]:
    """Greedy weighted coverage of 'likely small vehicle' mass by square tiles.

    weight(p) = road_prior(p) * need(row) + density_gain * observed small-detection density(p)
    need(row)  = 1 when the expected box is < min_eff_px at full-frame detector scale, fading to 0 at 2x.
    Each candidate's side comes from the expected box height at its centre row (tile_side_for), so zoom follows
    perspective. Stops at max_static_tiles, at coverage_target of the weight, or when a tile adds < min_tile_gain.
    """
    h, w = prior.shape
    imgsz = cfg["imgsz"]
    s_full = imgsz / max(h, w)
    exp_h = size.height(np.arange(h))
    need = np.clip((2 * cfg["min_eff_px"] - exp_h * s_full) / cfg["min_eff_px"], 0, 1)
    dens = np.zeros((h, w), np.float32)
    for x, y in small_xy:
        dens[int(np.clip(y, 0, h - 1)), int(np.clip(x, 0, w - 1))] += 1
    if len(small_xy):
        dens = cv2.GaussianBlur(dens, (0, 0), cfg["density_sigma_px"])
        dens /= max(float(dens.max()), 1e-9)
    W = (prior * need[:, None] + cfg["density_gain"] * dens).astype(np.float32)
    total = float(W.sum())
    tiles, info = [], []
    for _ in range(cfg["max_static_tiles"]):
        if total <= 0 or 1 - float(W.sum()) / total >= cfg["coverage_target"]:
            break
        M = cv2.integral(W)
        best = None
        for side in sorted({min(s, h, w) for s in cfg["tile_sides"]}):
            stride = max(16, side // 8)
            for y0 in range(0, h - side + 1, stride):
                if tile_side_for(float(exp_h[y0 + side // 2]), cfg) != side and side != min(h, w):
                    continue  # this row wants a different zoom
                for x0 in range(0, w - side + 1, stride):
                    v = M[y0 + side, x0 + side] - M[y0, x0 + side] - M[y0 + side, x0] + M[y0, x0]
                    if best is None or v > best[0]:
                        best = (float(v), x0, y0, side)
        if best is None or best[0] < cfg["min_tile_gain"] * total:
            break
        v, x0, y0, side = best
        W[y0:y0 + side, x0:x0 + side] = 0
        hc = float(exp_h[y0 + side // 2])
        m = int(min(cfg["tile_margin_heights"] * hc, 0.15 * side))  # context so edge objects stay whole
        tiles.append([max(0, x0 - m), max(0, y0 - m), min(w, x0 + side + m), min(h, y0 + side + m)])
        info.append({"core": [x0, y0, x0 + side, y0 + side], "gain_frac": round(v / total, 4),
                     "zoom_vs_native": round(imgsz / (side + 2 * m), 2), "expected_h_px_center": round(hc, 1)})
    covered = 1 - float(W.sum()) / max(total, 1e-9)
    return tiles, {"tiles": info, "weight_covered_frac": round(covered, 4), "total_weight": round(total, 1)}


def dynamic_tiles(full_dets: np.ndarray, static_tiles: list, size: SizeModel, cfg: dict, w: int, h: int) -> list:
    """Per frame: tiles around small target detections found by the full-frame pass outside static tiles
    (dense clusters of two-wheelers usually hide more of them)."""
    s_full = cfg["imgsz"] / max(h, w)
    d = full_dets[np.isin(full_dets[:, 5], TARGET_CLASSES) & (full_dets[:, 4] >= cfg["dynamic_seed_conf"])]
    d = d[(d[:, 3] - d[:, 1]) * s_full < 2 * cfg["min_eff_px"]]
    out = []
    for x1, y1, x2, y2, *_ in d[np.argsort(-d[:, 4])]:
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if any(t[0] <= cx < t[2] and t[1] <= cy < t[3] for t in static_tiles + out):
            continue
        side = tile_side_for(float(size.height((y1 + y2) / 2)), cfg)
        x0, y0 = int(np.clip(cx - side / 2, 0, max(0, w - side))), int(np.clip(cy - side / 2, 0, max(0, h - side)))
        out.append([x0, y0, min(w, x0 + side), min(h, y0 + side)])
        if len(out) >= cfg["max_dynamic_tiles"]:
            break
    return out


def size_tier(dets: np.ndarray, tiers) -> np.ndarray:
    """0 tiny, 1 small, 2 medium, 3 large by equivalent side sqrt(w*h) in source pixels."""
    side = np.sqrt(np.clip(dets[:, 2] - dets[:, 0], 0, None) * np.clip(dets[:, 3] - dets[:, 1], 0, None))
    return np.digitize(side, tiers)
