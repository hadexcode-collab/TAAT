"""Temporal aggregation of per-frame segmentation into one static road mask."""
import cv2
import numpy as np

from .segmentation import ROAD, VEHICLE_IDS


def aggregate_road_mask(label_maps: list[np.ndarray], road_thresh: float = 0.5,
                        min_area_frac: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Occlusion-aware vote.

    Vehicle pixels are treated as 'unobserved' (they occlude the road, they are not evidence
    against it). road_ratio = road votes / non-vehicle observations. Pixels covered by vehicles in
    every sampled frame are assumed road (vehicles drive on road). Returns (binary mask uint8 0/255,
    road_ratio float32 in [0,1]).
    """
    stack = np.stack(label_maps)
    road = (stack == ROAD).sum(0)
    vehicle = np.isin(stack, VEHICLE_IDS).sum(0)
    observed = len(label_maps) - vehicle
    ratio = np.where(observed > 0, road / np.maximum(observed, 1), 1.0).astype(np.float32)
    mask = (ratio >= road_thresh).astype(np.uint8) * 255
    return clean_mask(mask, min_area_frac), ratio


def clean_mask(mask: np.ndarray, min_area_frac: float) -> np.ndarray:
    """Morphological close/open, drop small components, fill interior holes."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = min_area_frac * mask.size
    keep = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[cc == i] = 255
    # Fill holes = background regions not connected to the image border.
    inv = cv2.bitwise_not(keep)
    n, cc, _, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    border = set(np.unique(np.concatenate([cc[0], cc[-1], cc[:, 0], cc[:, -1]])))
    holes = np.isin(cc, [i for i in range(1, n) if i not in border])
    keep[holes] = 255
    return keep


def mask_stats(mask: np.ndarray) -> dict:
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    inv = cv2.bitwise_not(mask)
    n_bg, _, _, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    return {
        "road_fraction": round(float((mask > 0).mean()), 4),
        "components": n - 1,
        "component_areas_px": sorted((int(a) for a in stats[1:, cv2.CC_STAT_AREA]), reverse=True),
        "background_regions": n_bg - 1,
    }


# ---------------------------------------------------------------------------------------------
# Phase 2: three-state vote, unknown resolution, boundary refinement.
# State codes for the uncertainty map.
NON_ROAD, ROAD_CONFIRMED, ROAD_INFERRED, UNKNOWN, REMOVED_BOUNDARY, MANUAL_ROAD, MANUAL_REMOVED = 0, 1, 2, 3, 4, 5, 6
UNOBSERVED = 255  # label value for pixels outside the (registered) view


def vote_counts(label_maps: list[np.ndarray]) -> dict:
    from .segmentation import SIDEWALK, TERRAIN, VEGETATION
    stack = np.stack(label_maps)
    valid = stack != UNOBSERVED
    vehicle = np.isin(stack, VEHICLE_IDS) & valid
    observed = (valid & ~vehicle).sum(0)
    return {
        "n": len(label_maps),
        "road": (stack == ROAD).sum(0),
        "offroad": np.isin(stack, (SIDEWALK, TERRAIN, VEGETATION)).sum(0),
        "vehicle": vehicle.sum(0),
        "valid": valid.sum(0),
        "observed": observed,
    }


def three_state(votes: dict, cfg: dict) -> np.ndarray:
    """Confirmed road / non-road / unknown. Unobserved pixels are never road."""
    obs = votes["observed"]
    ratio = votes["road"] / np.maximum(obs, 1)
    enough = obs >= max(1, int(np.ceil(cfg["min_observed_frac"] * votes["n"])))
    state = np.full(obs.shape, UNKNOWN, np.uint8)
    state[enough & (ratio >= cfg["road_confirm_ratio"])] = ROAD_CONFIRMED
    state[enough & (ratio <= cfg["nonroad_confirm_ratio"])] = NON_ROAD
    return state


def resolve_unknown(state: np.ndarray, cfg: dict) -> np.ndarray:
    """Unknown blobs whose surrounding known ring is mostly road become ROAD_INFERRED (e.g. vehicle-shaped
    holes that were occluded in most frames). Others stay UNKNOWN."""
    state = state.copy()
    unk = (state == UNKNOWN).astype(np.uint8)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(unk, connectivity=8)
    k = np.ones((5, 5), np.uint8)
    h, w = state.shape
    for i in range(1, n):
        x, y, bw, bh = stats[i, :4]
        x0, y0, x1, y1 = max(x - 3, 0), max(y - 3, 0), min(x + bw + 3, w), min(y + bh + 3, h)
        comp = (cc[y0:y1, x0:x1] == i).astype(np.uint8)
        ring = (cv2.dilate(comp, k) > 0) & (comp == 0)
        sub = state[y0:y1, x0:x1][ring]
        known = sub[(sub == ROAD_CONFIRMED) | (sub == NON_ROAD)]
        if known.size and (known == ROAD_CONFIRMED).mean() >= cfg["unknown_enclosure_ratio"]:
            state[y0:y1, x0:x1][comp > 0] = ROAD_INFERRED
    return state


def refine_boundary(state: np.ndarray, votes: dict, background_bgr: np.ndarray, cfg: dict) -> tuple[np.ndarray, dict]:
    """Peel curb/verge leakage off the road boundary.

    A road pixel inside a boundary band is a candidate if its background chroma is an outlier w.r.t. the
    road interior (Mahalanobis on Lab a/b: achromatic markings, zebra crossings and shadows are not outliers;
    painted curbs, soil and grass are) or the segmenter voted sidewalk/terrain/vegetation for it often enough.
    Only candidate blobs touching non-road are removed. Gaps between removed blobs (striped curbs) are closed,
    then road slivers cut off by the removal (< 10% of their largest sibling) are dropped too.
    """
    state = state.copy()
    road = np.isin(state, (ROAD_CONFIRMED, ROAD_INFERRED)).astype(np.uint8)
    band = cfg["boundary_band_frac"] * min(state.shape)
    dt = cv2.distanceTransform(road, cv2.DIST_L2, 5)
    interior = dt > band
    info = {"band_px": round(float(band), 1), "interior_px": int(interior.sum())}
    if interior.sum() < 500:
        info["skipped"] = "road interior too small for an appearance model"
        return state, info
    lab = cv2.cvtColor(background_bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3)[:, 1:].astype(np.float64)
    x = lab[interior.ravel()]
    mu, icov = x.mean(0), np.linalg.inv(np.cov(x.T) + np.eye(2) * 1e-3)
    diff = lab - mu
    d2 = np.einsum("ij,jk,ik->i", diff, icov, diff).reshape(state.shape)
    thr = np.percentile(d2[interior], cfg["appearance_percentile"])
    sem = votes["offroad"] / np.maximum(votes["observed"], 1) >= cfg["semantic_offroad_frac"]
    cand = ((road > 0) & (dt <= band) & ((d2 > thr) | sem)).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    outside = cv2.dilate((road == 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    n, cc = cv2.connectedComponents(cand, connectivity=8)
    touching = np.unique(cc[outside & (cand > 0)])
    remove = np.isin(cc, touching[touching > 0]).astype(np.uint8)
    k = max(3, int(band / 2) | 1)
    remove = (cv2.morphologyEx(remove, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0) & (road > 0)
    # drop slivers the removal disconnected from their road component
    n0, cc0 = cv2.connectedComponents(road, connectivity=8)
    n1, cc1, st1, _ = cv2.connectedComponentsWithStats(((road > 0) & ~remove).astype(np.uint8), connectivity=8)
    parent = np.zeros(n1, int)
    for i in range(1, n1):
        parent[i] = cc0[cc1 == i][0]
    for i in range(1, n1):
        sib = [j for j in range(1, n1) if parent[j] == parent[i]]
        if st1[i, cv2.CC_STAT_AREA] < 0.1 * max(st1[j, cv2.CC_STAT_AREA] for j in sib):
            remove |= cc1 == i
    state[remove] = REMOVED_BOUNDARY
    info.update(appearance_threshold_d2=round(float(thr), 2),
                appearance_candidates_px=int(((road > 0) & (dt <= band) & (d2 > thr)).sum()),
                semantic_candidates_px=int(((road > 0) & (dt <= band) & sem).sum()),
                removed_px=int(remove.sum()))
    return state, info


def final_mask(state: np.ndarray, cfg: dict) -> np.ndarray:
    """Binary road mask (confirmed + inferred), smoothed, small blobs dropped, only tiny holes filled."""
    m = np.isin(state, (ROAD_CONFIRMED, ROAD_INFERRED, MANUAL_ROAD)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.isin(cc, [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= cfg["min_component_frac"] * m.size])
    m = keep.astype(np.uint8) * 255
    n, cc, stats, _ = cv2.connectedComponentsWithStats(255 - m, connectivity=4)
    border = set(np.unique(np.concatenate([cc[0], cc[-1], cc[:, 0], cc[:, -1]])))
    small = [i for i in range(1, n) if i not in border and stats[i, cv2.CC_STAT_AREA] < cfg["max_hole_frac"] * m.size]
    m[np.isin(cc, small)] = 255
    return m


def apply_manual(state: np.ndarray, corr: dict) -> np.ndarray:
    """Optional, opt-in manual correction: {"add_road": [polygon...], "remove_road": [polygon...]},
    polygons as [[x, y], ...] in reference-frame pixels. Kept as separate states so it is never mistaken
    for automatic output."""
    state = state.copy()
    for key, code in (("add_road", MANUAL_ROAD), ("remove_road", MANUAL_REMOVED)):
        for poly in corr.get(key, []):
            m = np.zeros(state.shape, np.uint8)
            cv2.fillPoly(m, [np.int32(poly)], 1)
            state[m > 0] = code
    return state
