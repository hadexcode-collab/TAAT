"""Phase 2: refined road segmentation, road exoskeleton and topology-aware controller decisions.

Same pipeline, same config for every video. Usage:
  .venv/bin/python scripts/phase2_topology.py data/AMAT_input10.mp4 data/TAAT_intersection_10fps.mp4
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taat.config import DEFAULT_CONFIG  # noqa: E402
from taat.controller import decide  # noqa: E402
from taat.exoskeleton import extract_topology  # noqa: E402
from taat.road_mask import (MANUAL_REMOVED, MANUAL_ROAD, NON_ROAD, REMOVED_BOUNDARY, ROAD_CONFIRMED,  # noqa: E402
                            ROAD_INFERRED, UNKNOWN, UNOBSERVED, apply_manual, final_mask, refine_boundary,
                            resolve_unknown, three_state, vote_counts)
from taat.reliability import ZONE_NAMES, annotate, motion_zones  # noqa: E402
from taat.segmentation import MODEL_ID, ROAD, VEHICLE_IDS, RoadSegmenter, pick_device  # noqa: E402
from taat.video import estimate_motion, sample_frames, video_info  # noqa: E402
from taat.viz import draw_exoskeleton, draw_routes, draw_states, draw_zones, overlay_labels  # noqa: E402


def _stats(times):
    return {"mean": round(float(np.mean(times)), 4), "min": round(float(np.min(times)), 4),
            "max": round(float(np.max(times)), 4)}


def _state_fracs(state):
    return {name: round(float((state == k).mean()), 4) for k, name in
            [(NON_ROAD, "non_road"), (ROAD_CONFIRMED, "road_confirmed"), (ROAD_INFERRED, "road_inferred"),
             (UNKNOWN, "unknown"), (REMOVED_BOUNDARY, "removed_boundary"), (MANUAL_ROAD, "manual_road"),
             (MANUAL_REMOVED, "manual_removed")]}


def process(video: str, out: Path, seg: RoadSegmenter, cfg: dict, manual: dict | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    T = {}
    t = time.perf_counter()
    info = video_info(video)
    frames = sample_frames(video, cfg["n_frames"])
    imgs = [f for _, f in frames]
    h, w = imgs[0].shape[:2]
    T["frame_sampling_s"] = time.perf_counter() - t

    # camera stability
    t = time.perf_counter()
    hs, disps, inliers = estimate_motion(imgs)
    T["camera_motion_s"] = time.perf_counter() - t
    thr_px = cfg["stability_max_median_disp_frac"] * float(np.hypot(w, h))
    med = float(np.median(disps[1:]))
    unstable = med > thr_px

    # segmentation: default vs hi-res on the same frames
    seg_out = {"default": [], "hires": []}
    times = {"default": [], "hires": []}
    for f in imgs:
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        for mode in ("default", "hires"):
            lab, dt = seg.predict(rgb, hires=(mode == "hires"))
            seg_out[mode].append(lab)
            times[mode].append(dt)
    iou = []
    for a, b in zip(seg_out["default"], seg_out["hires"]):
        ra, rb = a == ROAD, b == ROAD
        iou.append(float((ra & rb).sum() / max((ra | rb).sum(), 1)))
    mid = len(imgs) // 2
    cmp_img = np.hstack([overlay_labels(imgs[mid], seg_out["default"][mid]), overlay_labels(imgs[mid], seg_out["hires"][mid])])
    for x, txt in ((10, "default 512x512 squash"), (w + 10, "hi-res native, aspect kept")):
        cv2.putText(cmp_img, txt, (x, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.imwrite(str(out / "seg_compare.png"), cv2.resize(cmp_img, (w, h // 2)))

    # registration onto frame 0 if the camera moves
    t = time.perf_counter()
    labels = {}
    for mode in ("default", "hires"):
        labels[mode] = [cv2.warpPerspective(l, H, (w, h), flags=cv2.INTER_NEAREST, borderValue=UNOBSERVED)
                        if unstable else l for l, H in zip(seg_out[mode], hs)]
    reg = [cv2.warpPerspective(f, H, (w, h), borderValue=0) if unstable else f for f, H in zip(imgs, hs)]
    valid = [cv2.warpPerspective(np.ones((h, w), np.uint8), H, (w, h)) > 0 if unstable else np.ones((h, w), bool)
             for H in hs]
    stack = np.stack(reg).astype(np.float32)
    stack[~np.stack(valid)] = np.nan
    background = np.nan_to_num(np.nanmedian(stack, axis=0)).astype(np.uint8)
    T["registration_background_s"] = time.perf_counter() - t

    # three-state road, unknown resolution, boundary refinement
    t = time.perf_counter()
    mode_cmp = {}
    for mode in ("default", "hires"):
        v = vote_counts(labels[mode])
        mode_cmp[mode] = _state_fracs(three_state(v, cfg))
    votes = vote_counts(labels[cfg["seg_mode"]])
    state0 = three_state(votes, cfg)
    state1 = resolve_unknown(state0, cfg)
    state, refine_info = refine_boundary(state1, votes, background, cfg)
    if manual:
        state = apply_manual(state, manual)
    mask = final_mask(state, cfg)
    T["road_mask_s"] = time.perf_counter() - t

    t = time.perf_counter()
    topo, _ = extract_topology(mask, cfg, state)
    T["exoskeleton_s"] = time.perf_counter() - t
    t = time.perf_counter()
    annotate(topo, state, cfg)
    zone, branch_map, cover = motion_zones(topo, state, cfg)
    T["reliability_s"] = time.perf_counter() - t

    road = mask > 0
    veh = np.stack([np.isin(l, VEHICLE_IDS) for l in labels[cfg["seg_mode"]]])
    occupancy = float(veh[:, road].mean()) if road.any() else 0.0
    unknown_frac = float((state == UNKNOWN).sum() / max(road.sum() + (state == UNKNOWN).sum(), 1))
    scene = {"fps": info["fps"], "camera_unstable": unstable, "median_disp_px": round(med, 2),
             "disp_threshold_px": round(thr_px, 2), "road_vehicle_occupancy": occupancy, "unknown_frac": unknown_frac,
             "zone_coverage": cover}
    t = time.perf_counter()
    decisions = decide(topo, scene, cfg)
    T["controller_s"] = time.perf_counter() - t

    # outputs
    cv2.imwrite(str(out / "background.png"), background)
    cv2.imwrite(str(out / "refined_mask.png"), mask)
    cv2.imwrite(str(out / "uncertainty_states.png"), state)  # raw codes 0..4
    cv2.imwrite(str(out / "uncertainty_mask.png"), draw_states(background, state))
    cv2.imwrite(str(out / "road_exoskeleton.png"), draw_exoskeleton(background, mask, topo))
    cv2.imwrite(str(out / "routes.png"), draw_routes(background, topo))
    cv2.imwrite(str(out / "motion_zones.png"), zone)  # raw codes, see taat.reliability.ZONE_NAMES
    cv2.imwrite(str(out / "topology_reliability.png"), draw_zones(background, zone, ZONE_NAMES))
    (out / "topology.json").write_text(json.dumps(topo, indent=1))
    (out / "controller_decisions.json").write_text(json.dumps(decisions, indent=2))

    main = [b for b in topo["branches"] if b["kind"] != "connector"]
    report = {
        "video": {"path": video, **info},
        "device": str(seg.device), "model": MODEL_ID, "config": cfg,
        "frames_sampled": [i for i, _ in frames],
        "camera_stability": {"max_corner_disp_px": [round(d, 1) for d in disps], "ransac_inliers": inliers,
                             "median_disp_px": round(med, 2), "threshold_px": round(thr_px, 2),
                             "unstable_registered": unstable},
        "segmentation_comparison": {
            "seconds_per_frame": {m: _stats(times[m]) for m in times},
            "road_iou_default_vs_hires": {"mean": round(float(np.mean(iou)), 4), "min": round(float(np.min(iou)), 4)},
            "three_state_fractions": mode_cmp, "used_mode": cfg["seg_mode"],
            "note": "no ground truth: IoU measures agreement, not accuracy"},
        "road_states": {"after_vote": _state_fracs(state0), "after_unknown_resolution": _state_fracs(state1),
                        "after_boundary_refinement": _state_fracs(state)},
        "boundary_refinement": refine_info,
        "manual_correction_applied": bool(manual),
        "final_mask_road_fraction": round(float(road.mean()), 4),
        "road_vehicle_occupancy": round(occupancy, 4),
        "topology_summary": {"branches": len(topo["branches"]), "main_branches": len(main),
                             "kinds": {k: sum(b["kind"] == k for b in topo["branches"]) for k in ("straight", "curved", "connector")},
                             "junction_clusters": len(topo["junction_clusters"]), "gates": len(topo["gates"]),
                             "routes": len(topo["routes"]),
                             "junction_routes": sum(r["through_junction"] for r in topo["routes"])},
        "reliability": {
            "gates": [{k: g[k] for k in ("id", "kind", "confirmed_exit", "reliability", "unknown_frac_around")}
                      for g in topo["gates"]],
            "branches": [{"id": b["id"], "kind": b["kind"], "reliability": b["reliability"]} for b in topo["branches"]],
            "junction_clusters": [{"id": c["id"], "reliability": c["reliability"]} for c in topo["junction_clusters"]],
            "zone_coverage_of_roadish": cover, "off_topology_prob": topo["off_topology_prob"]},
        "scene_class": decisions["scene_class"],
        "timings_s": {k: round(v, 3) for k, v in T.items()},
    }
    (out / "phase2_report.json").write_text(json.dumps(report, indent=2))
    return report, decisions


def comparison_md(results: dict) -> str:
    names = list(results)
    L = ["# TAAT Phase 2 — scene comparison", "",
         "Generated by `scripts/phase2_topology.py` with one shared config. All numbers measured.", "",
         "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    row = lambda label, f: L.append(f"| {label} | " + " | ".join(str(f(results[n][0], results[n][1])) for n in names) + " |")
    row("scene class", lambda r, d: d["scene_class"])
    row("camera median disp px (thr)", lambda r, d: f"{r['camera_stability']['median_disp_px']} ({r['camera_stability']['threshold_px']})")
    row("frames registered", lambda r, d: r["camera_stability"]["unstable_registered"])
    row("road fraction (final mask)", lambda r, d: r["final_mask_road_fraction"])
    row("unknown fraction (image)", lambda r, d: r["road_states"]["after_boundary_refinement"]["unknown"])
    row("boundary px removed", lambda r, d: r["boundary_refinement"].get("removed_px"))
    row("branches straight/curved/connector", lambda r, d: "/".join(str(r["topology_summary"]["kinds"][k]) for k in ("straight", "curved", "connector")))
    row("junction clusters", lambda r, d: r["topology_summary"]["junction_clusters"])
    row("gates", lambda r, d: r["topology_summary"]["gates"])
    row("gate kinds", lambda r, d: ", ".join(f"{k}:{sum(g['kind'] == k for g in r['reliability']['gates'])}"
                                             for k in ("image_exit", "far_field_vanishing", "uncertain_endpoint", "interior_end")))
    row("zone coverage frenet/junction/fallback", lambda r, d: "/".join(f"{v:.2f}" for v in r["reliability"]["zone_coverage_of_roadish"].values()))
    row("candidate routes (through junction)", lambda r, d: f"{r['topology_summary']['routes']} ({r['topology_summary']['junction_routes']})")
    row("road vehicle occupancy", lambda r, d: r["road_vehicle_occupancy"])
    row("seg ms/frame default / hires", lambda r, d: f"{1000 * r['segmentation_comparison']['seconds_per_frame']['default']['mean']:.1f} / {1000 * r['segmentation_comparison']['seconds_per_frame']['hires']['mean']:.1f}")
    row("road IoU default vs hires", lambda r, d: r["segmentation_comparison"]["road_iou_default_vs_hires"]["mean"])
    row("exoskeleton s", lambda r, d: r["timings_s"]["exoskeleton_s"])
    L += ["", "## Utility decisions", "", "| utility | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    keys = [k for k in results[names[0]][1]["utilities"] if k != "behavior_learning"]
    for k in keys:
        L.append(f"| {k} | " + " | ".join(
            ("**ON**: " if results[n][1]["utilities"][k]["enabled"] else "off: ") + results[n][1]["utilities"][k]["reason"]
            for n in names) + " |")
    for k in results[names[0]][1]["utilities"]["behavior_learning"]:
        L.append(f"| behavior_learning.{k} | " + " | ".join(
            ("**ON**: " if results[n][1]["utilities"]["behavior_learning"][k]["enabled"] else "off: ")
            + results[n][1]["utilities"]["behavior_learning"][k]["reason"] for n in names) + " |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", default="outputs/phase2")
    ap.add_argument("--manual-dir", help="optional dir with <video_stem>.json manual road corrections (opt-in)")
    args = ap.parse_args()
    cfg = dict(DEFAULT_CONFIG)
    t = time.perf_counter()
    seg = RoadSegmenter(pick_device())
    load_s = time.perf_counter() - t
    warm = np.zeros((720, 1280, 3), np.uint8)
    seg.predict(warm), seg.predict(warm, hires=True)  # MPS warm-up for both input shapes, not timed
    results = {}
    for v in args.videos:
        name = Path(v).stem
        t = time.perf_counter()
        mfile = Path(args.manual_dir) / f"{name}.json" if args.manual_dir else None
        manual = json.loads(mfile.read_text()) if mfile and mfile.exists() else None
        rep, dec = process(v, Path(args.out) / name, seg, cfg, manual)
        rep["timings_s"]["total_s"] = round(time.perf_counter() - t, 3)
        rep["model_load_s"] = round(load_s, 2)
        (Path(args.out) / name / "phase2_report.json").write_text(json.dumps(rep, indent=2))
        results[name] = (rep, dec)
        print(name, json.dumps({k: rep[k] for k in ("scene_class", "topology_summary", "timings_s")}, indent=1))
    (Path(args.out) / "comparison_report.md").write_text(comparison_md(results))
    (Path(args.out) / "comparison_report.json").write_text(json.dumps(
        {n: {"scene_class": d["scene_class"], "report": r["topology_summary"],
             "enabled": {k: u["enabled"] for k, u in d["utilities"].items() if k != "behavior_learning"}}
         for n, (r, d) in results.items()}, indent=2))


if __name__ == "__main__":
    main()
