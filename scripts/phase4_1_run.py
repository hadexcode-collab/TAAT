"""Phase 4.1 — adaptive controller correction: run, utility check, ground-truth comparison.

Usage:
  .venv/bin/python scripts/phase4_1_run.py track    # corrected TAAT + topology-off -> outputs/phase4_1/<video>/
  .venv/bin/python scripts/phase4_1_run.py utility  # do the advanced utilities beat their simpler alternative?
  .venv/bin/python scripts/phase4_1_run.py score    # once: ground truth for Phase 4 TAAT / Phase 4.1 TAAT / topology-off
  .venv/bin/python scripts/phase4_1_run.py report   # outputs/phase4_1/comparison_report.md
Pre-declared rule (set before scoring): an advanced utility whose full-video prediction error is not lower than its
simpler alternative in either video is disabled, and the simpler alternative is retained.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase4_track import process  # noqa: E402
from phase4_verify import score_gt  # noqa: E402
from taat.config import DEFAULT_CONFIG, TRACKING_CONFIG  # noqa: E402
from taat.motion import MotionContext, predict  # noqa: E402
from taat.reliability import motion_zones  # noqa: E402

VIDEOS = ["data/AMAT_input10.mp4", "data/TAAT_intersection_10fps.mp4"]
OUT = Path("outputs/phase4_1")


def utility_check(video, ks=(1, 5)):
    """Where an advanced utility activates, compare its prediction with the simpler alternative (error / box h).
    Observed detections of TAAT 4.1 visible tracks stand in for truth: a diagnostic, not ground truth."""
    p2 = Path("outputs/phase2") / video
    topo = json.loads((p2 / "topology.json").read_text())
    state = cv2.imread(str(p2 / "uncertainty_states.png"), cv2.IMREAD_UNCHANGED)
    zone, bmap, _ = motion_zones(topo, state, DEFAULT_CONFIG)
    ctx = MotionContext(topo, zone, bmap, DEFAULT_CONFIG)
    no_acc = {**TRACKING_CONFIG, "accel_min_obs": 10 ** 6}
    tracks = [t for t in json.loads((OUT / video / "tracks.json").read_text())["tracks"] if t["visible_frames"]]
    res = {}
    for k in ks:
        acc, rte = [], []
        for t in tracks:
            fr, foot, sc = np.array(t["frames"]), np.array(t["foot_ref"]), np.array(t["scores"])
            hs = np.array([b[3] - b[1] for b in t["boxes_frame"]])
            for i in range(len(fr)):
                hist = np.flatnonzero(fr <= fr[i] - k)[-TRACKING_CONFIG["fit_window"]:]
                if len(hist) < 4:
                    continue
                tr = SimpleNamespace(t=list(fr[hist]), foot=list(foot[hist]), h=float(np.median(hs[hist][-5:])),
                                     scores=list(sc[hist]))
                hy = predict(tr, ctx, int(fr[i]), TRACKING_CONFIG)
                err = lambda h: float(np.linalg.norm(h.xy - foot[i])) / tr.h
                if hy[0].mode == "image_accel":
                    acc.append((err(hy[0]), err(predict(tr, ctx, int(fr[i]), no_acc)[0])))
                routes = [h for h in hy if h.mode == "multi_route"]
                if routes:
                    rte.append((min(err(h) for h in routes), err(hy[0])))
        summ = lambda rows: {"n": len(rows), "advanced_median": round(float(np.median([r[0] for r in rows])), 3) if rows else None,
                             "simple_median": round(float(np.median([r[1] for r in rows])), 3) if rows else None,
                             "advanced_better_frac": round(float(np.mean([r[0] < r[1] for r in rows])), 3) if rows else None}
        res[f"k={k}"] = {"image_accel_vs_cv": summ(acc), "best_route_vs_image": summ(rte)}
    return res


def main(stage):
    if stage == "track":
        for v in VIDEOS:
            process(v, OUT)
    elif stage == "utility":
        out = {Path(v).stem: utility_check(Path(v).stem) for v in VIDEOS}
        (OUT / "utility_check.json").write_text(json.dumps(out, indent=2))
        print(json.dumps(out, indent=1))
    elif stage == "score":
        vdir = OUT / "verification"
        s41 = score_gt(runs={"taat_4_1": "", "no_topology_4_1": "ablation_no_topology"}, root=str(OUT),
                       out_name="scores_gt_phase4_1.json", out_dir=vdir)
        s4 = score_gt(runs={"taat_phase4": "", "no_topology_phase4": "ablation_no_topology"}, root="outputs/phase4",
                      out_name="scores_gt_phase4_reference.json", out_dir=vdir)
        return s41, s4


def report():
    V = OUT / "verification"
    ref = json.loads((V / "scores_gt_phase4_reference.json").read_text())
    pre = json.loads((V / "scores_gt_phase4_1_before_visibility_fix.json").read_text())
    mid = json.loads((V / "scores_gt_phase4_1_before_backfill_fix.json").read_text())
    new = json.loads((V / "scores_gt_phase4_1.json").read_text())
    util = json.loads((OUT / "utility_check_routes_on.json").read_text())
    rows = [("Phase 4 TAAT", ref["taat_phase4"]), ("Phase 4 topology-disabled", ref["no_topology_phase4"]),
            ("Phase 4.1 TAAT (corrected)", new["taat_4_1"]), ("Phase 4.1 topology-disabled", new["no_topology_4_1"]),
            ("4.1 TAAT, step 1: per-time class visibility (hid early frames)", pre["taat_4_1"]),
            ("4.1 TAAT, step 2: + backfill of all pre-class frames (showed cars)", mid["taat_4_1"]),
            ("4.1 topology-off, step 2", mid["no_topology_4_1"])]
    L = ["# TAAT Phase 4.1 — adaptive controller correction", "",
         "Same cached RT-DETR-R18 adaptive detections, same frozen ground truth (12 two-wheelers, 100 in-view thumbnails,",
         "`data/verification/phase4_gt_boxes.json`), same scorer (IoU >= 0.3, sticky ID).", "",
         "## Ground truth", "", "| run | coverage | fragments | ID switches | duplicate boxes |", "|---|---|---|---|---|"]
    for name, v in rows:
        L.append(f"| {name} | {v['covered_thumbs']}/{v['in_view_thumbs']} | {v['fragments']} | {v['id_switches']} | {v['duplicate_boxes']} |")
    L += ["", "Per sample (ID on the vehicle per thumbnail; 0 = no visible box, -1 = out of view):", "",
          "| sample | Phase 4 TAAT | Phase 4.1 TAAT | Phase 4.1 topology-off |", "|---|---|---|---|"]
    for sid in new["taat_4_1"]["per_sample"]:
        L.append(f"| {sid} | {ref['taat_phase4']['per_sample'][sid]['seq']} | {new['taat_4_1']['per_sample'][sid]['seq']} | "
                 f"{new['no_topology_4_1']['per_sample'][sid]['seq']} |")
    L += ["", "## Full-video diagnostics (no ground truth)", "", "| video | run | visible tracks | mean visible length | tracking ms/frame | FPS | winning hypothesis |",
          "|---|---|---|---|---|---|---|"]
    for v in VIDEOS:
        n = Path(v).stem
        for label, root in (("Phase 4", Path("outputs/phase4")), ("Phase 4.1", OUT)):
            r = json.loads((root / n / "tracking_report.json").read_text())
            for k in ("taat", "no_topology"):
                d = r[k]
                L.append(f"| {n} | {label} {k} | {d['visible_target_tracks']} | {d['visible_track_length_frames']['mean']} | "
                         f"{d['tracking_ms_per_frame']['mean']} | {d['tracking_fps']} | {d['prediction_modes_used_on_matches']} |")
    L += ["", "## Advanced-utility check (decides defaults; full videos, detections as reference)", "",
          "Rule fixed before ground-truth scoring: a utility whose prediction error is not lower than its simpler",
          "alternative in either video is disabled.", "", "| video | k | utility | n | advanced median | simple median | advanced better |",
          "|---|---|---|---|---|---|---|"]
    for n, res in util.items():
        for k, u in res.items():
            for name, r in u.items():
                L.append(f"| {n} | {k} | {name} | {r['n']} | {r['advanced_median']} | {r['simple_median']} | {r['advanced_better_frac']} |")
    L += ["", "Outcome: acceleration model kept (better on the curved road; worse on the intersection, reported); route",
          "hypotheses disabled (`topo_motion=False`: worse than image-space wherever they activated).", ""]
    (OUT / "comparison_report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else main(sys.argv[1])
