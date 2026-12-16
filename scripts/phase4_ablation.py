"""Phase 4 ablation report: TAAT vs the same tracker with topology disabled.

Sections: (1) diagnostics from tracking_report.json (no ground truth), (2) manual trajectory verification
(outputs/phase4/verification/verification_scores.json), (3) motion-prediction diagnostic: TAAT's own visible
tracks are replayed and each observation is predicted k frames ahead from earlier observations, with the
topology hypotheses (Frenet / best route) and image-only; error / box height. Observations are detections, not truth.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taat.config import DEFAULT_CONFIG, TRACKING_CONFIG  # noqa: E402
from taat.motion import MotionContext, predict  # noqa: E402
from taat.reliability import motion_zones  # noqa: E402

VIDEOS = ["AMAT_input10", "TAAT_intersection_10fps"]


def prediction_errors(video, ks=(1, 5)):
    p2 = Path("outputs/phase2") / video
    topo = json.loads((p2 / "topology.json").read_text())
    state = cv2.imread(str(p2 / "uncertainty_states.png"), cv2.IMREAD_UNCHANGED)
    zone, bmap, _ = motion_zones(topo, state, DEFAULT_CONFIG)
    ctx, none = MotionContext(topo, zone, bmap, DEFAULT_CONFIG), MotionContext(None)
    tracks = [t for t in json.loads((Path("outputs/phase4") / video / "tracks.json").read_text())["tracks"] if t["visible"]]
    out = {}
    for k in ks:
        rows = []
        for t in tracks:
            fr, foot = np.array(t["frames"]), np.array(t["foot_ref"])
            hs = np.array([b[3] - b[1] for b in t["boxes_frame"]])
            for i in range(len(fr)):
                hist = np.flatnonzero(fr <= fr[i] - k)
                if len(hist) < 4:
                    continue
                hist = hist[-TRACKING_CONFIG["fit_window"]:]
                tr = SimpleNamespace(t=list(fr[hist]), foot=list(foot[hist]), h=float(np.median(hs[hist][-5:])))
                hy = [h for h in predict(tr, ctx, int(fr[i]), TRACKING_CONFIG) if h.mode != "image_kinematic"]
                if not hy:
                    continue  # no topology hypothesis here (image-space only): nothing to compare
                e_t = min(np.linalg.norm(h.xy - foot[i]) for h in hy) / tr.h
                e_i = np.linalg.norm(predict(tr, none, int(fr[i]), TRACKING_CONFIG)[0].xy - foot[i]) / tr.h
                rows.append((hy[0].mode, e_t, e_i))
        res = {}
        for mode in sorted({r[0] for r in rows}) + ["all"]:
            sel = [r for r in rows if mode == "all" or r[0] == mode]
            et, ei = np.array([r[1] for r in sel]), np.array([r[2] for r in sel])
            res[mode] = {"n": len(sel), "taat_median": round(float(np.median(et)), 3), "image_median": round(float(np.median(ei)), 3),
                         "taat_mean": round(float(np.mean(et)), 3), "image_mean": round(float(np.mean(ei)), 3),
                         "taat_better_frac": round(float(np.mean(et < ei)), 3)}
        out[f"k={k}"] = res
    return out


def main():
    L = ["# TAAT Phase 4 — ablation: topology-aware vs topology-disabled tracker", "",
         "Both runs use the same cached RT-DETR-R18 adaptive detections, the same association, lifecycle and class",
         "aggregation code; `no_topology` only removes the Phase 2 topology (image-space motion for every track, no",
         "topology cost, no route hypotheses, no exit gates — image-border exits only).", ""]
    ver = json.loads(Path("outputs/phase4/verification/verification_scores_gt.json").read_text())
    var = json.loads(Path("outputs/phase4/verification/variant_scores_gt.json").read_text())
    L += ["## 1. Ground-truth sample (manual trajectory verification)", "",
          "12 two-wheelers (6 per video) picked from cached detections (score >= 0.4, farthest-point sampling), independent",
          "of tracker output; 10 thumbnails every 4 frames each (100 in view). The vehicle's ID was read by eye from",
          "filmstrips (`data/verification/phase4_labels.json`) and frozen as ground-truth boxes",
          "(`data/verification/phase4_gt_boxes.json`); every run is then scored against the same boxes (IoU >= 0.3,",
          "sticky ID). Switch = the vehicle receives an ID whose track was on a different box at the previous thumbnail.",
          "Duplicate box = a second visible track on the same vehicle. Small sample; the tracker was revised after",
          "inspecting earlier renders of these samples, so it is not fully held out.", "",
          "| run | coverage | fragments | ID switches | duplicate boxes |", "|---|---|---|---|---|"]
    for r in ("taat", "no_topology"):
        v = ver[r]
        L.append(f"| {r} | {v['covered_thumbs']}/{v['in_view_thumbs']} = {v['coverage']} | {v['fragments']} | {v['id_switches']} | {v['duplicate_boxes']} |")
    L += ["", "Component ablation (same ground truth; `all_on` = TAAT, `topology_off` = no_topology):", "",
          "| variant | coverage | fragments | ID switches | duplicate boxes |", "|---|---|---|---|---|"]
    for r, v in var.items():
        L.append(f"| {r} | {v['covered_thumbs']}/{v['in_view_thumbs']} | {v['fragments']} | {v['id_switches']} | {v['duplicate_boxes']} |")
    L += ["", "Per sample (ID read on the vehicle per thumbnail; 0 = no visible box, -1 = out of view / not verifiable):", "",
          "| sample | taat | no_topology |", "|---|---|---|"]
    for sid in ver["taat"]["per_sample"]:
        a_, b_ = ver["taat"]["per_sample"][sid], ver["no_topology"]["per_sample"][sid]
        L.append(f"| {sid} | {a_['seq']} | {b_['seq']} |")
    L += ["", "## 2. Diagnostics on full videos (no ground truth)", ""]
    keys = [("visible_target_tracks", "visible target tracks"), ("visible_track_length_frames", "visible track length (frames)"),
            ("fragmentation_proxy", "mid-scene starts / ends (proxy)"), ("tracks_created", "tracks created"),
            ("confirmed_never_moved (parked/stationary, hidden)", "confirmed, never moved (hidden)"),
            ("moved_but_non_target (hidden)", "moved, non-target class (hidden)"), ("end_reasons_visible", "end reasons (visible)"),
            ("prediction_modes_used_on_matches", "winning motion hypothesis on matches"),
            ("tracking_ms_per_frame", "tracking ms/frame (mean)"), ("tracking_fps", "tracking-only FPS")]
    for v in VIDEOS:
        rep = json.loads((Path("outputs/phase4") / v / "tracking_report.json").read_text())
        L += [f"### {v} ({rep['frames']} frames)", "", "| metric | taat | no_topology |", "|---|---|---|"]
        for k, lab in keys:
            f = lambda d: (f"{d[k]['mean']} (median {d[k]['median']})" if k == "visible_track_length_frames" else
                           f"{d[k]['visible_tracks_starting_mid_scene']} / {d[k]['visible_tracks_ending_mid_scene']}" if k == "fragmentation_proxy" else
                           d[k]["mean"] if k == "tracking_ms_per_frame" else d[k])
            L.append(f"| {lab} | {f(rep['taat'])} | {f(rep['no_topology'])} |")
        L.append("")
    L += ["## 3. Motion-prediction diagnostic (TAAT visible tracks, error in box heights)", "",
          "Topology = the road-model hypotheses only (Frenet; best route hypothesis in junctions); image = image-space",
          "least-squares extrapolation. Only observations where a topology hypothesis exists. k = frames ahead",
          "(k=5 mimics a 4-frame occlusion). Observed detections stand in for truth (diagnostic, not ground truth).", ""]
    pred = {}
    for v in VIDEOS:
        pred[v] = prediction_errors(v)
        L += [f"### {v}", "", "| k | mode | n | topology median | image median | topology mean | image mean | topology better |", "|---|---|---|---|---|---|---|---|"]
        for k, res in pred[v].items():
            for m, r in res.items():
                L.append(f"| {k} | {m} | {r['n']} | {r['taat_median']} | {r['image_median']} | {r['taat_mean']} | {r['image_mean']} | {r['taat_better_frac']} |")
        L.append("")
    Path("outputs/phase4/prediction_diagnostic.json").write_text(json.dumps(pred, indent=2))
    md = "\n".join(L) + "\n"
    for v in VIDEOS:
        (Path("outputs/phase4") / v / "ablation_report.md").write_text(md)
    Path("outputs/phase4/ablation_report.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
