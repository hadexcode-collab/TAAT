"""Manual trajectory verification for Phase 4 (evaluation only).

build: pick sample two-wheelers from the cached detections (not from tracker output), render one filmstrip per sample
       and per run (taat / no_topology): 10 thumbnails every 4 frames over the same crop, all visible IDs drawn.
score: read data/verification/phase4_labels.json (the ID read on the sample vehicle in each thumbnail:
       id > 0, 0 = vehicle in view but no visible box, -1 = vehicle out of view / fully hidden) and compute
       coverage, fragments and ID switches per run. A switch is an ID change where the new ID's own track was, 5
       frames earlier, more than 2 box heights away from the sample vehicle (i.e. it was on another vehicle).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
OUT = Path("outputs/phase4/verification")
SAMPLES = Path("data/verification/phase4_samples.json")
RUNS = {"taat": "", "no_topology": "ablation_no_topology"}
STARTS = {"AMAT_input10": [60, 140, 220], "TAAT_intersection_10fps": [30, 100, 170]}
STEP, N_THUMBS, PER_VIDEO = 4, 10, 6


def load_tracks(video, run):
    p = Path("outputs/phase4") / video / RUNS[run] / "tracks.json"
    return json.loads(p.read_text())["tracks"]


def track_at(tracks, frame, box):
    best, bi = None, 0.0
    for t in tracks:
        if frame in t["frames"]:
            b = t["boxes_frame"][t["frames"].index(frame)]
            x1, y1, x2, y2 = max(b[0], box[0]), max(b[1], box[1]), min(b[2], box[2]), min(b[3], box[3])
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            u = (b[2] - b[0]) * (b[3] - b[1]) + (box[2] - box[0]) * (box[3] - box[1]) - inter
            if inter / u > bi:
                best, bi = t, inter / u
    return best if bi >= 0.3 else None


def pick_samples():
    out = []
    for video, starts in STARTS.items():
        det = json.loads((Path("outputs/phase3") / video / "detections_adaptive.json").read_text())["frames"]
        per = PER_VIDEO // len(starts)
        for f0 in starts:
            d = np.array(det[f0]["dets"]).reshape(-1, 7)
            d = d[np.isin(d[:, 5], [1, 3]) & (d[:, 4] >= 0.4)]
            chosen = [int(np.argmax(d[:, 4]))] if len(d) else []
            while len(chosen) < min(per, len(d)):   # farthest-point sampling: spatially diverse
                c = (d[:, :2] + d[:, 2:4]) / 2
                dist = np.min(np.linalg.norm(c[:, None] - c[chosen][None], axis=2), axis=1)
                chosen.append(int(np.argmax(dist)))
            for k in chosen:
                out.append({"id": f"{video[:4].lower()}_{f0}_{len(out)}", "video": video, "frame": f0,
                            "box": np.round(d[k, :4], 1).tolist(), "score": round(float(d[k, 4]), 2)})
    return out


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    if not SAMPLES.exists():
        SAMPLES.write_text(json.dumps({"note": "picked from cached detections (score>=0.4, two-wheelers, farthest-point "
                                                "sampling), independent of tracker output", "samples": pick_samples()}, indent=1))
    samples = json.loads(SAMPLES.read_text())["samples"]
    for s in samples:
        frames = [s["frame"] + STEP * i for i in range(N_THUMBS)]
        tracks = {r: load_tracks(s["video"], r) for r in RUNS}
        follow = [track_at(tracks[r], s["frame"], s["box"]) for r in RUNS]
        cap = cv2.VideoCapture(f"data/{s['video']}.mp4")
        W, H = int(cap.get(3)), int(cap.get(4))
        views, last = [], np.array(s["box"], float)
        for f in frames:   # viewport follows the sample (either run's track, else last known box); same for both runs
            for t in follow:
                if t and f in t["frames"]:
                    last = np.array(t["boxes_frame"][t["frames"].index(f)], float)
                    break
            cx, cy = (last[0] + last[2]) / 2, (last[1] + last[3]) / 2
            side = int(min(H, max(160, 4 * max(last[2] - last[0], last[3] - last[1]))))
            x1, y1 = int(np.clip(cx - side / 2, 0, W - side)), int(np.clip(cy - side / 2, 0, H - side))
            views.append((x1, y1, side))
        s["thumb_frames"], s["viewports"] = frames, views
        imgs = {}
        for f in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            imgs[f] = img if ok else None
        for r, tr in tracks.items():
            thumbs = []
            for f, (x1, y1, side) in zip(frames, views):
                if imgs[f] is None:
                    continue
                z = 300 / side
                im = cv2.resize(imgs[f][y1:y1 + side, x1:x1 + side], (300, 300), interpolation=cv2.INTER_CUBIC)
                for t in tr:
                    if t["visible"] and f in t["frames"]:
                        bb = (np.array(t["boxes_frame"][t["frames"].index(f)]) - [x1, y1, x1, y1]) * z
                        bb = bb.astype(int)
                        if bb[2] < 0 or bb[3] < 0 or bb[0] > 300 or bb[1] > 300:
                            continue
                        cv2.rectangle(im, tuple(bb[:2]), tuple(bb[2:]), (0, 255, 255), 2)
                        cv2.putText(im, str(t["id"]), (bb[0], max(14, bb[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
                        cv2.putText(im, str(t["id"]), (bb[0], max(14, bb[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                if f == frames[0]:
                    sb = ((np.array(s["box"]) - [x1, y1, x1, y1]) * z).astype(int)
                    cv2.rectangle(im, (sb[0] - 4, sb[1] - 4), (sb[2] + 4, sb[3] + 4), (255, 255, 255), 3)
                cv2.putText(im, f"f{f}", (4, 292), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                thumbs.append(cv2.copyMakeBorder(im, 0, 4, 0, 4, cv2.BORDER_CONSTANT))
            while len(thumbs) % 5:
                thumbs.append(np.zeros_like(thumbs[0]))
            rows = [np.hstack(thumbs[i:i + 5]) for i in range(0, len(thumbs), 5)]
            cv2.imwrite(str(OUT / f"{s['id']}_{r}.png"), np.vstack(rows))
    SAMPLES.write_text(json.dumps({**json.loads(SAMPLES.read_text()), "samples": samples}, indent=1))
    print(len(samples), "samples:", [s["id"] for s in samples])


def score(labels_path):
    samples = {s["id"]: s for s in json.loads(SAMPLES.read_text())["samples"]}
    labels = json.loads(Path(labels_path).read_text())["samples"]
    res = {}
    for r in RUNS:
        agg = {"samples": 0, "in_view_thumbs": 0, "covered_thumbs": 0, "fragments": 0, "id_switches": 0, "per_sample": {}}
        for sid, lab in labels.items():
            if lab.get("exclude"):
                continue
            s = samples[sid]
            tracks = {t["id"]: t for t in load_tracks(s["video"], r)}
            seq = lab[r]
            frames = s["thumb_frames"]
            inview = [i for i, v in enumerate(seq) if v != -1]
            cov = [i for i in inview if seq[i] > 0]
            ids = [seq[i] for i in cov]
            distinct = list(dict.fromkeys(ids))
            switches = 0
            for a, b in zip(cov, cov[1:]):
                if seq[b] != seq[a]:   # ID change: was the new ID previously on another vehicle?
                    t_new, t_old = tracks[seq[b]], tracks[seq[a]]
                    f_ref = frames[b] - 5
                    if f_ref in t_new["frames"]:
                        p_new = np.array(t_new["foot_ref"][t_new["frames"].index(f_ref)])
                        near = min(t_old["frames"], key=lambda f: abs(f - f_ref))
                        p_old = np.array(t_old["foot_ref"][t_old["frames"].index(near)])
                        bh = t_old["boxes_frame"][0][3] - t_old["boxes_frame"][0][1]
                        if np.linalg.norm(p_new - p_old) > 2 * bh:
                            switches += 1
            agg["samples"] += 1
            agg["in_view_thumbs"] += len(inview)
            agg["covered_thumbs"] += len(cov)
            agg["fragments"] += max(0, len(distinct) - 1)
            agg["id_switches_auto"] = agg.get("id_switches_auto", 0) + switches
            switches = lab.get("switches", {}).get(r, switches)   # manual count wins (adjacent vehicles fool the rule)
            agg["id_switches"] += switches
            agg["per_sample"][sid] = {"coverage": f"{len(cov)}/{len(inview)}", "ids": distinct,
                                      "fragments": max(0, len(distinct) - 1), "id_switches": switches}
        agg["coverage"] = round(agg["covered_thumbs"] / max(agg["in_view_thumbs"], 1), 3)
        res[r] = agg
    (OUT / "verification_scores.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({r: {k: v for k, v in a.items() if k != "per_sample"} for r, a in res.items()}, indent=1))
    return res


def _iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)


def score_gt(gt_path="data/verification/phase4_gt_boxes.json", runs=None, root="outputs/phase4", out_name="verification_scores_gt.json",
             out_dir=None):
    """Score any run against the frozen ground-truth boxes (IoU >= 0.3 to a visible track box: GT boxes come from one run, box sizes differ between runs). An ID change is a
    switch if the new ID's track was on a different box (IoU < 0.3 with the GT box) at the previous thumbnail."""
    gt = json.loads(Path(gt_path).read_text())["samples"]
    runs = runs or RUNS
    res = {}
    for r, sub in runs.items():
        agg = {"samples": 0, "in_view_thumbs": 0, "covered_thumbs": 0, "fragments": 0, "id_switches": 0,
               "duplicate_boxes": 0, "per_sample": {}}
        for sid, g in gt.items():
            tracks = [t for t in json.loads((Path(root) / g["video"] / sub / "tracks.json").read_text())["tracks"] if t["visible"]]
            seq, dups = [], 0
            for th in g["thumbs"]:
                if not th["in_view"]:
                    seq.append(-1)
                    continue
                cands = {}
                if th["box"]:
                    for t in tracks:
                        vis = t.get("visible_frames", t["frames"])   # Phase 4.1: visibility per observation
                        if th["frame"] in t["frames"] and th["frame"] in vis:
                            v = _iou(t["boxes_frame"][t["frames"].index(th["frame"])], th["box"])
                            if v >= 0.3:
                                cands[t["id"]] = v
                last = next((x for x in reversed(seq) if x > 0), None)
                # sticky: keep the ID the vehicle already had if it is still on it (as read by eye)
                best = last if last in cands else (max(cands, key=cands.get) if cands else 0)
                dups += max(0, len(cands) - 1)
                seq.append(best)
            ids = [x for x in seq if x > 0]
            distinct = list(dict.fromkeys(ids))
            sw = 0
            cov_idx = [i for i, x in enumerate(seq) if x > 0]
            for a, b in zip(cov_idx, cov_idx[1:]):
                if seq[b] != seq[a]:
                    t_new = next(t for t in tracks if t["id"] == seq[b])
                    f_prev, box_prev = g["thumbs"][a]["frame"], g["thumbs"][a]["box"]
                    if f_prev in t_new["frames"] and _iou(t_new["boxes_frame"][t_new["frames"].index(f_prev)], box_prev) < 0.3:
                        sw += 1
            inview = [x for x in seq if x != -1]
            agg["samples"] += 1
            agg["in_view_thumbs"] += len(inview)
            agg["covered_thumbs"] += len(ids)
            agg["fragments"] += max(0, len(distinct) - 1)
            agg["id_switches"] += sw
            agg["duplicate_boxes"] += dups
            agg["per_sample"][sid] = {"seq": seq, "coverage": f"{len(ids)}/{len(inview)}", "fragments": max(0, len(distinct) - 1),
                                      "id_switches": sw, "duplicate_boxes": dups}
        agg["coverage"] = round(agg["covered_thumbs"] / max(agg["in_view_thumbs"], 1), 3)
        res[r] = agg
    od = Path(out_dir) if out_dir else OUT
    od.mkdir(parents=True, exist_ok=True)
    (od / out_name).write_text(json.dumps(res, indent=2))
    print(json.dumps({r: {k: v for k, v in a.items() if k != "per_sample"} for r, a in res.items()}, indent=1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "score", "score_gt"])
    ap.add_argument("--labels", default="data/verification/phase4_labels.json")
    a = ap.parse_args()
    build() if a.mode == "build" else score(a.labels) if a.mode == "score" else score_gt()
