"""Final independent (held-out) evaluation of the submission output (outputs/final/<video>/).

build: pick sample two-wheelers from the final detections in time windows NOT used during development
       (development windows: curved 60-96/140-176/220-256, intersection 30-66/100-136/170-206), score >= 0.4,
       farthest-point sampling (independent of tracker output); render one filmstrip per sample (8 thumbnails,
       every 4 frames) with all visible IDs, viewport following the vehicle.
score: read data/verification/final_holdout_labels.json (ID on the vehicle per thumbnail: id > 0, 0 = no visible
       box, -1 = out of view / not verifiable; manual switches / duplicates) and report coverage etc.
The tracker is frozen; these labels are read once and never used for tuning.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase4_verify import track_at  # noqa: E402

ROOT = Path("outputs/final")
OUT = ROOT / "evaluation" / "holdout"
SAMPLES = Path("data/verification/final_holdout_samples.json")
LABELS = Path("data/verification/final_holdout_labels.json")
STARTS = {"AMAT_input10": [20, 100, 180, 260], "TAAT_intersection_10fps": [0, 68, 138]}
STEP, N, PER_START = 4, 8, 2


def pick():
    out = []
    for video, starts in STARTS.items():
        det = json.loads((ROOT / video / "detections_adaptive.json").read_text())["frames"]
        for f0 in starts:
            d = np.array(det[f0]["dets"]).reshape(-1, 7)
            d = d[np.isin(d[:, 5], [1, 3]) & (d[:, 4] >= 0.4)]
            if not len(d):
                continue
            chosen = [int(np.argmax(d[:, 4]))]
            c = (d[:, :2] + d[:, 2:4]) / 2
            while len(chosen) < min(PER_START, len(d)):
                chosen.append(int(np.argmax(np.min(np.linalg.norm(c[:, None] - c[chosen][None], axis=2), axis=1))))
            for k in chosen:
                out.append({"id": f"ho_{video[:4].lower()}_{f0}_{len(out)}", "video": video, "frame": f0,
                            "box": np.round(d[k, :4], 1).tolist(), "score": round(float(d[k, 4]), 2)})
    return out


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    samples = pick()
    for s in samples:
        tracks = json.loads((ROOT / s["video"] / "tracks.json").read_text())["tracks"]
        vis = [t for t in tracks if t["visible_frames"]]
        follow = track_at(tracks, s["frame"], s["box"])
        frames = [s["frame"] + STEP * i for i in range(N)]
        cap = cv2.VideoCapture(f"data/{s['video']}.mp4")
        W, H = int(cap.get(3)), int(cap.get(4))
        last, thumbs = np.array(s["box"], float), []
        for f in frames:
            if follow and f in follow["frames"]:
                last = np.array(follow["boxes_frame"][follow["frames"].index(f)], float)
            side = int(min(H, max(160, 4 * max(last[2] - last[0], last[3] - last[1]))))
            cx, cy = (last[0] + last[2]) / 2, (last[1] + last[3]) / 2
            x1, y1 = int(np.clip(cx - side / 2, 0, W - side)), int(np.clip(cy - side / 2, 0, H - side))
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            if not ok:
                continue
            z = 300 / side
            im = cv2.resize(img[y1:y1 + side, x1:x1 + side], (300, 300), interpolation=cv2.INTER_CUBIC)
            for t in vis:
                if f in t["visible_frames"]:
                    bb = ((np.array(t["boxes_frame"][t["frames"].index(f)]) - [x1, y1, x1, y1]) * z).astype(int)
                    if bb[2] < 0 or bb[3] < 0 or bb[0] > 300 or bb[1] > 300:
                        continue
                    cv2.rectangle(im, tuple(bb[:2]), tuple(bb[2:]), (0, 255, 255), 2)
                    for c, th in (((0, 0, 0), 4), ((0, 255, 255), 2)):
                        cv2.putText(im, str(t["id"]), (bb[0], max(14, bb[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, th)
            if f == frames[0]:
                sb = ((np.array(s["box"]) - [x1, y1, x1, y1]) * z).astype(int)
                cv2.rectangle(im, (sb[0] - 4, sb[1] - 4), (sb[2] + 4, sb[3] + 4), (255, 255, 255), 3)
            cv2.putText(im, f"f{f}", (4, 292), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            thumbs.append(cv2.copyMakeBorder(im, 0, 4, 0, 4, cv2.BORDER_CONSTANT))
        rows = [np.hstack(thumbs[i:i + 4]) for i in range(0, len(thumbs), 4)]
        cv2.imwrite(str(OUT / f"{s['id']}.png"), np.vstack(rows))
        s["thumb_frames"] = frames
    SAMPLES.write_text(json.dumps({"note": "held-out sample, picked from final detections outside development windows",
                                   "samples": samples}, indent=1))
    print(len(samples), [s["id"] for s in samples])


def score():
    labels = json.loads(LABELS.read_text())["samples"]
    agg = {"samples": 0, "in_view": 0, "covered": 0, "fragments": 0, "id_switches": 0, "duplicate_boxes": 0}
    per = {}
    for sid, lab in labels.items():
        seq = lab["ids"]
        inview = [x for x in seq if x != -1]
        ids = [x for x in seq if x > 0]
        frag = max(0, len(dict.fromkeys(ids)) - 1)
        agg["samples"] += 1
        agg["in_view"] += len(inview)
        agg["covered"] += len(ids)
        agg["fragments"] += frag
        agg["id_switches"] += lab.get("switches", 0)
        agg["duplicate_boxes"] += lab.get("duplicates", 0)
        per[sid] = {"coverage": f"{len(ids)}/{len(inview)}", "fragments": frag, "switches": lab.get("switches", 0)}
    agg["coverage"] = round(agg["covered"] / max(agg["in_view"], 1), 3)
    res = {"aggregate": agg, "per_sample": per}
    (ROOT / "evaluation" / "holdout_scores.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    build() if sys.argv[1] == "build" else score()
