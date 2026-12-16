"""Manual-verification helper for detector comparison (evaluation only).

review: pool target detections (bicycle/motorcycle, score >= conf) from all sources inside each crop, cluster
        them (IoU >= 0.3, class-agnostic two-wheeler), keep cluster ids stable across runs, and render numbered
        zoomed crops for a human to label. New clusters are drawn red, already-labelled ones grey.
score:  read human labels {crop: {"tp": [ids], "fp": [ids], "missed": n}} and report per-source TP/FP/recall.
Detection counts are never used as accuracy.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taat.detection import TARGET_CLASSES  # noqa: E402

OUT = Path("outputs/phase3/verification")


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)


def load_sources(paths):
    """{source_name: {"video:frame": [[x1,y1,x2,y2,s,c], ...]}} from benchmark detections.json and phase3 caches."""
    src = {}
    for p in paths:
        d = json.loads(Path(p).read_text())
        if "frames" in d:  # phase3 per-video cache
            src.setdefault(d["source"], {}).update({f"{d['video']}:{f['frame']}": f["dets"] for f in d["frames"]})
        else:
            for k, v in d.items():
                src.setdefault(k, {}).update(v)
    return src


def in_crop(b, c):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return c[0] <= cx < c[2] and c[1] <= cy < c[3]


def review(sources, regions, conf):
    OUT.mkdir(parents=True, exist_ok=True)
    cpath = OUT / "clusters.json"
    clusters = json.loads(cpath.read_text()) if cpath.exists() else {}
    for crop in regions["crops"]:
        cl = clusters.setdefault(crop["id"], [])
        known = {c["id"] for c in cl}
        key = f"{crop['video']}:{crop['frame']}"
        for name, per in sources.items():
            for b in per.get(key, []):
                if b[4] < conf or int(b[5]) not in TARGET_CLASSES or not in_crop(b, crop["box"]):
                    continue
                best = max(cl, key=lambda c: iou(c["rep"], b), default=None)
                if best is not None and iou(best["rep"], b) >= 0.3:
                    if name not in best["sources"]:
                        best["sources"].append(name)
                else:
                    cl.append({"id": max([c["id"] for c in cl], default=0) + 1, "rep": [round(v, 1) for v in b[:4]],
                               "sources": [name]})
        # render
        cap = cv2.VideoCapture(f"data/{crop['video']}.mp4")
        cap.set(cv2.CAP_PROP_POS_FRAMES, crop["frame"])
        ok, f = cap.read()
        x1, y1, x2, y2 = crop["box"]
        z = 3
        img = cv2.resize(f[y1:y2, x1:x2], None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
        for c in cl:
            r = (np.array(c["rep"]) - [x1, y1, x1, y1]) * z
            col = (0, 0, 255) if c["id"] not in known else (200, 200, 200)
            cv2.rectangle(img, (int(r[0]), int(r[1])), (int(r[2]), int(r[3])), col, 2)
            cv2.putText(img, str(c["id"]), (int(r[0]), int(r[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(img, str(c["id"]), (int(r[0]), int(r[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
        cv2.imwrite(str(OUT / f"review_{crop['id']}.png"), img)
        print(crop["id"], "clusters", len(cl), "new", len([c for c in cl if c["id"] not in known]))
    cpath.write_text(json.dumps(clusters, indent=1))


def score(regions, labels_path):
    clusters = json.loads((OUT / "clusters.json").read_text())
    labels = json.loads(Path(labels_path).read_text())["crops"]
    names = sorted({s for cl in clusters.values() for c in cl for s in c["sources"]})
    res = {n: {"tp": 0, "fp": 0} for n in names}
    gt_total = 0
    per_video = {}
    for crop in regions["crops"]:
        lab = labels[crop["id"]]
        tp, fp = set(lab["tp"]), set(lab["fp"])
        ids = {c["id"] for c in clusters[crop["id"]]}
        assert tp | fp == ids, f"{crop['id']}: unlabelled clusters {sorted(ids - tp - fp)}"
        gt = len(tp) + lab["missed"]
        gt_total += gt
        pv = per_video.setdefault(crop["video"], {"gt": 0, **{n: {"tp": 0, "fp": 0} for n in names}})
        pv["gt"] += gt
        for c in clusters[crop["id"]]:
            for s in c["sources"]:
                k = "tp" if c["id"] in tp else "fp"
                res[s][k] += 1
                pv[s][k] += 1
    def summ(d, gt):
        return {n: {**d[n], "recall": round(d[n]["tp"] / max(gt, 1), 3),
                    "precision": round(d[n]["tp"] / max(d[n]["tp"] + d[n]["fp"], 1), 3)} for n in names}
    out = {"ground_truth_two_wheelers": gt_total, "overall": summ(res, gt_total),
           "per_video": {v: {"gt": d["gt"], **summ(d, d["gt"])} for v, d in per_video.items()}}
    (OUT / "verification_scores.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["review", "score"])
    ap.add_argument("--sources", nargs="*", default=["outputs/phase3/benchmark/detections.json"])
    ap.add_argument("--regions", default="data/verification/phase3_regions.json")
    ap.add_argument("--labels", default="data/verification/phase3_labels.json")
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    reg = json.loads(Path(a.regions).read_text())
    review(load_sources(a.sources), reg, a.conf) if a.mode == "review" else score(reg, a.labels)
