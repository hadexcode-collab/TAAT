"""Assemble outputs/phase3/comparison_report.md from measured JSON outputs (no new measurements)."""
import json
from pathlib import Path

R = Path("outputs/phase3")
bench = json.loads((R / "benchmark/benchmark.json").read_text())
ver = json.loads((R / "verification/verification_scores.json").read_text())
vids = {p.parent.name: json.loads(p.read_text()) for p in sorted(R.glob("*/phase3_report.json"))}

L = ["# TAAT Phase 3 — detector benchmark and adaptive detection", "",
     "All numbers measured on Apple M3 / MPS. Recall/precision come from the manual sample "
     f"({ver['ground_truth_two_wheelers']} two-wheelers in 6 crops, `data/verification/phase3_labels.json`); "
     "detection counts are not accuracy.", "",
     "## Detector benchmark (same 10 frames, 5 per video)", "",
     "| run | ms/frame (mean) | FPS | recall curved | recall intersection | recall all | precision all |",
     "|---|---|---|---|---|---|---|"]
pv = ver["per_video"]
for k, r in bench["runs"].items():
    o = ver["overall"].get(k, {})
    rc = pv.get("AMAT_input10", {}).get(k, {})
    ri = pv.get("TAAT_intersection_10fps", {}).get(k, {})
    L.append(f"| {k} | {r['ms_per_frame']['mean']} | {r['fps']} | {rc.get('tp')}/{pv['AMAT_input10']['gt']} | "
             f"{ri.get('tp')}/{pv['TAAT_intersection_10fps']['gt']} | {o.get('recall')} | {o.get('precision')} |")
L += ["", "## Full-frame only vs adaptive (selected detector, whole videos)", "",
      "| | " + " | ".join(vids) + " |", "|---|" + "---|" * len(vids)]
row = lambda lab, f: L.append(f"| {lab} | " + " | ".join(str(f(v, n)) for n, v in vids.items()) + " |")
row("frames", lambda v, n: v["frames"])
row("size model h = a*y_bottom + b", lambda v, n: f"a={v['size_model']['slope']}, b={v['size_model']['intercept']} (n={v['size_model']['n']})")
row("static tiles / mean tiles per frame", lambda v, n: f"{v['tiles_per_frame']['static']} / {v['tiles_per_frame']['mean']}")
row("tile zoom vs native", lambda v, n: ", ".join(str(t["zoom_vs_native"]) for t in v["tile_plan"]["tiles"]))
row("small-vehicle weight covered", lambda v, n: v["tile_plan"]["weight_covered_frac"])
row("full-only ms/frame (FPS)", lambda v, n: f"{v['timing_ms_per_frame']['full_only_total']} ({v['throughput_fps']['full_only']})")
row("adaptive ms/frame (FPS)", lambda v, n: f"{v['timing_ms_per_frame']['adaptive_total']} ({v['throughput_fps']['adaptive']})")
row("adaptive breakdown full/motion/tiles/merge ms", lambda v, n: "/".join(str(v['timing_ms_per_frame'][k]) for k in ("full", "motion", "tiles", "merge")))
row("overhead", lambda v, n: f"{v['timing_ms_per_frame']['adaptive_overhead_x']}x")
for src in ("full", "adaptive"):
    row(f"sample recall/precision {src}", lambda v, n, s=src: "{tp}/{gt} = {recall} / {precision}".format(
        gt=pv[n]["gt"], **pv[n][f"{v['detector']}@{s}"]))
    row(f"target detections tiny/small/medium/large ({src}, all frames)", lambda v, n, s=src: "/".join(
        str(x) for x in v[f"detections_{s}"]["targets_by_size_tier"].values()))
(R / "comparison_report.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
