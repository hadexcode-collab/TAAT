# TAAT — tracking tiny two-wheelers by asking the road first

This started as a take-home assignment: detect and track small vehicles, mostly bikes and scooters, in two Indian
traffic videos, with my own motion model, association and track lifecycle. The rules: no SORT / DeepSORT / ByteTrack /
Norfair or equivalent trackers, no Kalman filter, pretrained detection and segmentation models allowed, no training,
and it had to run locally on Apple Silicon (MPS, with CPU as fallback). Measured numbers only.

## The idea, and what the data did to it
My bet was that a tracker shouldn't spend the same effort everywhere. If it understands the road first (where it is,
where it bends or splits, where vehicles enter and leave), it can decide where to look harder and how vehicles will
probably move. So TAAT (Topology-Aware Adaptive Tracking) starts by segmenting the road with SegFormer-B0 over 15
frames, keeping "never seen" separate from "road", then builds a skeleton with junctions, exit gates and reliability
scores. It also checks whether the camera moves; the drone video drifts about 24 px, so frames get aligned with ORB
homographies.

Half the bet paid off. Using scene context to decide *where to compute* clearly works (more below). The other half,
letting the road geometry *drive motion prediction*, did not. I built road-relative (Frenet) prediction along
centrelines plus route hypotheses through junctions, fully expecting curves and turns to be the easy win. Then I
measured it. Plain image-space extrapolation predicted better: 0.06 vs 0.13 box heights one frame ahead on the curved
road, and route hypotheses lost 0.15 vs 0.48 at the intersection. The tracking ablation agreed: TAAT with topology-driven
motion got 89/100 coverage with 3 fragments, 2 ID switches and 5 duplicate boxes; the same tracker with topology
switched off got 89/100 with zero of each. Perspective, wide roads and a polyline centreline were adding error, not
removing it.

So I changed the design rather than the story. The corrected controller predicts in image space with constant velocity
by default, switches to acceleration only when six consecutive confident observations justify it, and drops route
hypotheses (they lost a head-to-head I fixed before scoring). Topology is now a weak cue, plus context for tiling, exit
gates and occlusion limits. The corrected tracker ties the topology-free one: 85/100 (1 fragment, 1 switch, 1
duplicate) vs 84/100 (1/1/0). The topology-motion numbers above come from a superseded code version; reports are in
`outputs/phase4/` and `outputs/phase4_1/`.

## How the final tracker works
- **What I track.** Bicycles and motorcycles; cars, buses, trucks and people are kept as context. *Small* means box
  equivalent side √(w·h) < 32 px (configurable). *Moving* means the camera-compensated foot point moved ≥ 0.6 box
  heights and ≥ 3·√2 localisation σ. Parked vehicles are tracked but never shown; a vehicle that stops after moving keeps
  its ID (`S` in the video).
- **Detector.** I benchmarked YOLO11n, YOLO11s and RT-DETR-R18 on 55 visually verified two-wheelers. On full frames all
  of them missed the aerial bikes (recall ≤ 4/43); on zoomed tiles RT-DETR-R18 found 30/43 against 13/43 for YOLO11s.
  RT-DETR-R18 it is.
- **Adaptive detection.** Always a full-frame pass, plus zoomed tiles where small vehicles are likely: soft road prior ×
  zoom need from a fitted size model (box height vs. image row) + density of small boxes already seen, with up to 2
  dynamic tiles per frame. Nothing outside the road is thrown away; duplicates are merged per class. Sample recall: 3/43 →
  30/43 at the intersection, 11/12 → 11/12 on the curved road.
- **Association.** Normalised costs (position against an uncertainty gate, IoU, scale, direction, HSV appearance, a weak
  topology cue, soft class), weighted by vehicle size (tiny boxes get little appearance weight), crowding, occlusion and
  reliability. SciPy's Hungarian solver is the only borrowed piece. Low-confidence boxes (0.12–0.30) can continue a track
  but never start one.
- **Birth and death.** Confirmation needs 3 hits in 5 frames plus score evidence. A missed track survives 5 frames
  unexplained, 15 when another vehicle covers it, 30 behind a bus, truck or queue, and dies early if its uncertainty
  exceeds 3 box heights (no ghosts), it leaves the image, or it crosses a confirmed exit gate outwards. Uncertain road
  ends never kill a track. Class evidence accumulates over time; a late reclassification hides only what comes after it.

## Run it
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt             # minimum versions; requirements-lock.txt = exact env (macOS arm64, Py 3.12.7)
brew install ffmpeg                         # or: sudo apt install ffmpeg  (required: H.264 annotated video)
python run_taat.py --input path/to/video.mp4 --output out/my_video
python tests/test_phase2.py && python tests/test_phase3.py && python tests/test_phase4.py
```
The first run downloads SegFormer-B0 (Cityscapes) and RT-DETR-R18 (COCO) from Hugging Face. Each run writes
`annotated_tracking.mp4`, `tracks.json`, `trajectories.csv`, `trajectory_overlay.png`, `detections_adaptive.json`,
`evidence_tracks.json`, `run_report.json` (timings) and `scene/` (road mask, uncertainty, topology). The input videos and
anything showing their frames are not in this repository (I couldn't confirm redistribution rights); the submitted
reports are in `outputs/final/`. To rerun the evaluation, put the videos at `data/AMAT_input10.mp4` and
`data/TAAT_intersection_10fps.mp4`. The detector benchmark needs `pip install -r requirements-benchmark.txt` and YOLO11
weights in `models/`. The full development log is in `DEVELOPMENT_STATUS.md`.

## Numbers (Apple M3, MPS)
| | curved road (300 frames) | intersection (220 frames) |
|---|---|---|
| initialisation (models + warm-up) | 4.0 s | 3.2 s |
| scene analysis / detector calibration | 5.1 s / 5.3 s | 6.3 s / 6.1 s |
| per frame: detection full / tiles / camera / tracking (ms) | 62 / 120 / 0 / 11 | 65 / 451 / 28 / 85 |
| per-frame pass FPS / end-to-end FPS excl. (incl.) init | 5.2 / 4.1 (3.9) | 1.6 / 1.4 (1.4) |

Tracking quality (coverage = sampled thumbnails where the vehicle carried a visible box):
- **Held-out sample**, 13 vehicles in windows never looked at during development, read once on the frozen pipeline:
  69/75 = 0.92 coverage, 1 fragment, 0 ID switches, 0 duplicate boxes.
- **Development sample**, 12 vehicles I tuned against, so not independent: 86/100, 2 fragments, 2 switches, 0 duplicates.

**AI assistance, stated plainly:** I built this with Claude (Anthropic) as a coding assistant, and every evaluation label
(the detector sample and both trajectory samples) came from Claude's visual inspection of zoomed crops and filmstrips.
There was no independent human annotation. The held-out sample is independent in time, not in annotator. Labels are in
`data/verification/`.

## Where it breaks
Tiny aerial vehicles get labelled car or truck (tracked, but hidden); slow riders clustered at the far end swap IDs;
car → rider identity switches; dense queues and crossing crowds; one parked bike at the intersection is shown because box
jitter of about 1.9 box heights counted as movement. Results are sensitive to scores sitting exactly on the 0.30 / 0.12
thresholds (rounding cached scores to 0.01 gives 35 instead of 31 visible curved-road tracks). The aerial video runs at
1.4 FPS because tiles dominate. If camera alignment fails on a moving camera (too few ORB matches: low texture, blur) the
run stops with an error, which never happened on these two videos. Without ffmpeg the run stops after `tracks.json`.

## With another week
A larger, independently annotated ground truth with MOTA/IDF1; a detector fine-tuned on aerial Indian traffic with an
auto-rickshaw class; a stronger appearance embedding for crowds; motion learned from confirmed trajectories; batched or
compiled tile inference; tile planning driven by track density. **Incremental traffic learning** (road confidence, gate
directions and route probabilities from confirmed trajectories) is future work only: the interfaces are in
`taat/topology_evidence.py` and trajectories are already queued in `evidence_tracks.json`. Same for the left-hand-traffic
soft prior (`traffic_side_weight`), which is configurable and tested but not used by the final tracker.

## Licences
No project licence is chosen yet. Model weights are downloaded, never redistributed here. SegFormer-B0
(`nvidia/segformer-b0-finetuned-cityscapes-1024-1024`): its model card points to the NVIDIA Source Code License for
SegFormer (github.com/NVlabs/SegFormer/blob/master/LICENSE), which allows non-commercial use only, defined as research or
evaluation. The licence text does not mention trained weights explicitly. RT-DETR-R18 (`PekingU/rtdetr_r18vd`):
Apache-2.0. YOLO11 / Ultralytics: AGPL-3.0, used only by the optional benchmark script, never by `run_taat.py`.
