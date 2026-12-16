<p align="center"><img src="docs/img/banner.svg" alt="TAAT: Topology-Aware Adaptive Tracking (illustration)" width="100%"></p>

<p align="center">
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-0B1A2E?logo=python&logoColor=white">
  <img alt="PyTorch 2.15" src="https://img.shields.io/badge/PyTorch-2.15-0B1A2E?logo=pytorch&logoColor=EE4C2C">
  <img alt="Apple Silicon MPS or CPU" src="https://img.shields.io/badge/runs_on-Apple_MPS_%7C_CPU-0B1A2E?logo=apple&logoColor=white">
  <img alt="Detector RT-DETR-R18" src="https://img.shields.io/badge/detector-RT--DETR--R18-2EC4B6">
  <img alt="Custom tracker, no Kalman filter" src="https://img.shields.io/badge/tracker-custom%2C_no_Kalman-F4A541">
</p>

Most trackers spend the same effort on every pixel and trust a motion model they never question. I wanted to try the
opposite: understand the road first, spend computation where small vehicles actually are, and keep only the parts that
survive measurement. TAAT tracks bicycles and motorcycles in Indian traffic video (1280×720 at 10 FPS) on an Apple M3
laptop (16 GB unified memory), with its own motion model, association and track lifecycle.

| **92%** | **3 → 30 of 43** | **4.1 / 1.4 FPS** | **0.06 vs 0.13** |
|:---:|:---:|:---:|:---:|
| AI-assisted sampled coverage on a held-out sample (69/75 thumbnails, 13 vehicles, 0 ID switches) | aerial two-wheelers found in a 43-vehicle sample: full frame → adaptive tiles | end-to-end throughput, curved road / intersection (720p, Apple M3) | box heights of prediction error: image-space beat road-based prediction |

<sub>The 92% is coverage on a small sample read by an AI assistant, not overall tracking accuracy. The held-out vehicles come from
the same two videos (different time windows) and were selected from confident detections, so treat it as optimistic.</sub>

[Quick start](#quick-start) · [Pipeline](#pipeline) · [Adaptive detection](#adaptive-detection) · [Tracking](#tracking) ·
[What changed my mind](#what-changed-my-mind) · [Results](#results) · [Limitations](#limitations-and-disclosures) ·
[Technical details](docs/TECHNICAL_DETAILS.md)

## Quick start
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # exact tested env: requirements-lock.txt (macOS arm64, Python 3.12.7)
brew install ffmpeg                 # or: sudo apt install ffmpeg (needed for the annotated video)
python run_taat.py --input path/to/video.mp4 --output out/my_video
```
```bash
python tests/test_phase2.py && python tests/test_phase3.py && python tests/test_phase4.py
```
The first run downloads SegFormer-B0 and RT-DETR-R18 from Hugging Face. Each run writes an annotated video, `tracks.json`,
`trajectories.csv`, a trajectory overlay, cached detections, timings (`run_report.json`) and the scene analysis (`scene/`).
The input videos aren't in this repository; to rerun the evaluation, place them at `data/AMAT_input10.mp4` and
`data/TAAT_intersection_10fps.mp4`.

## Pipeline
```mermaid
flowchart LR
    A["Video<br/>1280×720, 10 FPS"] --> B["Scene analysis<br/>SegFormer-B0 road map,<br/>topology, camera drift"]
    B --> C["Camera compensation<br/>ORB homography per frame"]
    C --> D["Adaptive detection<br/>RT-DETR-R18: full frame<br/>+ selective tiles"]
    D --> E["Association<br/>soft costs + Hungarian"]
    E --> F["Lifecycle<br/>birth, stop, occlusion, death"]
    F --> G["Outputs<br/>video, tracks, trajectories,<br/>reports"]
    B -.->|where to tile| D
    B -.->|exit gates, weak cue| F
```

| The assignment required | What I chose to do on top |
|---|---|
| my own motion prediction, association and track lifecycle | read the road first: three-state road map, topology, exit gates |
| no SORT / DeepSORT / ByteTrack / Norfair, no Kalman filter | adaptive tiling driven by road prior and observed box sizes |
| pretrained models only, local Apple Silicon (MPS or CPU) | benchmark three detectors before picking one (RT-DETR-R18) |
| measured results, nothing fabricated | test my own ideas against simpler baselines and drop the losers |

## Adaptive detection
<img src="docs/img/adaptive_detection.svg" alt="Full-frame versus selective tiled detection, with measured recall and cost" width="100%">

A 20 px scooter squeezed into a 640 px detector input is barely 10 px. Instead of upscaling everything, TAAT keeps one
full-frame pass and adds zoomed tiles where the road prior, a fitted size model and the boxes it has already seen say
small vehicles live. On the aerial video that took sample recall from 3/43 to 30/43, and it costs real time (more below).

## Tracking
<img src="docs/img/association.svg" alt="Association: gating, normalised costs and Hungarian assignment (schematic)" width="100%">
<img src="docs/img/lifecycle.svg" alt="Track lifecycle states and transitions (schematic)" width="100%">

Motion is a least-squares fit in image space: constant velocity by default, acceleration only when six consecutive
confident observations clearly earn it. Association mixes seven normalised costs; the only hard rule is the uncertainty
gate, so topology and class can nudge a match but never veto one. Low-confidence boxes can keep a track alive but never
start one, and a vehicle that stops in traffic keeps its ID.

## What changed my mind
<img src="docs/img/topology.svg" alt="Road topology: mask states, junctions, exit gates and what the final tracker uses (schematic)" width="100%">

My original hypothesis was that road geometry should drive motion prediction: follow the centreline on curves, branch
into route hypotheses at junctions. It's a lovely idea and it lost. Measured against plain image-space extrapolation,
road-based prediction was worse everywhere I tested it, and the tracking ablation agreed: with topology-driven motion
TAAT reached 89/100 sampled coverage with 3 fragments, 2 ID switches and 5 duplicate boxes, while the same tracker with
topology switched off reached 89/100 with none. Perspective, wide roads and a polyline centreline were adding error.

<img src="docs/img/motion_comparison.svg" alt="Measured prediction error of road-based versus image-space prediction" width="100%">

So I changed the design rather than the story. Topology now decides where detection effort goes, provides exit gates and
occlusion context, and acts as a weak association cue. It does not improve tracking accuracy: the corrected tracker
ties the topology-free one (85/100 with 1/1/1 vs 84/100 with 1/1/0 fragments/switches/duplicates). The road-motion
numbers come from a superseded code version, kept in `outputs/phase4/`.

## Results
<img src="docs/img/performance.svg" alt="Measured per-frame processing time and the tile-detection bottleneck" width="100%">

| Evaluation sample | Vehicles | Sampled coverage | Fragments | ID switches | Duplicates |
|---|:---:|:---:|:---:|:---:|:---:|
| Held-out (unseen windows, read once on the frozen pipeline) | 13 | 69/75 (92%) | 1 | 0 | 0 |
| Development (used while building; not independent) | 12 | 86/100 | 2 | 2 | 0 |

Per-frame detection dominates: 120 ms of tiles on the curved road and 451 ms at the intersection, against 11 and 85 ms of
tracking. Model initialisation is reported separately (4.0 s and 3.2 s). Every number links back to a saved report in
[TECHNICAL_DETAILS.md](docs/TECHNICAL_DETAILS.md).

## Limitations and disclosures
**Where it breaks.** Tiny aerial vehicles get labelled car or truck and stay hidden; slow riders bunched at the far end
swap IDs; car → rider switches happen; dense queues and crossing crowds are hard. Stationary filtering isn't perfect:
one parked bike at the intersection is shown because box jitter counted as movement. Scores sitting exactly on the 0.30
/ 0.12 thresholds change the outcome (rounded cached scores give 35 instead of 31 visible curved-road tracks). If camera
alignment fails on a moving camera the run stops with an error; without ffmpeg it stops after `tracks.json`.

**AI assistance.** I built this with Claude (Anthropic) as a coding assistant. Every evaluation label (detector sample
and both trajectory samples) came from Claude's visual inspection of zoomed crops and filmstrips; there was no
independent human annotation. Labels live in `data/verification/`.

**Reproducibility.** Exact package versions are in `requirements-lock.txt`; the tracker is deterministic for identical
detections. Real frames and annotated videos are excluded here because I couldn't confirm redistribution rights for the
input videos; every figure in this README is an original schematic or a chart drawn from saved numbers.

**Next.** A larger, independently annotated ground truth with MOTA/IDF1, a detector fine-tuned on aerial Indian traffic
(with an auto-rickshaw class), stronger appearance features for crowds, and faster batched tile inference.
**Incremental traffic learning** from confirmed trajectories is future work only (interfaces in
`taat/topology_evidence.py`), as is the left-hand-traffic prior, which is configurable but not used by the final tracker.

**Licences.** No project licence chosen yet. Weights are downloaded at run time, never redistributed. SegFormer-B0:
NVIDIA Source Code License for SegFormer, non-commercial use only (research or evaluation); the text doesn't name
trained weights explicitly. RT-DETR-R18: Apache-2.0. YOLO11 / Ultralytics: AGPL-3.0, only in the optional benchmark.
Development log: [DEVELOPMENT_STATUS.md](DEVELOPMENT_STATUS.md).
