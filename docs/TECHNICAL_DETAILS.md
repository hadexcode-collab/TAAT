# TAAT — technical details

The README is the short version. This page has the thresholds, formulas, full benchmark and ablation tables, and the
evaluation protocol. All parameters live in [`taat/config.py`](../taat/config.py); every number below comes from a saved
report in `outputs/`. Hardware for every measurement: Apple M3, 16 GB unified memory, PyTorch 2.15 on MPS; input video
1280×720 at 10 FPS.

## 1. Scene analysis (`scripts/phase2_topology.py`, `taat/road_mask.py`, `taat/exoskeleton.py`)
- SegFormer-B0 (Cityscapes) at native resolution on 15 evenly spaced frames. On the aerial video the default 512×512
  squash confirmed 3.5% of the image as road vs 36.7% at native resolution, so native resolution is used.
- Three-state vote per pixel: vehicles count as *unobserved*; a pixel needs ≥ 20% of frames observed; road ratio ≥ 0.7 →
  road, ≤ 0.3 → non-road, anything else (including never observed) → unknown. Unknown blobs become *inferred road* only if
  ≥ 80% of their known boundary is road.
- Curb refinement: in a band of 12% of min(H, W) at the road edge, remove blobs touching non-road whose chroma (Lab a/b)
  is above the 99th percentile of the road interior, or that got ≥ 20% sidewalk/terrain/vegetation votes.
- Topology: skeleton of the road mask (padded with road so the image border is not a boundary), spur pruning, junction
  clusters, gates classified as `image_exit`, `far_field_vanishing` (both confirmed exits), `uncertain_endpoint` and
  `interior_end`, each with a reliability score in [0, 1].
- Camera motion: ORB + RANSAC homography to the first frame; registered when the median corner displacement exceeds 0.5%
  of the image diagonal (curved road 3.8 px → static; intersection 24.5 px → registered).

## 2. Detector benchmark (`outputs/phase3/comparison_report.md`)
Ten frames (5 per video), warm-up excluded; recall on 55 AI-verified two-wheelers at score ≥ 0.25.

| run | ms/frame | curved (12) | intersection (43) | precision |
|---|---:|:---:|:---:|:---:|
| YOLO11n @640 | 12.7 | 6 | 0 | 1.00 |
| YOLO11s @640 | 17.5 | 8 | 0 | 1.00 |
| RT-DETR-R18 @640 | 61.1 | 11 | 3 | 1.00 |
| YOLO11n @1280 | 21.8 | 8 | 0 | 1.00 |
| YOLO11s @1280 | 40.8 | 8 | 4 | 1.00 |
| YOLO11n full + 3×3 tiles | 94.1 | 9 | 9 | 1.00 |
| YOLO11s full + 3×3 tiles | 181.7 | 11 | 13 | 1.00 |
| RT-DETR-R18 full + 3×3 tiles | 560.3 | 11 | 30 | 0.89 |

## 3. Adaptive detection (`taat/adaptive.py`)
- Size model: expected box height `h(y) = a·y_bottom + b`, fitted robustly to target boxes from 8 calibration frames
  (curved: a = 0.94, b = −323; intersection: a = 0.02, b = 10.2).
- Tile weight per pixel: `W = road_prior · need(y) + 0.5 · density_of_observed_small_boxes`, with
  `need(y) = clip((48 − h(y)·0.5) / 24, 0, 1)` (0.5 = 640 / 1280 full-frame scale). Road prior is soft: unknown 0.5,
  non-road 0.05, so nothing is excluded.
- Tile side chosen from {320, 480, 640} so the expected box reaches ~32 px at the 640 px detector input; greedy coverage
  stops at 85% of the weight, 8 tiles, or < 2% gain. Up to 2 dynamic tiles per frame around small full-frame detections.
- Merge: drop tile boxes cut by an inner tile edge, then class-aware suppression (IoU ≥ 0.5 or containment IoA ≥ 0.8).
- Small vehicle: √(w·h) < 32 px (tiny < 16, medium < 96).

| scene | full-frame recall | adaptive recall | tiles/frame | ms/frame full → adaptive |
|---|:---:|:---:|:---:|:---:|
| curved road | 11/12 | 11/12 | 2.0 | 62 → 184 |
| intersection | 3/43 | 30/43 | 8.2 | 70 → 645 |

## 4. Motion (`taat/motion.py`)
- Least-squares fit over the last 8 foot points in reference-frame pixels (camera-compensated).
- Constant velocity by default. Acceleration (quadratic fit) only if the last 6 observations are consecutive, all scored
  ≥ 0.30, the linear residual exceeds 0.05 box heights and the quadratic residual is < 0.6 × the linear one.
- Uncertainty: `σ = h · (0.15 + 0.35 · speed_h · k + 0.12 · missed) + residual`, with k frames ahead and speed in box
  heights per frame.
- Route hypotheses (junction only, during occlusion or > 30° directional ambiguity) are implemented but disabled by default.

## 5. Association (`taat/association.py`)
- Gate: a pair is feasible only if distance < 3 · (σ + h/2). This is the only hard constraint.
- Cost = weighted sum of normalised terms: position 0.30, IoU mismatch 0.20, appearance (HSV histogram, Bhattacharyya)
  0.15, scale 0.10, direction 0.10, class (soft) 0.05, topology 0.03. Per-pair adaptation: appearance × 0.2 below 16 px
  and × 0.5 below 32 px; topology × reliability; after a miss IoU × 0.5 and position × 1.2; appearance and direction × 1.5
  when several candidates share the gate; direction × 1.3 in junctions and 0 for slow tracks; weights renormalised.
- Two stages solved with SciPy `linear_sum_assignment`: all tracks × boxes with score ≥ 0.30 (max cost 0.65), then
  established tracks × boxes 0.12–0.30 (max cost 0.45). Births only from unmatched boxes ≥ 0.30 that don't overlap a live
  or just-missed track. Cross-class duplicates (IoU ≥ 0.7) are fused into one box carrying a class distribution.

## 6. Lifecycle (`taat/tracker.py`)
- Confirmation: 3 hits in the first 5 frames and summed score ≥ 0.9.
- Moving: max displacement ≥ 0.6 box heights and ≥ 3·√2 · σ_loc (σ_loc = 0.05 h, plus 1.5 px when frames are registered).
- Stopped: moved before, speed < 0.02 box heights per frame for 3 observations.
- Missed limits: 5 frames unexplained, 15 if the predicted box is ≥ 30% covered by another vehicle, 30 if covered by a bus
  or truck or ≥ 2 stopped tracks lie within 3 box heights (queue).
- Termination: limit exceeded, σ > 3 box heights, leaving the image, or a verified outward crossing of a confirmed exit
  gate (moved, outward speed ≥ 0.05 h/frame, last seen at the gate line). Uncertain endpoints never terminate a track.
- Class evidence: decayed sum (0.97 per observation) of score × clip(side / 64, 0.1, 1); target/non-target hysteresis at
  0.55 / 0.45. Visibility is per observation: ever confirmed, moved, and two-wheeler at that time; frames before the class
  settles are back-filled only if undecided (P ≥ 0.45); frames after a target → non-target change are hidden.

## 7. Evaluation protocol
- Labels were produced by Claude (the AI assistant used during development) by visual inspection of zoomed crops and
  filmstrips; there is no independent human annotation. Files: `data/verification/`.
- Development sample: 12 two-wheelers (6 per video) picked from detections (score ≥ 0.4, farthest-point sampling),
  10 thumbnails every 4 frames; used while developing Phases 4 and 4.1, so not independent.
- Held-out sample: 13 two-wheelers in time windows never inspected during development, 8 thumbnails every 4 frames,
  read once on the frozen pipeline. Biases: same two videos, confident detections only, and thumbnails where the vehicle
  could not be identified (dense crowd, left the viewport) were excluded.
- Coverage = in-view thumbnails where the vehicle carried a visible box. Fragment = an extra distinct ID on the vehicle.
  Switch = the vehicle receives an ID that was on another vehicle. Duplicate = a second visible box on it.

## 8. The topology ablation (`outputs/phase4/ablation_report.md`, `outputs/phase4_1/comparison_report.md`)
Development sample, 100 in-view thumbnails. Phase 4 variants (superseded code with Frenet prediction):

| variant | coverage | fragments | switches | duplicates |
|---|:---:|:---:|:---:|:---:|
| all topology on (Phase 4 TAAT) | 89 | 3 | 2 | 5 |
| without road / route motion | 89 | 1 | 1 | 0 |
| without topology cost | 89 | 2 | 2 | 0 |
| without exit gates | 89 | 3 | 2 | 0 |
| topology off | 89 | 0 | 0 | 0 |
| Phase 4.1 corrected TAAT | 85 | 1 | 1 | 1 |
| Phase 4.1 topology off | 84 | 1 | 1 | 0 |

Median prediction error in box heights (`outputs/phase4/prediction_diagnostic.json`; detections as reference):

| case | 1 frame: road-based / image | 5 frames: road-based / image |
|---|:---:|:---:|
| curved road, Frenet | 0.13 / 0.06 | 0.48 / 0.34 |
| intersection, Frenet | 0.16 / 0.14 | 0.47 / 0.40 |
| intersection, route hypotheses | 0.48 / 0.15 | 1.31 / 0.52 |

Phase 4.1 utility check, decided before scoring (`outputs/phase4_1/utility_check_routes_on.json`): acceleration beat
constant velocity on the curved road (0.09 vs 0.44 at 1 frame) but not at the intersection (0.26 vs 0.12) and was kept;
route hypotheses lost (0.24 vs 0.13) and were disabled.

## 9. Throughput (`outputs/final/*/run_report.json`)
| | curved road (300 frames) | intersection (220 frames) |
|---|:---:|:---:|
| initialisation | 3.98 s | 3.17 s |
| scene analysis / calibration + planning | 5.12 s / 5.25 s | 6.30 s / 6.12 s |
| per frame: decode / camera / full / tiles / merge / track (ms) | 0.3 / 0 / 61.9 / 119.6 / 0.9 / 10.5 | 0.4 / 27.9 / 65.4 / 451.2 / 6.5 / 85.4 |
| per-frame pass | 5.18 FPS | 1.57 FPS |
| annotation pass | 4.30 s | 3.77 s |
| end-to-end, excluding / including initialisation | 4.13 / 3.92 FPS | 1.41 / 1.38 FPS |

Reproducibility note: the tracker is deterministic, but cached detections rounded to 0.01 put 198 scores exactly on the
0.30 threshold and 1,578 on 0.12; tracking the rounded cache gives 35 visible curved-road tracks instead of the live 31.
The submitted results use the live entry point.
