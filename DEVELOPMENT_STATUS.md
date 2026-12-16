# Development Status

## Phase 1 — Road segmentation ✅ (2026-12-15)

### Environment (measured)
- Apple M3, 8 cores, 16 GB, macOS 27.0.1
- Python 3.12.7 venv (`.venv`), torch 2.15.0 (MPS available), transformers 5.27.1,
  opencv-python 5.1.0, numpy 2.5.5
- Video: 1280×720, 10 FPS, 300 frames, 30.0 s, H.264

### What was built
- SegFormer-B0 Cityscapes inference on 5 evenly spaced frames (0, 75, 150, 224, 299).
- Occlusion-aware temporal vote: vehicle/person pixels count as *unobserved*, not as non-road;
  `road_ratio = road_votes / non_vehicle_observations`, threshold 0.5; pixels occluded in every
  frame default to road. Then 15 px close/open, drop components < 1 % of image, fill holes.
- Assert-based self-check of the vote runs at script start.

### Results (from `outputs/phase1/phase1_report.json`)
| Metric | Value |
|---|---|
| Device | MPS |
| Model load (weights cached) | 5.73 s |
| Inference / frame, MPS (after 1 warm-up) | mean 31.4 ms (30.3–33.7) |
| Inference / frame, CPU (after 1 warm-up) | mean 184.4 ms (181.8–187.0) |
| Per-frame road fraction | 0.303–0.329 |
| Per-frame vehicle+person fraction | 0.048–0.088 |
| Aggregated mask road fraction | 0.350 |
| Mask connected components / holes | 1 / 0 |

Timing covers preprocessing, the forward pass, bilinear upsampling to 1280×720 and argmax.
The processor resizes to **512×512** (non-aspect-preserving) by default.

### Observed limitations
1. **Curb/verge leakage**: the yellow-black curb and a strip of roadside verge are labelled `road`
   in all 5 frames, so the mask's right boundary sits ~50–100 px outside the true carriageway
   edge (white edge line) in the lower half of the image.
2. **Ragged far-field boundary**: near the horizon (y ≈ 330–380) vehicles occlude the road in
   most frames and the 512×512 squash loses detail; the top contour follows vehicle outlines.
3. **Only 5 frames**: pixels occluded in all of them are assumed road. More frames would make
   the vote more robust at near-zero cost (31 ms/frame).
4. Small spurious road blobs (parked-vehicle area, footpath on right) appear in the ratio map;
   removed by the min-area filter.
5. Cityscapes domain gap (European dashcam vs. Indian roadside camera): road class holds up,
   but two-wheelers are split between `motorcycle`, `rider` and `person`.

### Suitability for skeleton extraction
**Usable with caveats.** One connected, hole-free region covering a single curved carriageway.
- A raw medial-axis skeleton will be pulled by the image border (road is cut by the bottom and
  left edges) and by perspective (near width ≫ far width), so it will not equal the lane
  centerline. Use row-wise left/right-boundary midpoints or ground-plane (homography) rectification.
- Correct the right boundary first (curb leakage), e.g. via edge-line detection, otherwise
  curvature and lateral offset (`d`) estimates will be biased.
- No branches/junctions visible: expected topology is one entry gate (far, x ≈ 750–930,
  y ≈ 340–370) and one exit gate (bottom edge).

### Artefacts
`outputs/phase1/`: `frame_XXXX.png` (5), `seg_overlay_XXXX.png` (5), `road_mask.png`,
`road_ratio_heatmap.png`, `road_mask_overlay.png`, `phase1_report.json`.

## Phase 2 — Refined segmentation, road exoskeleton, controller ✅ (2026-12-15)

Run: `.venv/bin/python scripts/phase2_topology.py data/AMAT_input10.mp4 data/TAAT_intersection_10fps.mp4`
Tests: `.venv/bin/python tests/test_phase2.py` (8/8 pass). One shared config (`taat/config.py`), no
per-video logic. Phase 1 script still reproduces its result (mask road fraction 0.3503).

### Inputs
- `AMAT_input10.mp4`: 1280×720, 10 FPS, 300 frames; static roadside camera, curved road.
- `TAAT_intersection_10fps.mp4`: 1280×720, 10 FPS, 220 frames (+ AAC audio, ignored); elevated drone-like
  oblique view of a large multi-arm intersection.

### Pipeline
1. 15 evenly spaced frames. Camera motion: ORB + RANSAC homography to frame 0; if median corner displacement
   > 0.5 % of the diagonal (7.3 px), label maps are warped onto frame 0 (outside view = unobserved).
2. SegFormer-B0 run twice per frame: default (512×512 squash) and hi-res (native 1280×720, aspect kept).
3. Three-state vote: vehicle/person pixels = unobserved. Confirmed road needs ≥ 20 % of frames observed and
   road ratio ≥ 0.7; non-road ≤ 0.3; everything else (incl. never observed) = UNKNOWN. Unobserved pixels are
   never road.
4. Unknown resolution: an unknown blob becomes ROAD_INFERRED only if ≥ 80 % of its known ring is road.
5. Boundary refinement (curb leakage): in a band of 12 % of min(H, W) at the road edge, a pixel is a
   candidate if its chroma (Lab a/b on the temporal-median background) is an outlier vs the road interior
   (99th percentile Mahalanobis) or it got sidewalk/terrain/vegetation votes ≥ 20 %. Candidate blobs touching
   non-road are removed, gaps between them are closed (striped curbs), cut-off slivers dropped. Chroma-only,
   so zebra crossings, lane paint and shadows survive.
6. Exoskeleton: mask padded with *road* (image border is not a road boundary), skeleton at ¼ scale,
   crossing-number graph, spur pruning (< 1.2 × junction half-width), degree-2 merge, clip to image.
   Per branch: Gaussian-smoothed centerline, local width (2 × clearance to real boundaries), curvature,
   turning angle, width-normalised curvature. Junction nodes merged into clusters. Gates = terminals
   (image_border / interior_end) with inward normal; direction of travel NOT assumed. Routes = shortest path
   (in road widths) for every ordered gate pair, labelled straight / image_left / image_right / u_turn.
7. Frenet transform (`taat/frenet.py`): s, d in px plus perspective-normalised s_w (road widths) and
   d_norm (−1..1). Not metres (no calibration).
8. Controller (`taat/controller.py`): scene class + each utility with enabled / reason / evidence / params.
   Left-hand traffic is a soft prior: `traffic_side_weight` returns a weight in [1−s, 1+s], s = 0.3, never 0.

### Measured results (Apple M3, MPS)
| | curved (AMAT) | intersection |
|---|---|---|
| camera median / max corner disp px | 3.8 / 16.2 → static | 24.5 / 42.1 → registered |
| SegFormer ms/frame default / hi-res | 33.5 / 88.6 | 34.4 / 89.3 |
| road IoU default vs hi-res | 0.914 | 0.244 |
| confirmed road (3-state) default / hi-res | 34.4 % / 34.0 % | **3.5 %** / 36.7 % |
| final states: confirmed / inferred / unknown / removed | 31.1 / 0 / 2.2 / 3.2 % | 31.0 / 0.02 / 10.8 / 5.8 % |
| scene class | curved_road | intersection |
| branches (straight/curved/connector) | 0/1/0 | 0/3/13 |
| junction clusters / gates / routes | 0 / 2 / 2 | 1 (9 arms) / 11 / 74 (72 via junction) |
| width p10/p50/p90 px (ratio) | 59 / 138 / 297 (5.0×) | 41 / 73 / 114 (2.8×) |
| total per video (excl. 1.0 s model load) | 5.1 s | 6.4 s |
| exoskeleton | 0.26 s | 0.24 s |

Hi-res mode is used. On the aerial view the default squash finds almost no road (3.5 % confirmed). No
ground truth exists: IoU is agreement, not accuracy; the choice was made by inspecting `seg_compare.png`.

### Controller outcome
Curved: curvature-aware motion ON, linear OFF, multi-route OFF (no junction), perspective detection ON (5.0×),
occlusion recovery ON (vehicle occupancy 0.116), route learning OFF. Intersection: camera compensation ON,
multi-route ON, route learning ON, occlusion recovery ON (junction present). See
`outputs/phase2/comparison_report.md`.

### Development issues found and fixed (by visual inspection)
- Replicate padding put the medial axis of the wide near-field road outside the image → pad with road.
- Small road padding let the array edge act as a boundary (fake branch) → pad 1× image, skeleton at ¼ scale
  (full-res thinning took 14 s; now 0.26 s).
- Spur pruning used clearance inside the padding (unbounded) and deleted the real centerline → pruning uses
  image-bounded clearance.
- Full-Lab appearance test removed zebra crossings and black curb stripes survived → chroma-only + gap closing.
- Width ratio counted junction interiors → junction discs excluded.
- One test expectation was wrong (curved turn angle excludes border-cut ends: 71°, not 90°); fixed the test.

### Limitations (honest)
1. **Intersection segmentation is the main blocker.** Cityscapes→aerial domain gap: 10.8 % of the image is
   unknown, 80 % of it ambiguous (votes flip road ↔ building/sidewalk/fence), 20 % vehicle-occluded. The top
   arm and the right carriageways beyond x ≈ 880 are not in the mask, so their gates/routes are missing.
   Gates near the bottom are over-segmented (G4/G5, G6/G10 near-duplicates), routes therefore over-counted.
2. Intersection vehicle occupancy (0.003) is under-estimated: SegFormer rarely labels the tiny aerial vehicles.
3. Width ratio conflates depth with genuinely different arm widths (intersection 2.8× is partly real perspective
   of the oblique view, partly arm width).
4. Boundary refinement also removed some genuine road at the intersection (bottom-left, near the bus);
   the gutter strip between the curved road's edge line and curb remains road.
5. Gate segments of border-cut roads use local width at the border, not the border run, and may extend outside
   the image. Maneuver labels are image-plane (assume a top-down-like view), not driver left/right.
6. Curvature is in image pixels; width-normalised values only partly compensate perspective.
7. The temporal-median background of the curved road contains ghost vehicles (dense traffic).

### Optional manual correction (implemented, NOT applied)
`--manual-dir DIR` reads `DIR/<video_stem>.json` = `{"add_road": [[[x,y],...]], "remove_road": [...]}`;
stored as separate states 5/6. Automatic refinement is unreliable for the intersection arms, so this is the
documented fallback; no correction file was created.

### Artefacts (per video under `outputs/phase2/<video_stem>/`)
`refined_mask.png`, `uncertainty_mask.png` (colour) + `uncertainty_states.png` (codes 0–6),
`road_exoskeleton.png`, `routes.png`, `seg_compare.png`, `background.png`, `topology.json`,
`controller_decisions.json`, `phase2_report.json`. Cross-scene: `outputs/phase2/comparison_report.md/.json`.

## Phase 2.1 — Soft, reliability-scored topology ready for motion-derived refinement ✅ (2026-12-15)

Goal: keep topology useful where it is good, harmless where it is not, and ready to be corrected by vehicle
trajectories later. No manual correction, no new segmentation model, no trajectory learning.

### Changes
- **Duplicate gates / artificial branches** (`taat/exoskeleton.py`):
  - two terminal tips closer than their mean end width *and* joined through the road mask = one exit; the
    shorter branch is dropped if it hangs off a junction (`_dedup_terminals`);
  - isolated fragments shorter than their own width are dropped (border clipping artefacts);
  - interior stubs that leave a junction by < 1 road width are dropped as ragged-boundary artefacts **unless
    they end in UNKNOWN** (then they are truncated arms and kept as uncertain). Dropped stubs are listed in
    `topology.json → dropped_artificial_branches`.
- **Gate kinds** (`taat/reliability.py`): `image_exit` (on the image border, confirmed), `far_field_vanishing`
  (narrows to < 0.5 × branch width outside junctions along ≥ 2 widths of road, confirmed),
  `uncertain_endpoint` (UNKNOWN just beyond the mask end: segmentation limit, not road end),
  `interior_end` (anything else). `confirmed_exit` is true only for the first two.
- **Reliability scores** (0..1): branch = (1 − unknown share in a 1.5-width corridor) × (1 − 0.5 × inferred
  share); junction = 1 − unknown share in its disc; gate = kind base (1.0/0.8/0.5/0.3) × branch reliability.
- **Soft priors**: per-pixel road prior by state, always in [0.05, 0.95]; route `prior_prob` per source gate
  weighted by reliability, with ≥ 5 % `off_topology_prob` reserved for movements not in the topology.
  Topology never masks detections or forbids a track state.
- **Motion zones + image-space fallback**: `motion_zones.png` (codes) / `topology_reliability.png`: Frenet
  corridors of reliable branches (≥ 0.6), junction discs (multi-route), everything else road-ish → image-space
  kinematics. `select_motion_model(zone, branch_map, x, y)` is the tracker interface;
  `taat/motion_fallback.py` = least-squares constant velocity, uncertainty growing with horizon (no Kalman).
- **Trajectory-evidence interfaces** (`taat/topology_evidence.py`): `TrajectoryEvidence` (road support map,
  gate crossings, route counts, unmatched track ends → new gate candidates); `add_track` raises
  `NotImplementedError` until detection + tracking exist. Fusion rules defined and tested now:
  `fuse_road_confidence` (Beta-style, absence of vehicles is not negative evidence), `route_posterior`
  (Dirichlet mean, off-topology mass kept), `gate_entry_probability`.
- Controller: new decisions `image_kinematic_fallback`, `topology_soft_prior`, `trajectory_topology_refinement`
  (OFF with reason), gate monitoring lists kind + reliability.

### Measured results (same run settings as Phase 2)
| | curved (AMAT) | intersection |
|---|---|---|
| gates (before → after) | 2 → 2 (unchanged) | 11 → 8 |
| gate kinds | 1 image_exit (0.96), 1 far_field_vanishing (0.77) | 2 image_exit (0.93, 0.94), 6 uncertain_endpoint (0.27–0.29) |
| artificial stubs dropped | 0 | 1 (+1 isolated border fragment) |
| junction arms | – | 8 |
| routes (via junction) | 2 (0) | 56 (56) |
| zone coverage of road-ish area: Frenet / junction / fallback | 0.65 / 0 / 0.35 | 0.09 / 0.65 / 0.26 |
| reliability step | 0.006 s | 0.020 s |
| total per video | 5.2 s | 6.5 s |

Curved-road geometry is identical to Phase 2 (same branch, same gates, same scene class). Phase 1 still
reproduces 0.3503. Tests: `tests/test_phase2.py` 13/13 pass.

### Remaining limitations
- G2/G3 (intersection, bottom-right, 72 px apart) are probably the same ragged arm but are not merged: the
  segment between them leaves the road mask. Both are low reliability (0.28), so they only weakly shape priors.
- The single intersection junction cluster covers most of the plaza (radius ≈ 300 px), so 65 % of its road-ish
  area uses multi-route prediction; the "8 arms" include 6 uncertain truncated arms.
- On the curved road the Frenet corridor follows local width at the centerline, so the wide near-field
  bottom-left (35 % of road-ish area) uses the image-space fallback.
- Thresholds (dedup factor 1.0, stub 1.0 width, unknown 15 %) were chosen by inspecting these two videos and
  the synthetic cases; they are not validated on other scenes.
- Trajectory evidence is interface-only by design.

## Phase 3 — Adaptive vehicle detection ✅ (2026-12-15)

Run order:
```
.venv/bin/python scripts/phase3_benchmark.py data/AMAT_input10.mp4 data/TAAT_intersection_10fps.mp4
.venv/bin/python scripts/phase3_verify.py review --sources outputs/phase3/benchmark/detections.json outputs/phase3/*/detections_*.json
.venv/bin/python scripts/phase3_verify.py score
.venv/bin/python scripts/phase3_detect.py data/AMAT_input10.mp4 data/TAAT_intersection_10fps.mp4
.venv/bin/python scripts/phase3_report.py
```
Tests: `tests/test_phase3.py` 6/6, `tests/test_phase2.py` 13/13. Phase 1/2 outputs re-verified identical after
installing ultralytics/torchvision (mask IoU 1.0, same topology).

### Environment notes
- ultralytics 8.4.239 (AGPL-3.0), torchvision 0.29.2 pulled in. GitHub release downloads timed out from this machine;
  YOLO11n/s weights were taken from the official `Ultralytics/YOLO11` Hugging Face repo into `models/`.
- RT-DETR-R18 = `PekingU/rtdetr_r18vd` (transformers, COCO). Initial run failed on a negative-stride numpy array
  (BGR→RGB view); fixed with a contiguous copy. All three run on MPS.

### 1–2. Benchmark and manual verification
Same 10 frames (5 per video), MPS, warm-up excluded. Manual sample: 6 crops (2 curved-road, 4 intersection),
**55 two-wheelers** labelled by visual inspection of zoomed crops (`data/verification/phase3_labels.json`; pooled
clusters from every run, each cluster labelled tp/fp, plus vehicles no run found). Missed counts in dense aerial
crops are uncertain by about ±2. Score threshold 0.25.

| run | ms/frame | recall curved (12) | recall intersection (43) | precision |
|---|---|---|---|---|
| YOLO11n @640 | 12.7 | 6 | 0 | 1.00 |
| YOLO11s @640 | 17.5 | 8 | 0 | 1.00 |
| RT-DETR-R18 @640 | 61.1 | 11 | 3 | 1.00 |
| YOLO11n @1280 | 21.8 | 8 | 0 | 1.00 |
| YOLO11s @1280 | 40.8 | 8 | 4 | 1.00 |
| YOLO11n full + 3×3 tiles | 94.1 | 9 | 9 | 1.00 |
| YOLO11s full + 3×3 tiles | 181.7 | 11 | 13 | 1.00 |
| RT-DETR-R18 full + 3×3 tiles | 560.3 | 11 | 30 | 0.89 |

**Selection: RT-DETR-R18.** Full-frame it has the best recall on the curved road (11/12 vs 8/12); with zoom it finds
30/43 aerial two-wheelers vs 13/43 for YOLO11s, i.e. it is the only detector that recovers most tiny vehicles.
Cost: ~3.4× YOLO11s per inference; acceptable for offline 10 FPS video, and the adaptive planner limits tile count.
YOLO11s remains the documented speed fallback (`--detector yolo11s`). Batching tiles gave no per-tile speedup on MPS.

### 3–5. Topology-aware adaptive detection (`taat/adaptive.py`, `scripts/phase3_detect.py`)
- Full-frame detection always runs (640 input).
- Size model: target box height vs. bottom row, `h = a·y + b`, fitted robustly to target boxes observed on 8
  calibration frames (full frame + uniform 3×3 probe tiles). Curved: a = 0.94, b = −323 (n = 29, perspective);
  intersection: a = 0.02, b = 10.2 (n = 182, near-uniform ~10–25 px).
- Weight map = Phase 2 soft road prior (topology reliability: unknown 0.5, off-road 0.05 — nothing excluded) ×
  zoom need (expected height at full-frame scale < 24 px → 1, fading to 0 at 48 px) + 0.5 × density of observed
  small target boxes.
- Static tiles: greedy coverage; each tile's side (640/480/320) comes from the expected height at its centre row so
  that targets reach ~32 px at the detector; context margin ≤ 15 % of side; stop at 85 % weight coverage, 8 tiles or
  < 2 % gain. Dynamic tiles (≤ 2/frame) around small full-frame target detections not covered by static tiles.
  Drifting camera: tiles are planned in the Phase 2 reference frame and mapped per frame with ORB homographies.
- Merge: tile detections cut by inner tile edges are dropped; then class-aware suppression (same class only; IoU ≥ 0.5
  or containment IoA ≥ 0.8). Detections outside the road mask are kept.
- Targets: bicycle, motorcycle. Context (kept for future occlusion handling): person, car, bus, truck.
- **Small vehicle** = equivalent side √(w·h) < 32 px in source pixels (tiny < 16 ≤ small < 32 ≤ medium < 96 ≤ large),
  `DETECTION_CONFIG["size_tiers_px"]`. Stationary detections are kept; moving/stationary is a tracker decision.
- Cache (`outputs/phase3/<video>/detections_{full,adaptive}.json`): every frame, score ≥ 0.05, columns
  x1,y1,x2,y2,score,coco_class,source (0 = full frame, k = tile k), tiles used, and `H_to_ref` per frame when the camera
  moves.

### 6. Full-frame only vs adaptive (RT-DETR-R18, all frames)
| | curved (300 fr) | intersection (220 fr) |
|---|---|---|
| tiles per frame (static + dynamic) | 2.04 (2 static, zoom 0.86× native) | 8.19 (8 static, zoom ~1.8× native) |
| full-only ms/frame (FPS) | 62.0 (16.1) | 69.9 (14.3) |
| adaptive ms/frame (FPS) | 184.2 (5.4) | 645.3 (1.55) |
| adaptive breakdown full / motion / tiles / merge | 62.0 / 0 / 121.3 / 0.9 | 69.9 / 25.6 / 542.7 / 7.1 |
| overhead | 2.97× | 9.23× |
| sample recall full → adaptive | 11/12 → 11/12 | **3/43 → 30/43** |
| sample precision full → adaptive | 1.00 → 0.92 | 1.00 → 0.97 |

Adaptive equals the uniform 3×3 probe in recall on both scenes, at ~1/3 of its tile count on the curved road
(2 vs 9 tiles); on the intersection small vehicles are everywhere, so the planner covers almost the whole plaza
and costs about the same as uniform tiling.
Containment merge check: 65/1511 (curved) and 92/437 (intersection) full-frame target boxes have no IoU ≥ 0.5
same-class match in the adaptive output; all of them are inside a higher-scoring same-class tile box. The two
inspected examples were a loose full-frame box replaced by a tighter tile box on the same vehicle (correct merge).

### Limitations
- Manual sample is small (55 vehicles, 4 frames) and labelled by one annotator; the curved-road sample (12) cannot
  show an adaptive gain or loss. Missed counts ±2 in dense crops. Precision and recall are at score ≥ 0.25 only.
- Intersection adaptive throughput is 1.55 FPS (offline only). RT-DETR cost dominates; no per-tile batching gain on MPS.
- Curved-road tiles are square 640 crops spanning the full height (thin far-field band), so ~half of each tile is
  near-field road that did not need zoom; zoom is 0.86× native there (≈1.7× the full-frame scale).
- The size model is a single linear fit per video; the curved-road fit covers y ≈ 340–570 only.
- Remaining misses at the intersection include riders inside tiles (e.g. frame 110 around (490, 255)); dense queues
  with overlapping two-wheelers are still under-detected. Auto-rickshaws are sometimes labelled motorcycle (fp).
- Containment suppression could merge two genuinely overlapping same-class vehicles; only two cases were inspected.
- Tiles are static per video (plus ≤ 2 dynamic); no temporal feedback from tracks yet (Phase 4+).

## Phase 4 — Core TAAT custom tracker ✅ (2026-12-16)

Run order (cached Phase 3 adaptive detections, no detector inference):
```
.venv/bin/python scripts/phase4_track.py data/AMAT_input10.mp4 data/TAAT_intersection_10fps.mp4   # TAAT + no_topology
.venv/bin/python scripts/phase4_variants.py      # component ablation, scored against ground truth
.venv/bin/python scripts/phase4_verify.py build  # filmstrips;  ... score_gt  (ground-truth scoring)
.venv/bin/python scripts/phase4_ablation.py      # ablation_report.md (+ motion-prediction diagnostic)
```
Tests: `tests/test_phase4.py` 13/13, `tests/test_phase3.py` 6/6, `tests/test_phase2.py` 13/13.

### Implementation (no Kalman filter, no SORT/DeepSORT/ByteTrack/Norfair, no built-in tracking API)
- `taat/motion.py` — least-squares polynomial fits over the last 8 observations (quadratic with clipped
  acceleration from 5 observations). Mode by topology at the track position: `linear` / `curvature_aware`
  (Frenet in road widths `s_w` and normalised lateral `d_norm`, displacement applied to the observed position),
  `multi_route` (≤ 3 route hypotheses filtered by continuity |d_norm| ≤ 1.5, heading cos ≥ 0.5, reliability and
  route prior) and `image_kinematic`. The image-space hypothesis is always included, so incomplete topology never
  blocks a match. Sigma grows with horizon, speed, fit residual and missed frames.
- `taat/association.py` — normalised costs in [0, 1]: position (vs. uncertainty gate), IoU mismatch, scale,
  motion direction, appearance (HSV histogram, Bhattacharyya), topology consistency (lateral offset / branch), soft
  class term. Weights adapt per pair: appearance ×0.2 below 16 px and ×0.5 below 32 px, topology × reliability,
  IoU ×0.5 / position ×1.2 after misses, appearance and direction ×1.5 when several candidates are in the gate,
  direction ×1.3 in junctions, direction off for slow tracks. The only hard constraint is the uncertainty gate.
  SciPy `linear_sum_assignment` is used only as the solver. Two stages: all tracks vs. score ≥ 0.30; established
  tracks vs. 0.12–0.30 (stricter cost) — low-confidence boxes never create tracks.
- `taat/tracker.py` — states tentative / confirmed / stopped / occluded / lost / terminated. Birth from unmatched
  confident boxes not overlapping a live or just-missed track; confirmation 3-of-5 frames + summed score ≥ 0.9.
  Movement = max displacement ≥ 0.6 box heights and ≥ 3·√2·σ_loc (σ_loc = 0.05 h ⊕ 1.5 px registration noise when
  the camera moves); never-moved tracks stay hidden (parked). Stopped = moved, speed < 0.02 h/frame for 3 obs.
  Class evidence: decayed (0.97) sum of score × resolution weight; cross-class duplicate boxes fused (IoU ≥ 0.7) into
  one detection with a class distribution; identity never depends on class. Visible output = confirmed/stopped,
  moved, aggregated P(two-wheeler) ≥ 0.45 at the end (online flag also stored). Death: 5 missed frames unexplained,
  15 when the predicted box is covered by another vehicle, 30 for bus/truck cover or a queue (≥ 2 stopped tracks
  within 3 h); termination also when σ > 3 h (no ghost re-association), on leaving the image, or on a verified
  outward crossing of a confirmed exit gate (moved, outward speed ≥ 0.05 h/frame, last seen at the line). Uncertain
  endpoints never terminate a track.
- Camera motion: detections mapped with the cached per-frame `H_to_ref`; all motion in the Phase 2 reference frame.
- Topology evidence: `evidence_trajectories()` exports visible tracks with ≥ 10 observations and gaps ≤ 5 frames;
  `TrajectoryEvidence.queue_tracks()` validates and stores them (27 curved, 98 intersection). No learning yet.

### Results (measured; see `outputs/phase4/ablation_report.md`)
Ground truth: 12 two-wheelers (6 per video) sampled from detections independently of the trackers, 100 in-view
thumbnails; IDs read by eye and frozen as boxes (`data/verification/phase4_gt_boxes.json`).

| variant | coverage | fragments | ID switches | duplicate boxes |
|---|---|---|---|---|
| TAAT (all topology on) | 89/100 | 3 | 2 | 5 |
| no topology motion (Frenet / routes off) | 89/100 | 1 | 1 | 0 |
| no topology cost | 89/100 | 2 | 2 | 0 |
| no exit gates | 89/100 | 3 | 2 | 0 |
| topology off (`no_topology`) | 89/100 | 0 | 0 | 0 |

Motion-prediction diagnostic (TAAT visible tracks, error / box height, detections as reference):
road-model hypotheses were worse than image-space least squares — curved road k=1 median 0.129 vs 0.062,
k=5 0.484 vs 0.338; intersection Frenet k=1 0.160 vs 0.139, route hypotheses k=1 0.476 vs 0.151.

Diagnostics (no ground truth): visible tracks curved 31 (TAAT) / 28 (no_topology), mean length 42.4 / 43.6 frames;
intersection 107 / 100, mean length 77.4 / 73.9. Tracking-only time (incl. appearance descriptors, excl. decoding
and drawing): curved 9.6 ms (104 FPS) / 6.9 ms (145 FPS); intersection 104.6 ms (9.6 FPS) / 55.0 ms (18.2 FPS).

**Finding:** on these two videos the topology-driven motion components did not improve tracking. Coverage was
identical; identity errors were lowest with topology off, and the Frenet/route hypotheses are the main source of
extra fragments, switches and duplicate boxes. The sample is small (12 vehicles), so differences of 1–3 events are
weak evidence, but none of the evidence favours the current topology motion model.

### Development history relevant to the evaluation
Bugs found by inspecting verification samples and fixed before the final scoring: exit check used proximity
instead of a verified crossing; Frenet velocity was differentiated from projected s (vertex clustering → wrong sign);
duplicate births next to just-missed tracks; slow vehicles terminated at the far-field gate. Frenet was then made
perspective-aware (s_w, d_norm, anchored displacement) and turned into an additional hypothesis after the diagnostic
showed it was worse than image space. Because these revisions followed inspection of the same samples, the ground
truth is not fully held out.

### Remaining classification errors (observed)
- Curved road: in earlier renders auto-rickshaws were shown as visible two-wheelers (approaching autos labelled
  motorcycle at distance). In the final run small visible boxes still appear at/next to autos (e.g. IDs 75 and 85
  around f168–176); whether they are on a rider or the auto was not verified.
- A moving aerial motorcycle (sample taat_30_7) was tracked for 49 observations in both runs but hidden: aggregated
  class car 0.40 / truck 0.21 / motorcycle 0.39 (tiny aerial vehicles are often labelled car by RT-DETR).
- Hidden "moved, non-target" tracks: 64 (curved) and 136 (intersection) in TAAT — not verified individually.

### Limitations
- Small ground truth (12 vehicles, 4-frame thumbnails; brief switches between thumbnails are not seen).
- Offline visibility uses the final aggregated class, so a track that switches onto a non-target vehicle can hide
  its correct part (observed once before the Frenet fix).
- Intersection tracking is ~10 FPS (TAAT): appearance descriptors for ~400 boxes/frame and route projections.
- Thresholds were set on these videos; no separate validation video.

## Phase 4.1 — Adaptive controller correction ✅ (2026-12-16)

Run: `.venv/bin/python scripts/phase4_1_run.py track|utility|score|report` → `outputs/phase4_1/` (Phase 4 outputs in
`outputs/phase4/` untouched; `scripts/phase4_track.py` now defaults to `outputs/phase4_1`).
Tests: `tests/test_phase4.py` 15/15, `tests/test_phase3.py` 6/6, `tests/test_phase2.py` 13/13.

### Changes (no new dependencies, detector / segmentation untouched)
- Motion (`taat/motion.py`): image-space constant velocity is the default. Acceleration / turning (quadratic fit) only
  when the last 6 observations are consecutive, score ≥ 0.30, and the quadratic residual < 0.6 × the linear residual
  (which must exceed localisation noise). Frenet-branch prediction (forced centreline projection) removed. Route
  hypotheses only in a reliable junction during occlusion or directional ambiguity (≥ 2 plausible routes diverging
  > 30°), anchored on the observed position, weight 0.5 below image-space.
- Association: topology = weak cue (base weight 0.03, was 0.10; same-branch lateral consistency, 0.3 for a branch
  change, never a veto).
- Visibility per observation (`TAATTracker.visible_keys`): track confirmed at some point, moved, and target by the
  class evidence at that time (hysteresis 0.55 / 0.45); frames before the class first settles are backfilled only if
  undecided (P ≥ 0.45); frames after a target → non-target reclassification are hidden. A later class change no longer
  erases earlier valid observations. `tracks.json` gains `visible_frames`; CSV `visible_offline` is per observation.
- Kept unchanged: adaptive detection, camera compensation, contextual occlusion limits, exit gates, stationary filter.

### Advanced-utility rule (fixed before ground-truth scoring; full videos, detections as reference)
| utility | curved k=1 (adv / simple) | curved k=5 | intersection k=1 | intersection k=5 | decision |
|---|---|---|---|---|---|
| acceleration vs constant velocity | 0.092 / 0.442 | 1.049 / 2.163 | 0.261 / 0.121 | 1.338 / 0.283 | kept (better on curved) |
| best route vs image-space | n = 0 | n = 0 | 0.235 / 0.125 | 0.908 / 0.291 | disabled (`topo_motion=False`) |

### Ground truth (same 12 vehicles / 100 thumbnails / scorer as Phase 4)
| run | coverage | fragments | ID switches | duplicate boxes |
|---|---|---|---|---|
| Phase 4 TAAT | 89/100 | 3 | 2 | 5 |
| Phase 4 topology-disabled | 89/100 | 0 | 0 | 0 |
| **Phase 4.1 TAAT (corrected)** | **85/100** | **1** | **1** | **1** |
| Phase 4.1 topology-disabled | 84/100 | 1 | 1 | 0 |

Development of the visibility rule after the first scoring (disclosed): step 1 (pure per-time decision) hid valid
early frames → 84/100; step 2 (backfill all pre-class frames) showed early frames of car tracks as two-wheelers in the
video (seen on frame 120) → 88/100; final rule (backfill undecided frames only) → 85/100. The 3 thumbnails lost
between step 2 and final are amat_220_5 f220–228: track 81 started on a car (f185–205, P(two-wheeler) = 0) and
switched to the rider at ~f211, so its class evidence stays < 0.45 until f233 — an upstream ID switch the sample does
not count. No motion / association parameter was changed after scoring.

### Diagnostics (no ground truth)
| video / run | visible tracks | mean visible length | tracking ms/frame (FPS) |
|---|---|---|---|
| curved Phase 4 TAAT / 4.1 TAAT / 4.1 topology-off | 31 / 35 / 32 | 42.4 / 34.0 / 35.3 | 9.6 (104) / 10.3 (97) / 7.7 (130) |
| intersection Phase 4 TAAT / 4.1 TAAT / 4.1 topology-off | 107 / 94 / 95 | 77.4 / 90.6 / 90.7 | 104.6 (9.6) / 74.5 (13.4) / 64.1 (15.6) |
Evidence trajectories queued: 24 (curved), 68 (intersection). Exact numbers in `outputs/phase4_1/comparison_report.md`.

### Assessment
- vs Phase 4 TAAT: identity errors 10 → 3 (fragments 3 → 1, switches 2 → 1, duplicates 5 → 1); coverage 89 → 85,
  explained by the stricter class-visibility rule (fewer non-target boxes shown).
- vs topology-disabled (both 4.1): coverage 85 vs 84, same fragments / switches, one duplicate box more; TAAT costs
  ~1.3× (curved) / ~1.2× (intersection) tracking time. With route hypotheses off, the remaining topology utilities
  (weak cost term, exit gates) make no measurable difference on this sample.
- The acceleration model is worse than constant velocity on the aerial intersection; kept by the pre-declared rule.

### Limitations / blockers
- 12-vehicle ground truth; differences of 1 event are noise. Visibility rule was revised twice after scoring.
- Remaining errors: one switch (taat_100_9 at f136), one duplicate box (amat_60_1), tiny aerial vehicles still
  misclassified as cars (hidden), car → rider switches hiding early rider frames.
- No new blocker for the assignment deliverables; topology now acts as context (exit gates, occlusion, weak cost).

## Final — frozen Phase 4.1, evaluation and submission ✅ (2026-12-16)

No tracking feature or algorithm parameter changed. Fixes: detector device now automatic (MPS, else CPU; before, a
CPU-only machine would crash — assignment requires MPS or CPU).

### Entry point
`python run_taat.py --input <video> --output <dir>` — scene analysis → calibration + tile plan → per-frame
(decode, camera compensation, full + tile detection, merge, tracking) → annotation. Submitted runs: `outputs/final/`.

### End-to-end throughput (Apple M3, MPS)
| | curved (300 fr) | intersection (220 fr) |
|---|---|---|
| initialisation (separate) | 3.98 s | 3.17 s |
| scene analysis / calibration + planning | 5.12 s / 5.25 s | 6.30 s / 6.12 s |
| per-frame pass | 57.94 s (5.18 FPS) | 140.1 s (1.57 FPS) |
| per frame ms: decode / camera / det. full / det. tiles / merge / track | 0.3 / 0 / 61.9 / 119.6 / 0.9 / 10.5 | 0.4 / 27.9 / 65.4 / 451.2 / 6.5 / 85.4 |
| annotation pass | 4.30 s | 3.77 s |
| end-to-end FPS excl. / incl. initialisation | 4.13 / 3.92 | 1.41 / 1.38 |

### Reproducibility finding
Entry-point detections and scene analysis are identical to the Phase 3 / Phase 2 outputs, but tracking differs from the
Phase 4.1 run (curved 31 vs 35 visible tracks, intersection 101 vs 94): the Phase 3 cache stores scores rounded to 0.01
(198 scores exactly 0.30, 1578 exactly 0.12 = the confidence thresholds). Tracking the rounded cache reproduces Phase 4.1
exactly (tracker is deterministic). Final evaluation therefore uses the entry-point output.

### Evaluation
| sample | status | coverage | fragments | ID switches | duplicate boxes |
|---|---|---|---|---|---|
| development (12 vehicles, used during development) | not independent | 86/100 | 2 | 2 | 0 |
| held-out (13 vehicles, unseen windows, read once) | independent | 69/75 = 0.92 | 1 | 0 | 0 |
Held-out: `scripts/final_holdout.py`, labels `data/verification/final_holdout_labels.json`, filmstrips
`outputs/final/evaluation/holdout/`. Bias: samples are confident detections (score ≥ 0.4); thumbnails where the vehicle
could not be identified (dense crowd, left viewport) are excluded (-1).

### Integrity checks (`outputs/final/evaluation/integrity_checks.json`)
- IDs unique, never reused (both videos). Annotated videos: H.264 1280×720, 10 FPS, 300 / 220 frames, boxes + IDs.
- Stationary exclusion: 3 (curved) / 27 (intersection) confirmed never-moving tracks hidden. Visible tracks with < 1 box
  height displacement while visible: 1 / 9 — inspected four intersection cases: three queued vehicles that moved earlier
  (14–33 box heights), one probable parked bike shown (track 207, total displacement 1.9 h: jitter counted as movement).
- Jumps > 1 box height per frame between visible observations: 16 (curved), 189 (intersection) — diagnostic of switches
  and box flicker on tiny aerial boxes.

### Assignment compliance
| requirement | status |
|---|---|
| custom association, motion prediction, track lifecycle | yes — `taat/association.py`, `taat/motion.py`, `taat/tracker.py` |
| no ByteTrack / SORT / DeepSORT / Norfair / equivalents | yes — none installed or imported; no `model.track`; SciPy only as Hungarian solver |
| no Kalman filter | yes — least-squares fits |
| pretrained detection / segmentation, no training | yes — RT-DETR-R18 (COCO), SegFormer-B0 (Cityscapes) |
| local Apple Silicon MPS or CPU | yes — automatic device |
| measured performance, no fabrication | yes — all numbers from JSON reports / manual labels in repo |
| topology first, adaptive strategy | yes (detection tiling, occlusion, exit gates); topology motion removed after negative ablation |
| left-hand traffic as configurable soft prior | partial — configurable + tested interface, not used by the final tracker |
| incremental traffic learning | future work — trajectories queued, no learning |
| annotated output with persistent IDs | yes |
Licences: Ultralytics (AGPL-3.0) only in the benchmark script, not in `run_taat.py`.

### Remaining blockers
None for running or submitting. Known limitations are in README "Failure modes".

### Submission audit fixes (2026-12-16, documentation / packaging only — no code or parameter change)
- README: label provenance stated (all labels by visual inspection by the AI assistant that built the system; held-out
  sample independent in time, not in annotator); "hand-checked" → "visually verified"; licence section (SegFormer
  NVIDIA licence "other", RT-DETR Apache-2.0, Ultralytics AGPL-3.0 benchmark-only); input-video placement; ffmpeg for
  Linux; three explicit test commands; Phase 4 numbers flagged as from a superseded code version; failure modes for
  camera-alignment errors and missing ffmpeg.
- Requirements: Ultralytics moved to `requirements-benchmark.txt`; `torchvision` added to `requirements.txt` (RT-DETR
  preprocessing backend used for every measured result; previously only pulled in by Ultralytics).
- `.gitignore` added (excludes .venv, model weights, input videos, bulky intermediate phase media / caches).

### GitHub preparation (2026-12-16, documentation / packaging only)
- README rewritten in the author's voice (same verified metrics, disclosures, setup, limitations, licences).
- Module docstrings trimmed in `taat/motion.py`, `taat/tracker.py`, `taat/association.py`, `taat/adaptive.py`,
  `run_taat.py`; syntax trees of all 34 Python files (docstrings stripped) are identical before/after; tests 34/34 pass.
- SegFormer licence verified from the official file (NVlabs/SegFormer LICENSE, "NVIDIA Source Code License for
  SegFormer"): non-commercial use only (research or evaluation); redistribution requires the full licence and notices;
  the text does not mention trained weights explicitly. Weights are downloaded at run time, never redistributed.
- Video redistribution rights could not be confirmed (no licence or source metadata in the files), so input videos and
  everything showing their frames (annotated videos, stills, verification crops/filmstrips) are excluded from git and
  kept locally only.
- Local git repository initialised (`main`), files staged, nothing committed or pushed. CLAUDE.md excluded.
