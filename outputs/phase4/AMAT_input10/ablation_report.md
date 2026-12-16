# TAAT Phase 4 — ablation: topology-aware vs topology-disabled tracker

Both runs use the same cached RT-DETR-R18 adaptive detections, the same association, lifecycle and class
aggregation code; `no_topology` only removes the Phase 2 topology (image-space motion for every track, no
topology cost, no route hypotheses, no exit gates — image-border exits only).

## 1. Ground-truth sample (manual trajectory verification)

12 two-wheelers (6 per video) picked from cached detections (score >= 0.4, farthest-point sampling), independent
of tracker output; 10 thumbnails every 4 frames each (100 in view). The vehicle's ID was read by eye from
filmstrips (`data/verification/phase4_labels.json`) and frozen as ground-truth boxes
(`data/verification/phase4_gt_boxes.json`); every run is then scored against the same boxes (IoU >= 0.3,
sticky ID). Switch = the vehicle receives an ID whose track was on a different box at the previous thumbnail.
Duplicate box = a second visible track on the same vehicle. Small sample; the tracker was revised after
inspecting earlier renders of these samples, so it is not fully held out.

| run | coverage | fragments | ID switches | duplicate boxes |
|---|---|---|---|---|
| taat | 89/100 = 0.89 | 3 | 2 | 5 |
| no_topology | 89/100 = 0.89 | 0 | 0 | 0 |

Component ablation (same ground truth; `all_on` = TAAT, `topology_off` = no_topology):

| variant | coverage | fragments | ID switches | duplicate boxes |
|---|---|---|---|---|
| all_on | 89/100 | 3 | 2 | 5 |
| no_topo_motion | 89/100 | 1 | 1 | 0 |
| no_topo_cost | 89/100 | 2 | 2 | 0 |
| no_exit_gates | 89/100 | 3 | 2 | 0 |
| exit_gates_only | 89/100 | 1 | 1 | 0 |
| topology_off | 89/100 | 0 | 0 | 0 |

Per sample (ID read on the vehicle per thumbnail; 0 = no visible box, -1 = out of view / not verifiable):

| sample | taat | no_topology |
|---|---|---|
| amat_60_0 | [34, 34, -1, -1, -1, -1, -1, -1, -1, -1] | [11, 11, -1, -1, -1, -1, -1, -1, -1, -1] |
| amat_60_1 | [9, 9, 9, 38, 38, 38, 38, 38, 38, 38] | [9, 9, 9, 9, 9, 9, 9, 9, 9, 9] |
| amat_140_2 | [50, 50, 50, 50, 50, 50, 50, 50, 50, 50] | [50, 50, 50, 50, 50, 50, 50, 50, 50, 50] |
| amat_140_3 | [38, 38, 38, 38, 38, 38, 38, 38, 38, -1] | [9, 9, 9, 9, 9, 9, 9, 9, 9, -1] |
| amat_220_4 | [102, 102, -1, -1, -1, -1, -1, -1, -1, -1] | [102, 102, -1, -1, -1, -1, -1, -1, -1, -1] |
| amat_220_5 | [110, 110, 110, 110, 110, 110, 110, 110, 110, 110] | [108, 108, 108, 108, 108, 108, 108, 108, 108, 108] |
| taat_30_6 | [82, 82, 82, 82, 82, 82, 82, 82, 82, 82] | [82, 82, 82, 82, 82, 82, 82, 82, 82, 82] |
| taat_30_7 | [0, 0, 0, 0, 0, 0, 0, 0, 0, 0] | [0, 0, 0, 0, 0, 0, 0, 0, 0, 0] |
| taat_100_8 | [192, 192, 192, 192, 192, 192, 192, 192, 192, 179] | [211, 211, 211, 211, 211, 211, 211, 211, 211, 211] |
| taat_100_9 | [94, 94, 94, 94, 94, 94, 94, 94, 277, 277] | [235, 235, 235, 235, 235, 235, 235, 235, 235, 235] |
| taat_170_10 | [255, 255, 255, 255, 255, 255, 255, 255, 255, 255] | [292, 292, 292, 292, 292, 292, 292, 292, 292, 292] |
| taat_170_11 | [281, 281, 281, 281, 281, 0, 281, -1, -1, -1] | [294, 294, 294, 294, 294, 0, 294, -1, -1, -1] |

## 2. Diagnostics on full videos (no ground truth)

### AMAT_input10 (300 frames)

| metric | taat | no_topology |
|---|---|---|
| visible target tracks | 31 | 28 |
| visible track length (frames) | 42.4 (median 33.0) | 43.6 (median 33.5) |
| mid-scene starts / ends (proxy) | 28 / 5 | 25 / 5 |
| tracks created | 133 | 134 |
| confirmed, never moved (hidden) | 7 | 6 |
| moved, non-target class (hidden) | 64 | 67 |
| end reasons (visible) | {'exit_gate': 7, 'left_view': 19, 'missed>5': 3, 'uncertainty_exhausted': 2} | {'left_view': 23, 'uncertainty_exhausted': 2, 'missed>5': 2, 'video_end': 1} |
| winning motion hypothesis on matches | {'curvature_aware': 712, 'image_kinematic': 3212} | {'image_kinematic': 3994} |
| tracking ms/frame (mean) | 9.59 | 6.92 |
| tracking-only FPS | 104.3 | 144.5 |

### TAAT_intersection_10fps (220 frames)

| metric | taat | no_topology |
|---|---|---|
| visible target tracks | 107 | 100 |
| visible track length (frames) | 77.4 (median 64.0) | 73.9 (median 63.0) |
| mid-scene starts / ends (proxy) | 79 / 24 | 79 / 20 |
| tracks created | 392 | 398 |
| confirmed, never moved (hidden) | 31 | 32 |
| moved, non-target class (hidden) | 128 | 141 |
| end reasons (visible) | {'video_end': 41, 'exit_gate': 8, 'uncertainty_exhausted': 21, 'left_view': 32, 'missed>5': 5} | {'missed>5': 8, 'left_view': 32, 'uncertainty_exhausted': 15, 'video_end': 45} |
| winning motion hypothesis on matches | {'image_kinematic': 21577, 'curvature_aware': 480, 'multi_route': 140} | {'image_kinematic': 22632} |
| tracking ms/frame (mean) | 104.58 | 54.98 |
| tracking-only FPS | 9.6 | 18.2 |

## 3. Motion-prediction diagnostic (TAAT visible tracks, error in box heights)

Topology = the road-model hypotheses only (Frenet; best route hypothesis in junctions); image = image-space
least-squares extrapolation. Only observations where a topology hypothesis exists. k = frames ahead
(k=5 mimics a 4-frame occlusion). Observed detections stand in for truth (diagnostic, not ground truth).

### AMAT_input10

| k | mode | n | topology median | image median | topology mean | image mean | topology better |
|---|---|---|---|---|---|---|---|
| k=1 | curvature_aware | 797 | 0.129 | 0.062 | 0.313 | 0.183 | 0.353 |
| k=1 | all | 797 | 0.129 | 0.062 | 0.313 | 0.183 | 0.353 |
| k=5 | curvature_aware | 727 | 0.484 | 0.338 | 0.953 | 0.737 | 0.407 |
| k=5 | all | 727 | 0.484 | 0.338 | 0.953 | 0.737 | 0.407 |

### TAAT_intersection_10fps

| k | mode | n | topology median | image median | topology mean | image mean | topology better |
|---|---|---|---|---|---|---|---|
| k=1 | curvature_aware | 694 | 0.16 | 0.139 | 0.479 | 0.386 | 0.444 |
| k=1 | multi_route | 3076 | 0.476 | 0.151 | 1.56 | 0.541 | 0.229 |
| k=1 | all | 3770 | 0.385 | 0.149 | 1.361 | 0.512 | 0.269 |
| k=5 | curvature_aware | 580 | 0.469 | 0.401 | 1.35 | 1.2 | 0.424 |
| k=5 | multi_route | 2919 | 1.315 | 0.522 | 2.812 | 2.001 | 0.319 |
| k=5 | all | 3499 | 1.189 | 0.485 | 2.57 | 1.869 | 0.336 |

