# TAAT Phase 4.1 — adaptive controller correction

Same cached RT-DETR-R18 adaptive detections, same frozen ground truth (12 two-wheelers, 100 in-view thumbnails,
`data/verification/phase4_gt_boxes.json`), same scorer (IoU >= 0.3, sticky ID).

## Ground truth

| run | coverage | fragments | ID switches | duplicate boxes |
|---|---|---|---|---|
| Phase 4 TAAT | 89/100 | 3 | 2 | 5 |
| Phase 4 topology-disabled | 89/100 | 0 | 0 | 0 |
| Phase 4.1 TAAT (corrected) | 85/100 | 1 | 1 | 1 |
| Phase 4.1 topology-disabled | 84/100 | 1 | 1 | 0 |
| 4.1 TAAT, step 1: per-time class visibility (hid early frames) | 84/100 | 1 | 1 | 1 |
| 4.1 TAAT, step 2: + backfill of all pre-class frames (showed cars) | 88/100 | 1 | 1 | 1 |
| 4.1 topology-off, step 2 | 88/100 | 2 | 3 | 0 |

Per sample (ID on the vehicle per thumbnail; 0 = no visible box, -1 = out of view):

| sample | Phase 4 TAAT | Phase 4.1 TAAT | Phase 4.1 topology-off |
|---|---|---|---|
| amat_60_0 | [34, 34, -1, -1, -1, -1, -1, -1, -1, -1] | [31, 31, -1, -1, -1, -1, -1, -1, -1, -1] | [31, 31, -1, -1, -1, -1, -1, -1, -1, -1] |
| amat_60_1 | [9, 9, 9, 38, 38, 38, 38, 38, 38, 38] | [9, 9, 9, 9, 9, 9, 9, 9, 9, 9] | [9, 9, 9, 0, 9, 9, 9, 9, 9, 9] |
| amat_140_2 | [50, 50, 50, 50, 50, 50, 50, 50, 50, 50] | [39, 39, 39, 39, 39, 39, 39, 39, 39, 39] | [44, 44, 44, 44, 44, 44, 44, 44, 44, 44] |
| amat_140_3 | [38, 38, 38, 38, 38, 38, 38, 38, 38, -1] | [9, 9, 9, 9, 9, 9, 9, 9, 9, -1] | [9, 9, 9, 9, 9, 9, 9, 9, 9, -1] |
| amat_220_4 | [102, 102, -1, -1, -1, -1, -1, -1, -1, -1] | [86, 86, -1, -1, -1, -1, -1, -1, -1, -1] | [95, 95, -1, -1, -1, -1, -1, -1, -1, -1] |
| amat_220_5 | [110, 110, 110, 110, 110, 110, 110, 110, 110, 110] | [0, 0, 0, 81, 81, 81, 81, 81, 81, 81] | [0, 0, 0, 90, 90, 90, 90, 90, 90, 90] |
| taat_30_6 | [82, 82, 82, 82, 82, 82, 82, 82, 82, 82] | [82, 82, 82, 82, 82, 82, 82, 82, 82, 82] | [82, 82, 82, 82, 82, 82, 82, 82, 82, 82] |
| taat_30_7 | [0, 0, 0, 0, 0, 0, 0, 0, 0, 0] | [0, 0, 0, 0, 0, 0, 0, 0, 0, 0] | [0, 0, 0, 0, 0, 0, 0, 0, 0, 0] |
| taat_100_8 | [192, 192, 192, 192, 192, 192, 192, 192, 192, 179] | [190, 190, 190, 190, 190, 190, 190, 190, 190, 0] | [191, 191, 191, 191, 191, 191, 191, 191, 191, 0] |
| taat_100_9 | [94, 94, 94, 94, 94, 94, 94, 94, 277, 277] | [213, 213, 213, 213, 213, 213, 213, 213, 213, 249] | [211, 211, 211, 211, 211, 211, 211, 211, 211, 246] |
| taat_170_10 | [255, 255, 255, 255, 255, 255, 255, 255, 255, 255] | [120, 120, 120, 120, 120, 120, 120, 120, 120, 120] | [120, 120, 120, 120, 120, 120, 120, 120, 120, 120] |
| taat_170_11 | [281, 281, 281, 281, 281, 0, 281, -1, -1, -1] | [241, 241, 0, 241, 241, 241, 241, -1, -1, -1] | [238, 238, 0, 238, 238, 238, 238, -1, -1, -1] |

## Full-video diagnostics (no ground truth)

| video | run | visible tracks | mean visible length | tracking ms/frame | FPS | winning hypothesis |
|---|---|---|---|---|---|---|
| AMAT_input10 | Phase 4 taat | 31 | 42.4 | 9.59 | 104.3 | {'curvature_aware': 712, 'image_kinematic': 3212} |
| AMAT_input10 | Phase 4 no_topology | 28 | 43.6 | 6.92 | 144.5 | {'image_kinematic': 3994} |
| AMAT_input10 | Phase 4.1 taat | 35 | 34.0 | 10.34 | 96.7 | {'image_cv': 3833, 'image_accel': 304} |
| AMAT_input10 | Phase 4.1 no_topology | 32 | 35.3 | 7.72 | 129.5 | {'image_cv': 3731, 'image_accel': 301} |
| TAAT_intersection_10fps | Phase 4 taat | 107 | 77.4 | 104.58 | 9.6 | {'image_kinematic': 21577, 'curvature_aware': 480, 'multi_route': 140} |
| TAAT_intersection_10fps | Phase 4 no_topology | 100 | 73.9 | 54.98 | 18.2 | {'image_kinematic': 22632} |
| TAAT_intersection_10fps | Phase 4.1 taat | 94 | 90.6 | 74.47 | 13.4 | {'image_cv': 23323, 'image_accel': 427} |
| TAAT_intersection_10fps | Phase 4.1 no_topology | 95 | 90.7 | 64.05 | 15.6 | {'image_cv': 23358, 'image_accel': 426} |

## Advanced-utility check (decides defaults; full videos, detections as reference)

Rule fixed before ground-truth scoring: a utility whose prediction error is not lower than its simpler
alternative in either video is disabled.

| video | k | utility | n | advanced median | simple median | advanced better |
|---|---|---|---|---|---|---|
| AMAT_input10 | k=1 | image_accel_vs_cv | 194 | 0.092 | 0.442 | 0.845 |
| AMAT_input10 | k=1 | best_route_vs_image | 0 | None | None | None |
| AMAT_input10 | k=5 | image_accel_vs_cv | 122 | 1.049 | 2.163 | 0.795 |
| AMAT_input10 | k=5 | best_route_vs_image | 0 | None | None | None |
| TAAT_intersection_10fps | k=1 | image_accel_vs_cv | 254 | 0.261 | 0.121 | 0.244 |
| TAAT_intersection_10fps | k=1 | best_route_vs_image | 1287 | 0.235 | 0.125 | 0.237 |
| TAAT_intersection_10fps | k=5 | image_accel_vs_cv | 248 | 1.338 | 0.283 | 0.052 |
| TAAT_intersection_10fps | k=5 | best_route_vs_image | 3366 | 0.908 | 0.291 | 0.162 |

Outcome: acceleration model kept (better on the curved road; worse on the intersection, reported); route
hypotheses disabled (`topo_motion=False`: worse than image-space wherever they activated).

