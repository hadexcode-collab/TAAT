# TAAT Phase 3 — detector benchmark and adaptive detection

All numbers measured on Apple M3 / MPS. Recall/precision come from the manual sample (55 two-wheelers in 6 crops, `data/verification/phase3_labels.json`); detection counts are not accuracy.

## Detector benchmark (same 10 frames, 5 per video)

| run | ms/frame (mean) | FPS | recall curved | recall intersection | recall all | precision all |
|---|---|---|---|---|---|---|
| yolo11n@640 | 12.7 | 78.7 | 6/12 | 0/43 | 0.109 | 1.0 |
| yolo11s@640 | 17.5 | 57.2 | 8/12 | 0/43 | 0.145 | 1.0 |
| rtdetr_r18@640 | 61.1 | 16.4 | 11/12 | 3/43 | 0.255 | 1.0 |
| yolo11n@1280 | 21.8 | 45.8 | 8/12 | 0/43 | 0.145 | 1.0 |
| yolo11s@1280 | 40.8 | 24.5 | 8/12 | 4/43 | 0.218 | 1.0 |
| yolo11n@tiles3x3 | 94.1 | 10.6 | 9/12 | 9/43 | 0.327 | 1.0 |
| yolo11s@tiles3x3 | 181.7 | 5.5 | 11/12 | 13/43 | 0.436 | 1.0 |
| rtdetr_r18@tiles3x3 | 560.3 | 1.8 | 11/12 | 30/43 | 0.745 | 0.891 |

## Full-frame only vs adaptive (selected detector, whole videos)

| | AMAT_input10 | TAAT_intersection_10fps |
|---|---|---|
| frames | 300 | 220 |
| size model h = a*y_bottom + b | a=0.9415, b=-322.84 (n=29) | a=0.0203, b=10.22 (n=182) |
| static tiles / mean tiles per frame | 2 / 2.04 | 8 / 8.19 |
| tile zoom vs native | 0.86, 0.86 | 1.81, 1.8, 1.83, 1.79, 1.79, 1.85, 1.79, 1.85 |
| small-vehicle weight covered | 0.8593 | 0.8661 |
| full-only ms/frame (FPS) | 62.0 (16.13) | 69.9 (14.31) |
| adaptive ms/frame (FPS) | 184.2 (5.43) | 645.3 (1.55) |
| adaptive breakdown full/motion/tiles/merge ms | 62.0/0.0/121.3/0.9 | 69.9/25.6/542.7/7.1 |
| overhead | 2.97x | 9.23x |
| sample recall/precision full | 11/12 = 0.917 / 1.0 | 3/43 = 0.07 / 1.0 |
| target detections tiny/small/medium/large (full, all frames) | 57/801/495/158 | 3/196/238/0 |
| sample recall/precision adaptive | 11/12 = 0.917 / 0.917 | 30/43 = 0.698 / 0.968 |
| target detections tiny/small/medium/large (adaptive, all frames) | 161/634/406/152 | 1777/6129/917/1 |
