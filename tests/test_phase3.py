"""Phase 3 unit tests (no model loading). Run: .venv/bin/python tests/test_phase3.py"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taat.adaptive import (SizeModel, class_aware_nms, drop_cut_boxes, dynamic_tiles, plan_tiles,  # noqa: E402
                           size_tier, tile_side_for, uniform_tiles)
from taat.config import DETECTION_CONFIG as CFG  # noqa: E402

MOTO, CAR = 3, 2


def test_class_aware_nms():
    d = np.array([[10, 10, 50, 50, 0.9, MOTO], [12, 12, 52, 52, 0.8, MOTO],   # duplicate -> suppressed
                  [12, 12, 52, 52, 0.7, CAR],                                  # other class -> kept
                  [15, 15, 35, 35, 0.6, MOTO],                                 # inside first (IoA 1) -> suppressed
                  [100, 100, 140, 140, 0.5, MOTO]], np.float32)
    k = class_aware_nms(d, 0.5, 0.8)
    assert len(k) == 3 and np.allclose(sorted(k[:, 4]), [0.5, 0.7, 0.9]), k
    assert len(class_aware_nms(np.zeros((0, 6), np.float32))) == 0


def test_drop_cut_boxes():
    tile = [100, 100, 300, 300]
    d = np.array([[101, 150, 140, 190, .9, MOTO],    # touches left inner edge -> cut
                  [150, 150, 190, 190, .9, MOTO],    # inside -> kept
                  [200, 200, 250, 250, .9, MOTO]], np.float32)  # inside -> kept
    assert drop_cut_boxes(d, tile, 1280, 720).shape[0] == 2
    # edges on the image border are not cuts
    assert drop_cut_boxes(np.array([[0, 10, 30, 40, .9, MOTO]], np.float32), [0, 0, 200, 200], 1280, 720).shape[0] == 1


def test_size_model_fit():
    rng = np.random.default_rng(0)
    y = rng.uniform(350, 700, 60)
    hgt = 0.5 * y - 150 + rng.normal(0, 2, 60)
    hgt[:5] += 200  # outliers
    boxes = np.c_[np.zeros(60), y - hgt, np.full(60, 20), y]
    m = SizeModel.fit(boxes)
    assert abs(m.coef[0] - 0.5) < 0.05 and abs(m.coef[1] + 150) < 15, m.to_dict()
    assert SizeModel.fit(boxes[:3]) is None, "too few boxes -> caller falls back"
    assert float(SizeModel((0.0, 1.0)).height(100)) == 4.0, "heights are floored"


def test_tile_side_and_planning():
    assert tile_side_for(10, CFG) == min(CFG["tile_sides"]) and tile_side_for(500, CFG) == max(CFG["tile_sides"])
    h, w = 720, 1280
    prior = np.full((h, w), 0.05, np.float32)
    prior[300:420, 600:900] = 0.95                       # small-vehicle road band
    size = SizeModel((0.0, 14.0))                         # tiny everywhere (~14 px)
    tiles, info = plan_tiles(prior, size, np.zeros((0, 2)), CFG)
    assert tiles, info
    t = tiles[0]
    assert t[0] <= 600 and t[1] <= 300 or info["tiles"][0]["core"][0] < 900, tiles
    core = info["tiles"][0]["core"]
    assert core[2] - core[0] == min(CFG["tile_sides"]), "tiny vehicles -> smallest tile (largest zoom)"
    assert info["tiles"][0]["zoom_vs_native"] > 1.0
    # large vehicles everywhere -> nothing needs zoom
    tiles2, _ = plan_tiles(prior, SizeModel((0.0, 200.0)), np.zeros((0, 2)), CFG)
    assert tiles2 == []


def test_dynamic_tiles_skip_covered():
    size = SizeModel((0.0, 14.0))
    full = np.array([[700, 340, 712, 354, 0.6, MOTO], [100, 600, 112, 614, 0.6, MOTO]], np.float32)
    dyn = dynamic_tiles(full, [[600, 300, 900, 420]], size, CFG, 1280, 720)
    assert len(dyn) == 1 and dyn[0][0] <= 106 <= dyn[0][2], dyn


def test_size_tiers_and_uniform_tiles():
    d = np.array([[0, 0, 10, 10, 1, MOTO], [0, 0, 20, 20, 1, MOTO], [0, 0, 50, 50, 1, MOTO], [0, 0, 200, 100, 1, CAR]])
    assert size_tier(d, CFG["size_tiers_px"]).tolist() == [0, 1, 2, 3]
    t = uniform_tiles(1280, 720, 3, 3)
    assert len(t) == 9 and t[0][:2] == [0, 0] and t[-1][2:] == [1280, 720]


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.perf_counter()
            try:
                fn()
                print(f"PASS {name} ({time.perf_counter() - t0:.2f}s)")
            except AssertionError as e:
                failed += 1
                print(f"FAIL {name}: {e}")
    sys.exit(1 if failed else 0)
