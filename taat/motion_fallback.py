"""Image-space kinematic fallback for regions where topology is unreliable or absent.

Not a Kalman filter: a least-squares constant-velocity fit over a short window, with an uncertainty radius
that grows with fit residual, speed and horizon. Positions in image px, one sample per frame.
"""
import numpy as np


def predict_image_kinematic(track_xy, horizon: int, window: int = 5, base_sigma_px: float = 2.0,
                            speed_growth: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Returns (horizon x 2 predicted positions, horizon sigma_px)."""
    p = np.asarray(track_xy, float)[-window:]
    steps = np.arange(1, horizon + 1)
    if len(p) < 2:
        return np.repeat(p[-1:], horizon, 0), base_sigma_px * (1 + steps)  # no motion evidence yet
    t = np.arange(len(p), dtype=float)
    A = np.stack([t, np.ones_like(t)], 1)
    coef, *_ = np.linalg.lstsq(A, p, rcond=None)
    v, last = coef[0], coef[1] + coef[0] * t[-1]
    resid = float(np.sqrt(np.mean(np.sum((A @ coef - p) ** 2, 1))))
    sigma = base_sigma_px + resid + speed_growth * float(np.linalg.norm(v)) * steps
    return last + steps[:, None] * v, sigma
