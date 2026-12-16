"""Road-relative (Frenet-style) coordinates along an image-space centerline polyline.

Units are image pixels (s, d) plus perspective-normalised versions:
  s_w    = integral of ds / w(s)   -> longitudinal position in local road widths
  d_norm = d / (w(s) / 2)          -> -1 .. +1 across the road
These compensate perspective scaling under the assumption of constant physical road width.
They are NOT metres: no calibration is available.
d > 0 is LEFT of the direction of increasing s, as seen from above (image y axis points down).
"""
import numpy as np


class Centerline:
    def __init__(self, pts: np.ndarray, widths: np.ndarray):
        self.p = np.asarray(pts, float)
        self.w = np.asarray(widths, float)
        seg = np.diff(self.p, axis=0)
        self.seglen = np.linalg.norm(seg, axis=1)
        self.t = seg / np.maximum(self.seglen[:, None], 1e-9)
        self.s = np.r_[0.0, np.cumsum(self.seglen)]
        wm = 0.5 * (self.w[1:] + self.w[:-1])
        self.sw = np.r_[0.0, np.cumsum(self.seglen / np.maximum(wm, 1e-6))]

    @property
    def length(self) -> float:
        return float(self.s[-1])

    def _normal(self, j):
        t = self.t[j]
        return np.stack([t[:, 1], -t[:, 0]], 1)

    def to_frenet(self, pts) -> dict:
        P = np.atleast_2d(np.asarray(pts, float))
        a = self.p[:-1]
        tt = np.clip(((P[:, None, :] - a[None]) * self.t[None]).sum(-1), 0, self.seglen[None])
        foot = a[None] + tt[..., None] * self.t[None]
        j = np.linalg.norm(P[:, None] - foot, axis=-1).argmin(1)
        i = np.arange(len(P))
        tj = tt[i, j]
        d = ((P - foot[i, j]) * self._normal(j)).sum(1)
        frac = tj / np.maximum(self.seglen[j], 1e-9)
        w = self.w[j] * (1 - frac) + self.w[j + 1] * frac
        return {"s": self.s[j] + tj, "d": d,
                "s_w": self.sw[j] + frac * (self.sw[j + 1] - self.sw[j]),
                "d_norm": d / np.maximum(w / 2, 1e-6), "width_px": w}

    def to_image(self, s, d) -> np.ndarray:
        s = np.clip(np.atleast_1d(np.asarray(s, float)), 0, self.length)
        j = np.clip(np.searchsorted(self.s, s, "right") - 1, 0, len(self.t) - 1)
        foot = self.p[j] + (s - self.s[j])[:, None] * self.t[j]
        return foot + np.atleast_1d(np.asarray(d, float))[:, None] * self._normal(j)
