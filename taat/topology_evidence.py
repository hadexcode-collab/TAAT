"""Interfaces for refining topology from vehicle trajectories (motion-derived topology).

The fusion rules are fixed now so later phases plug in evidence without changing the topology format.
Trajectory ingestion is deliberately NOT implemented: it needs vehicle detection + custom tracking first.
All updates are incremental (counts), so they can run online.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class TrajectoryEvidence:
    shape: tuple                                          # (H, W) of the reference frame
    road_support: np.ndarray = None                       # HxW float: vehicle ground-contact observations
    gate_crossings: dict = field(default_factory=dict)    # gate_id -> {"inward": n, "outward": n}
    route_counts: dict = field(default_factory=dict)      # (from_gate, to_gate) -> n
    unmatched_ends: list = field(default_factory=list)    # track start/end xy far from any gate -> new gate candidates
    pending: list = field(default_factory=list)           # validated confirmed trajectories awaiting learning

    def __post_init__(self):
        if self.road_support is None:
            self.road_support = np.zeros(self.shape, np.float32)

    def queue_tracks(self, tracks: list) -> int:
        """Accept reliable confirmed trajectories from the tracker (Phase 4) without learning from them yet.
        Each: {"id", "frames": [...], "xy": [[x, y], ...]} in reference-frame pixels, frames strictly increasing."""
        for t in tracks:
            f, xy = np.asarray(t["frames"]), np.asarray(t["xy"], float)
            if len(f) < 2 or xy.shape != (len(f), 2) or np.any(np.diff(f) <= 0):
                raise ValueError(f"malformed trajectory {t.get('id')}")
            self.pending.append(t)
        return len(self.pending)

    def add_track(self, track: dict, topo: dict) -> None:
        """track: {"id", "frames": [...], "xy": [[x, y], ...]} in reference-frame pixels (bottom-centre of box).
        Will update road_support, gate_crossings, route_counts and unmatched_ends."""
        raise NotImplementedError("incremental traffic learning is not implemented yet (trajectories are queued)")


def fuse_road_confidence(prior: np.ndarray, support: np.ndarray, strength: float = 5.0) -> np.ndarray:
    """Beta-style update: the prior counts as `strength` pseudo-observations, vehicle support as positive
    evidence. Absence of vehicles is NOT negative evidence (quiet roads stay road)."""
    return (prior * strength + support) / (strength + support)


def route_posterior(prior_probs: dict, counts: dict, concentration: float = 10.0) -> dict:
    """Dirichlet mean per source gate: (c * prior + n) / (c + N). Keys (from_gate, to_gate); the special key
    (from_gate, None) holds off-topology mass so unseen manoeuvres keep non-zero probability."""
    out = {}
    for src in {k[0] for k in prior_probs}:
        keys = [k for k in prior_probs if k[0] == src]
        n_tot = sum(counts.get(k, 0) for k in keys)
        for k in keys:
            out[k] = (concentration * prior_probs[k] + counts.get(k, 0)) / (concentration + n_tot)
    return out


def gate_entry_probability(crossings: dict, prior_strength: float = 1.0) -> float:
    """P(gate acts as an entry) from inward/outward crossing counts; 0.5 with no evidence."""
    i, o = crossings.get("inward", 0), crossings.get("outward", 0)
    return (i + prior_strength) / (i + o + 2 * prior_strength)
