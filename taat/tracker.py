"""TAAT tracker: lifecycle, class aggregation and the per-frame update.

States: tentative -> confirmed <-> stopped -> occluded | lost -> recovered or terminated. Geometry is in reference-frame
pixels (camera-compensated). An observation is visible if its track was confirmed, has moved, and was a two-wheeler by
the evidence at that time. Motion: taat.motion; association: taat.association.
"""
from collections import deque

import cv2
import numpy as np

from .adaptive import _iou_matrix
from .appearance import describe
from .association import associate, box_at_foot, iou
from .motion import MotionContext, fit_motion, predict

TENTATIVE, CONFIRMED, STOPPED, OCCLUDED, LOST, TERMINATED = "tentative", "confirmed", "stopped", "occluded", "lost", "terminated"


class Track:
    def __init__(self, tid, frame, det, cfg):
        self.id, self.birth, self.cfg = tid, frame, cfg
        self.t, self.foot, self.boxes_ref, self.boxes_frame, self.scores = [], [], [], [], []
        self.modes, self.hits = [], deque(maxlen=cfg["confirm_window"])
        self.ev = np.zeros(len(cfg["track_classes"]))
        self.score_sum = 0.0
        self.app = None
        self.state, self.missed, self.moved, self.stop_count = TENTATIVE, 0, False, 0
        self.miss_limit, self.miss_reason = cfg["miss_unexplained"], "unexplained"
        self.end_reason, self.visible_online = None, []
        self.target_state, self.ever_confirmed = False, False   # class hysteresis state; confirmed at least once
        self.route_votes = {}
        self.update(frame, det, None)

    # --- properties -------------------------------------------------------------------------------------
    @property
    def h(self):
        return float(np.median([b[3] - b[1] for b in self.boxes_ref[-5:]]))

    @property
    def w(self):
        return float(np.median([b[2] - b[0] for b in self.boxes_ref[-5:]]))

    @property
    def class_probs(self):
        s = self.ev.sum()
        return self.ev / s if s > 0 else np.full(len(self.ev), 1 / len(self.ev))

    @property
    def target_prob(self):
        idx = [self.cfg["track_classes"].index(c) for c in self.cfg["target_classes"]]
        return float(self.class_probs[idx].sum())

    @property
    def active(self):
        return self.state != TERMINATED

    # --- updates ----------------------------------------------------------------------------------------
    def update(self, frame, det, info):
        cfg = self.cfg
        self.t.append(frame)
        self.foot.append(det["foot"])
        self.boxes_ref.append(det["box_ref"])
        self.boxes_frame.append(det["box_frame"])
        self.scores.append(det["score"])
        self.modes.append(info["hyp"].mode if info else "birth")
        if info and info["hyp"].route is not None:
            self.route_votes[info["hyp"].route] = self.route_votes.get(info["hyp"].route, 0) + 1
        side = float(np.sqrt(max(det["box_ref"][2] - det["box_ref"][0], 1) * max(det["box_ref"][3] - det["box_ref"][1], 1)))
        res = float(np.clip(side / cfg["resolution_ref_px"], 0.1, 1.0))  # closer = better resolved = stronger
        self.ev = cfg["class_forget"] * self.ev + det["cls"] * det["score"] * res
        self.score_sum += det["score"]
        if det.get("feat") is not None:
            a = cfg["appearance_alpha"]
            self.app = det["feat"] if self.app is None else ((1 - a) * self.app + a * det["feat"]).astype(np.float32)
        tp = self.target_prob                                   # class decision with the evidence available now
        if not self.target_state and tp >= cfg["target_on"]:
            self.target_state = True
        elif self.target_state and tp < cfg["target_off"]:
            self.target_state = False
        self.hits.append(1)
        self.missed = 0
        self.miss_limit, self.miss_reason = cfg["miss_unexplained"], "unexplained"
        self._movement()
        if self.state == TENTATIVE:
            if sum(self.hits) >= cfg["confirm_hits"] and self.score_sum >= cfg["confirm_score_sum"]:
                self.state = CONFIRMED
                self.ever_confirmed = True
        elif self.state in (CONFIRMED, STOPPED, OCCLUDED, LOST):
            self.state = STOPPED if (self.moved and self.stop_count >= cfg["stop_frames"]) else CONFIRMED

    def _movement(self):
        """Camera-compensated movement relative to vehicle size and localisation uncertainty."""
        cfg = self.cfg
        f = np.asarray(self.foot)
        h = self.h
        loc = np.hypot(cfg["loc_sigma_h"] * h, cfg.get("_reg_sigma_px", 0.0))
        disp = float(np.max(np.linalg.norm(f - f[0], axis=1)))
        if disp >= max(cfg["move_thresh_h"] * h, cfg["move_thresh_sigma"] * loc * np.sqrt(2)):
            self.moved = True
        _, v, _, _ = fit_motion(self.t[-5:], f[-5:], 0.0, 5)
        slow = len(self.t) >= 3 and float(np.linalg.norm(v)) / max(h, 1) < cfg["stop_speed_h"]
        self.stop_count = self.stop_count + 1 if slow else 0

    def mark_missed(self):
        self.missed += 1
        self.hits.append(0)


class TAATTracker:
    def __init__(self, ctx: MotionContext | None, cfg: dict, img_size, moving_camera=False):
        self.ctx = ctx or MotionContext(None)
        self.cfg = {**cfg, "_reg_sigma_px": cfg["reg_sigma_px_moving_camera"] if moving_camera else 0.0}
        self.w, self.h = img_size
        self.tracks, self.next_id = [], 1
        self.records = []           # one row per (track, observed frame)
        self.mode_counts = {}
        self.exit_gates = []
        if self.ctx.enabled and cfg.get("exit_gates", True):
            self.exit_gates = [g for g in self.ctx.topo["gates"] if g.get("confirmed_exit")]

    # --- detections -------------------------------------------------------------------------------------
    def prepare(self, dets_frame, H, image):
        """Filter to tracked classes, fuse cross-class duplicates (class evidence kept), map to reference frame."""
        cfg = self.cfg
        cls_list = cfg["track_classes"]
        d = np.asarray(dets_frame, np.float32).reshape(-1, 7)
        veh = d[np.isin(d[:, 5], cls_list) & (d[:, 4] >= cfg["low_conf"])]
        veh = veh[np.argsort(-veh[:, 4])]
        out, used = [], np.zeros(len(veh), bool)
        ious = _iou_matrix(veh, veh)[0] if len(veh) else np.zeros((0, 0))
        for i in range(len(veh)):
            if used[i]:
                continue
            cls = np.zeros(len(cls_list))
            grp = np.flatnonzero(~used & (ious[i] >= cfg["cross_class_iou"]))
            grp = np.union1d(grp, [i])
            used[grp] = True
            for j in grp:
                k = cls_list.index(int(veh[j, 5]))
                cls[k] = max(cls[k], veh[j, 4])
            box_f = veh[i, :4].astype(float)
            box_r = _box_to_ref(box_f, H)
            out.append({"box_frame": box_f, "box_ref": box_r, "foot": np.array([(box_r[0] + box_r[2]) / 2, box_r[3]]),
                        "score": float(veh[i, 4]), "cls": cls / cls.sum(), "cls_id": int(veh[i, 5]),
                        "feat": describe(image, box_f) if image is not None else None})
        return out

    # --- main loop --------------------------------------------------------------------------------------
    def step(self, frame, dets_frame, H=None, image=None):
        cfg = self.cfg
        dets = self.prepare(dets_frame, H, image)
        high = [d for d in dets if d["score"] >= cfg["high_conf"]]
        low = [d for d in dets if d["score"] < cfg["high_conf"]]
        act = [t for t in self.tracks if t.active]
        hyps = [predict(t, self.ctx, frame, cfg) for t in act]

        # stage A: all live tracks vs confident detections
        mA, unt, und = associate(act, hyps, high, self.ctx, cfg, cfg["max_cost"])
        for i, j, info in mA:
            act[i].update(frame, high[j], info)
            self._count(info)
        # stage B: established tracks may be recovered by low-confidence detections (never births)
        rest = [i for i in unt if act[i].state != TENTATIVE]
        mB, _, _ = associate([act[i] for i in rest], [hyps[i] for i in rest], low, self.ctx, cfg, cfg["max_cost_low"])
        matched = {i for i, _, _ in mA} | {rest[i] for i, _, _ in mB}
        for i, j, info in mB:
            act[rest[i]].update(frame, low[j], info)
            self._count(info)

        occluders = [(d["box_ref"], d["cls_id"]) for d in dets] + \
                    [(t.boxes_ref[-1], cfg["track_classes"][int(np.argmax(t.class_probs))]) for t in act if t.t[-1] == frame]
        for i, t in enumerate(act):
            if i not in matched:
                self._handle_miss(t, hyps[i], occluders, frame)

        # births from unmatched confident detections that do not duplicate a live track: neither a track updated
        # this frame nor the predicted box of an established track that just missed (it may recover next frame)
        missed_boxes = [box_at_foot(min(hyps[i], key=lambda hp: hp.sigma).xy, act[i].w, act[i].h)
                        for i in range(len(act)) if i not in matched and act[i].active and act[i].state != TENTATIVE]
        for j in und:
            d = high[j]
            if any(iou(d["box_ref"], t.boxes_ref[-1]) > 0.5 for t in self.tracks if t.active and t.t[-1] == frame) or \
                    any(iou(d["box_ref"], b) >= 0.3 for b in missed_boxes):
                continue
            self.tracks.append(Track(self.next_id, frame, d, cfg))
            self.next_id += 1

        for t in self.tracks:
            if t.active and t.t[-1] == frame:
                vis = t.state in (CONFIRMED, STOPPED) and t.moved and t.target_state
                t.visible_online.append((frame, vis))
                self.records.append({"id": t.id, "frame": frame, "box_frame": t.boxes_frame[-1].tolist(),
                                     "foot_ref": t.foot[-1].tolist(), "state": t.state, "mode": t.modes[-1],
                                     "score": t.scores[-1], "target_prob": t.target_prob,
                                     "class": cfg["track_classes"][int(np.argmax(t.class_probs))], "visible_online": vis,
                                     "target_flag": t.target_state})

    def _count(self, info):
        m = info["hyp"].mode
        self.mode_counts[m] = self.mode_counts.get(m, 0) + 1

    # --- death policy -----------------------------------------------------------------------------------
    def _handle_miss(self, t, hyps, occluders, frame):
        cfg = self.cfg
        t.mark_missed()
        if t.state == TENTATIVE:
            elapsed = frame - t.birth + 1
            if sum(t.hits) + max(0, cfg["confirm_window"] - elapsed) < cfg["confirm_hits"]:
                self._end(t, "unconfirmed")   # can no longer reach M hits within the first N frames
            return
        hp = min(hyps, key=lambda hp: hp.sigma)
        if self._leaving(t, hp):
            self._end(t, "exit_gate" if self._crossed_exit_gate(t, hp) else "left_view")
            return
        if hp.sigma > cfg["sigma_max_h"] * t.h:
            self._end(t, "uncertainty_exhausted")
            return
        # occlusion evidence (sticky for the current gap: the strongest explanation seen so far wins)
        pbox = box_at_foot(hp.xy, t.w, t.h)
        area = max((pbox[2] - pbox[0]) * (pbox[3] - pbox[1]), 1e-9)
        limit, reason = cfg["miss_unexplained"], "unexplained"
        for box, cls in occluders:
            ioa = max(0.0, min(pbox[2], box[2]) - max(pbox[0], box[0])) * max(0.0, min(pbox[3], box[3]) - max(pbox[1], box[1])) / area
            if ioa >= cfg["occlusion_ioa"]:
                if cls in cfg["heavy_classes"]:
                    limit, reason = cfg["miss_heavy"], "heavy_vehicle"
                    break
                limit, reason = max(limit, cfg["miss_occluded"]), "occluded"
        stopped_near = sum(1 for o in self.tracks if o is not t and o.active and o.state == STOPPED and
                           np.linalg.norm(o.foot[-1] - hp.xy) < cfg["queue_radius_h"] * t.h)
        if stopped_near >= cfg["queue_min_stopped"] and limit < cfg["miss_heavy"]:
            limit, reason = cfg["miss_heavy"], "queue"
        if limit > t.miss_limit:
            t.miss_limit, t.miss_reason = limit, reason
        t.state = OCCLUDED if t.miss_reason != "unexplained" else LOST
        if t.missed > t.miss_limit:
            self._end(t, f"missed>{t.miss_limit} ({t.miss_reason})")

    def _crossed_exit_gate(self, t, hp):
        """Verified outward crossing of a confirmed exit gate (image_exit / far_field_vanishing): the predicted foot
        point lies beyond the gate line, within the gate's extent, moving outward. Uncertain endpoints never qualify."""
        if not t.moved:
            return False
        for g in self.exit_gates:
            c, n = np.asarray(g["center"]), np.asarray(g["inward_dir"])
            tan = np.array([n[1], -n[0]])
            rel, last = hp.xy - c, np.asarray(t.foot[-1]) - c
            if float(rel @ n) < 0 and abs(float(rel @ tan)) <= g["width_px"] / 2 + t.h \
                    and float(hp.vel @ n) < -self.cfg["exit_min_speed_h"] * t.h and float(last @ n) <= t.h:
                return True   # predicted beyond the line, moving outward with real speed, last seen at the line
        return False

    def _leaving(self, t, hp):
        if self._crossed_exit_gate(t, hp):
            return True
        m = self.cfg["border_margin_px"]
        b = box_at_foot(hp.xy, t.w, t.h)
        return b[0] < -0.5 * t.w + m or b[2] > self.w + 0.5 * t.w - m or b[3] > self.h + 0.5 * t.h - m or b[1] < -0.5 * t.h + m

    def _end(self, t, reason):
        t.state, t.end_reason = TERMINATED, reason

    def finish(self):
        for t in self.tracks:
            if t.active:
                t.end_reason = t.end_reason or "video_end"

    # --- outputs ----------------------------------------------------------------------------------------
    def visible_keys(self) -> set:
        """Offline visibility per observation: the track was confirmed at some point, moved (parked vehicles stay
        hidden) and was a two-wheeler at some point. Observations after a target -> non-target reclassification are
        hidden; a later class change never erases earlier valid observations (Phase 4.1)."""
        tracks = {t.id: t for t in self.tracks}
        by_track = {}
        for r in self.records:
            by_track.setdefault(r["id"], []).append(r)
        keys = set()
        for tid, rows in by_track.items():
            t = tracks[tid]
            if not (t.ever_confirmed and t.moved) or not any(r["target_flag"] for r in rows):
                continue
            seen = False
            for r in sorted(rows, key=lambda r: r["frame"]):
                seen |= r["target_flag"]
                # before the class first settles, undecided observations (P >= target_off) are backfilled like
                # confirmation; confidently non-target ones and those after a target -> non-target
                # reclassification stay hidden
                if r["target_flag"] or (not seen and r["target_prob"] >= self.cfg["target_off"]):
                    keys.add((tid, r["frame"]))
        return keys

    def visible_tracks(self):
        ids = {i for i, _ in self.visible_keys()}
        return [t for t in self.tracks if t.id in ids]


def _box_to_ref(box, H):
    if H is None:
        return np.asarray(box, float)
    c = cv2.perspectiveTransform(np.float32([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]]).reshape(-1, 1, 2),
                                 np.asarray(H, np.float64)).reshape(-1, 2)
    return np.array([c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()])


def evidence_trajectories(tracker: TAATTracker, min_obs: int = 10, max_gap: int = 5) -> list:
    """Reliable confirmed trajectories for taat.topology_evidence: visible, >= min_obs observations, no gap > max_gap."""
    out, keys = [], tracker.visible_keys()
    for t in tracker.visible_tracks():
        idx = [i for i, f in enumerate(t.t) if (t.id, f) in keys]
        fr = [int(t.t[i]) for i in idx]
        if len(fr) >= min_obs and np.max(np.diff(fr)) <= max_gap:
            out.append({"id": t.id, "frames": fr, "xy": np.round(np.asarray(t.foot)[idx], 2).tolist()})
    return out
