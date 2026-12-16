"""All Phase 2 thresholds. Scene-agnostic: fractions of image size or of local road width, never coordinates."""

DEFAULT_CONFIG = {
    "n_frames": 15,
    "seg_mode": "hires",                 # "default" (512x512 squash) or "hires" (native res, aspect kept)
    # camera stability
    "stability_max_median_disp_frac": 0.005,  # median corner displacement / image diagonal; above -> register frames
    # three-state road vote
    "min_observed_frac": 0.2,            # pixel must be visible (non-vehicle) in >= this fraction of frames
    "road_confirm_ratio": 0.7,
    "nonroad_confirm_ratio": 0.3,
    "unknown_enclosure_ratio": 0.8,      # unknown blob becomes inferred road if its known ring is >= this road
    # boundary (curb) refinement
    "boundary_band_frac": 0.12,          # band width as fraction of min(H, W)
    "appearance_percentile": 99.0,       # interior chroma (Lab a/b) Mahalanobis percentile = outlier threshold
    "semantic_offroad_frac": 0.2,        # sidewalk/terrain/vegetation vote fraction that flags a boundary pixel
    "min_component_frac": 0.002,
    "max_hole_frac": 0.002,              # non-road holes smaller than this are filled (keeps traffic islands)
    # exoskeleton
    "skeleton_scale": 0.25,              # skeleton computed at this scale (topology, not pixel accuracy)
    "pad_frac": 1.0,                     # pad mask with road so the skeleton exits through the image border
    "spur_length_factor": 1.2,           # prune terminal branches shorter than factor * local half-width
    "smooth_sigma_widths": 0.5,          # centerline Gaussian sigma in local road widths
    "resample_step_px": 5.0,
    "junction_merge_factor": 1.0,        # merge junction nodes closer than factor * (r1 + r2)
    "connector_max_widths": 1.5,         # branch shorter than this (in widths) between junctions = connector
    "straight_max_turn_deg": 15.0,
    "straight_max_norm_curv": 0.08,      # p90 |curvature * width|
    "gate_border_margin_px": 3,
    "dedup_width_factor": 1.0,           # terminal tips closer than factor x mean end width (and joined by road) = one exit
    "artificial_spur_widths": 1.0,       # interior stub leaving a junction by less than this many widths = artefact
    # reliability / soft topology
    "vanishing_width_frac": 0.5,         # interior end narrower than this x branch median width = far-field vanishing
    "uncertain_unknown_frac": 0.15,      # unknown share around an interior end that marks a segmentation limit
    "reliable_branch_min": 0.6,          # below: image-space kinematic fallback instead of Frenet
    "off_topology_floor": 0.05,          # route prior mass always reserved for moves not in the topology
    # controller
    "perspective_width_ratio": 2.0,      # p90/p10 road width; above -> perspective-aware detection
    "occupancy_enable_frac": 0.03,       # mean vehicle occupancy of road; above -> occlusion recovery
    "min_width_px_lane_profile": 60,
    "coast_seconds": 1.0,
    "traffic_side": "left",              # Indian left-hand traffic; soft prior only
    "traffic_side_strength": 0.3,        # 0 = off, <1 always; never a hard constraint

}

# Phase 3: detection. Small-vehicle definition: equivalent side sqrt(w*h) of the box in source pixels.
DETECTION_CONFIG = {
    "detector": "rtdetr_r18",            # chosen from the Phase 3 benchmark + manual verification
    "imgsz": 640,                        # detector input for full frame and tiles
    "cache_conf": 0.05,                  # detections cached for the tracker down to this score
    "display_conf": 0.25,                # drawing / reporting threshold
    "size_tiers_px": [16, 32, 96],       # tiny < 16 <= small < 32 <= medium < 96 <= large; "small vehicle" = tiny|small
    "min_eff_px": 24,                    # expected box height at detector input below which a region needs zoom
    "target_eff_px": 32,                 # tile side chosen so expected height reaches ~this at detector input
    "tile_sides": [640, 480, 320],       # candidate square tile sides (source px); last = smallest
    "tile_margin_heights": 1.0,          # tile context margin in expected box heights
    "max_static_tiles": 8,
    "coverage_target": 0.85,             # stop once tiles cover this share of the small-vehicle weight
    "max_dynamic_tiles": 2,
    "min_tile_gain": 0.02,               # stop adding tiles when one adds < 2 % of the total weight
    "density_gain": 0.5,                 # weight of observed small-detection density vs. geometric need
    "density_sigma_px": 40,
    "dynamic_seed_conf": 0.25,
    "nms_iou": 0.5,
    "nms_ioa": 0.8,
    "calib_frames": 8,                   # frames used to fit the size model (full frame + uniform probe tiles)
    "calib_probe_grid": [3, 3],
    "size_model_min_boxes": 8,
}

# Phase 4: TAAT tracker. Distances are reference-frame pixels; sizes are normalised by box height h.
TRACKING_CONFIG = {
    "track_classes": [1, 3, 2, 5, 7],    # bicycle, motorcycle, car, bus, truck (persons = riders -> context only)
    "target_classes": [1, 3],
    "heavy_classes": [5, 7],             # bus, truck: strong occluders
    "high_conf": 0.30,                   # may create tracks / normal association
    "low_conf": 0.12,                    # may only continue existing confirmed tracks
    "cross_class_iou": 0.7,              # fuse same-object boxes of different classes into one detection
    # motion
    "fit_window": 8,                     # observations used for velocity / acceleration fits
    "max_accel_h": 0.05,                 # |acceleration| cap, box heights per frame^2
    "sigma_base_h": 0.15,                # prediction sigma = h*(base + growth*speed_h*k) + resid, k frames ahead
    "sigma_speed_growth": 0.35,
    "sigma_miss_growth_h": 0.12,         # extra sigma per missed frame, in box heights
    "sigma_max_h": 3.0,                  # recovery bound: beyond this sigma a lost track is terminated
    "accel_min_obs": 6,                  # acceleration model needs this many consecutive confident observations ...
    "accel_resid_ratio": 0.6,            # ... and must cut the linear-fit residual below this ratio
    "route_ambiguity_deg": 30.0,         # routes count as ambiguous if their look-ahead directions diverge more
    "route_weight": 0.5,                 # route hypotheses rank below the image-space hypothesis
    "route_max_hypotheses": 3,
    "route_max_dnorm": 1.5,              # continuity: |d_norm| on a route centreline
    "route_min_cos": 0.5,                # heading consistency with route direction
    "reliable_min": 0.6,                 # topology reliability needed for Frenet / route modes
    # association
    "gate_k": 3.0,                       # feasible if distance < gate_k * (sigma + 0.5 * h)
    "max_cost": 0.65,
    "max_cost_low": 0.45,                # stricter for low-confidence recovery
    "weights": {"pos": 0.30, "iou": 0.20, "scale": 0.10, "dir": 0.10, "app": 0.15, "topo": 0.03, "cls": 0.05},
    "tiny_side_px": 16, "small_side_px": 32,   # appearance weight x0.2 / x0.5 below these sizes
    # birth / confirmation
    "confirm_hits": 3, "confirm_window": 5,
    "confirm_score_sum": 0.9,            # summed detection scores before confirmation
    "move_thresh_h": 0.6,                # moved if displacement >= this many box heights ...
    "move_thresh_sigma": 3.0,            # ... and >= this many localisation sigmas
    "loc_sigma_h": 0.05,                 # localisation noise per observation, box heights
    "reg_sigma_px_moving_camera": 1.5,   # extra localisation noise when frames are registered
    "stop_speed_h": 0.02,                # stopped if speed < this (box heights / frame) ...
    "stop_frames": 3,                    # ... for this many observations
    # classification
    "class_forget": 0.97,                # evidence decay per observation (later, closer views weigh more)
    "resolution_ref_px": 64,             # evidence weight = score * clip(side / ref, 0.1, 1)
    "target_on": 0.55, "target_off": 0.45,  # hysteresis on P(two-wheeler) for visibility
    # death
    "miss_unexplained": 5, "miss_occluded": 15, "miss_heavy": 30,
    "occlusion_ioa": 0.3,                # predicted box covered >= this by another vehicle -> occluded
    "queue_radius_h": 3.0, "queue_min_stopped": 2,
    "border_margin_px": 4,
    "exit_min_speed_h": 0.05,            # verified exit needs outward speed >= this (box heights / frame)
    "appearance_alpha": 0.3,
    # topology components (ablation switches; all on = TAAT)
    "topo_motion": False,                # route hypotheses (junction, occlusion / ambiguity only). OFF: the Phase 4.1
                                         # utility check (outputs/phase4_1/utility_check_routes_on.json) found them
                                         # worse than image-space where they activated -> simpler alternative retained
    "topo_cost": True,                   # lateral / branch consistency term in association
    "exit_gates": True,                  # verified exit-gate termination
}
