#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
from typing import Iterator, Optional, Tuple

import numpy as np
import scipy.ndimage as ndi


def iter_tracks_from_ndjson(path: str) -> Iterator[Tuple[int, np.ndarray]]:
    with open(path, "rt") as f:
        for line in f:
            obj = json.loads(line)
            pid = int(obj["particle_id"])
            events = np.asarray(obj["events"])
            yield pid, events[:, :3]


def is_track_touching_edge(
    ev_full: np.ndarray,
    img_width_px: float,
    img_height_px: float,
    edge_margin_px: float = 0.0,
) -> bool:
    x = ev_full[:, 0]
    y = ev_full[:, 1]
    x_max = img_width_px - 1.0 - edge_margin_px
    y_max = img_height_px - 1.0 - edge_margin_px
    return bool(
        np.any(
            (x <= edge_margin_px)
            | (x >= x_max)
            | (y <= edge_margin_px)
            | (y >= y_max)
        )
    )


def fit_track_trajectory_poly(ev_sorted: np.ndarray, deg: int = 2):
    # Fit a smooth trajectory model x(t), y(t) using the track start as time reference.
    ev = np.asarray(ev_sorted, dtype=np.float64)
    if ev.ndim != 2 or ev.shape[1] < 3 or ev.shape[0] < max(6, deg + 2):
        return None

    x = ev[:, 0]
    y = ev[:, 1]
    t_sec = ev[:, 2] * 1e-6

    t_ref_sec = float(t_sec[0])
    tc = t_sec - t_ref_sec
    tc_mean = float(np.mean(tc))
    tc_std = float(np.std(tc))
    if not np.isfinite(tc_std) or tc_std < 1e-12:
        return None

    # Standardize time before polyfit for numerical stability.
    z = (tc - tc_mean) / tc_std
    deg = int(deg)
    n_unique = int(np.unique(z).size)
    if n_unique < deg + 1:
        return None

    try:
        cx = np.polyfit(z, x, deg=deg)
        cy = np.polyfit(z, y, deg=deg)
    except Exception:
        return None

    return t_ref_sec, tc_mean, tc_std, cx, cy


def warp_events_with_model(ev_window: np.ndarray, model) -> np.ndarray:
    evw = np.asarray(ev_window, dtype=np.float64)
    if evw.ndim != 2 or evw.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float64)

    model_t_ref_sec, tc_mean, tc_std, cx, cy = model # polyfit conducted for all events belongs to the track 
    x = evw[:, 0]
    y = evw[:, 1]
    t_sec = evw[:, 2] * 1e-6

    t_ref_sec = float(t_sec[0]) # window start time
    tc = t_sec - model_t_ref_sec
    z = (tc - tc_mean) / tc_std

    x_pred = np.polyval(cx, z)
    y_pred = np.polyval(cy, z)

    tc0 = t_ref_sec - model_t_ref_sec 
    z0 = (tc0 - tc_mean) / tc_std
    x0 = float(np.polyval(cx, z0))
    y0 = float(np.polyval(cy, z0))

    xw = x - (x_pred - x0)
    yw = y - (y_pred - y0)
    return np.column_stack([xw, yw])


def occupancy_area_mask(
    xy: np.ndarray,
    bin_px: float = 1.0,
) -> np.ndarray:
    gx = np.floor(xy[:, 0] / bin_px).astype(int)
    gy = np.floor(xy[:, 1] / bin_px).astype(int)
    cells = np.unique(np.column_stack([gx, gy]), axis=0)

    x_min = cells[:, 0].min()
    x_max = cells[:, 0].max()
    y_min = cells[:, 1].min()
    y_max = cells[:, 1].max()
    mask = np.zeros((y_max - y_min + 1, x_max - x_min + 1), dtype=bool)
    mask[cells[:, 1] - y_min, cells[:, 0] - x_min] = True
    return ndi.binary_fill_holes(mask)


def occupancy_area_occ_min(
    xy: np.ndarray,
    bin_px: float = 1.0,
    shifts=(0.0, 0.25, 0.5, 0.75),
) -> float:
    best_n = None
    for dx in shifts:
        for dy in shifts:
            xy_shift = xy.copy()
            xy_shift[:, 0] += dx * bin_px
            xy_shift[:, 1] += dy * bin_px
            mask = occupancy_area_mask(xy_shift, bin_px=bin_px)
            n_on = mask.sum()
            if best_n is None or n_on < best_n:
                best_n = n_on

    return 0.0 if best_n is None else best_n * bin_px * bin_px


def max_area_for_window(
    ev: np.ndarray,
    model,
    win_us: int,
    step_us: int,
    bin_px: float,
    min_events: int,
) -> Optional[Tuple[float, int, float, int]]:
    # Return the maximum projected area.
    t = ev[:, 2]
    t0, t1 = int(t[0]), int(t[-1])
    if (t1 - t0) < win_us:
        return None

    best = None
    for ts in range(t0, t1 - win_us + 1, step_us):
        te = ts + win_us
        j0 = np.searchsorted(t, ts, side="left")
        j1 = np.searchsorted(t, te, side="right")
        n_ev = j1 - j0
        if n_ev < min_events:
            continue

        xy_warp = warp_events_with_model(ev[j0:j1], model)
        area = occupancy_area_occ_min(xy_warp, bin_px=bin_px)

        if best is None or area > best[0]:
            best = (area, n_ev, n_ev / area, ts)

    return best
