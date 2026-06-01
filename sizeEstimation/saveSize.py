#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Extract track-level projected areas from tracking NDJSON files.

import argparse
import csv
import os

import numpy as np

import saveSize_core as sc

WIN_US = 1000
DEG = 2
BIN_PX = 1.0
PX_TO_MM = 0.153
EDGE_MARGIN_PX = 0.0
IMG_WIDTH_PX = 1280.0
IMG_HEIGHT_PX = 720.0

OUTPUT_COLUMNS = [
    "pid",
    "particle_t_start_us",
    "particle_t_end_us",
    "particle_duration_us",
    "n_events_track",
    f"area_px2_win{WIN_US}",
    "D_mm",
    f"n_events_window_win{WIN_US}",
    f"rho_ev_per_px2_win{WIN_US}",
    f"best_ts_us_win{WIN_US}",
]


def parse_args():
    ap = argparse.ArgumentParser(description="Extract EVS projected particle area")
    ap.add_argument("-i", "--input", required=True, help="tracks ndjson")
    ap.add_argument("-o", "--output", default=None, help="output CSV path")

    ap.add_argument("--step-us", type=int, default=900)
    ap.add_argument("--min-events", type=int, default=4)
    return ap.parse_args()


def _default_output_path(in_path: str) -> str:
    base = os.path.basename(in_path)
    base = base.removesuffix(".ndjson")
    out_dir = os.path.dirname(os.path.abspath(in_path))
    return os.path.join(out_dir, base + "_size.csv")


def _first_half_by_time(ev_full: np.ndarray) -> np.ndarray:
    t = ev_full[:, 2]
    t_mid = t[0] + 0.5 * (t[-1] - t[0])
    return ev_full[t <= t_mid]


def track_metadata_row(pid: int, ev_full: np.ndarray):
    t_all = ev_full[:, 2]
    pt0 = np.min(t_all)
    pt1 = np.max(t_all)
    return [
        pid,
        f"{pt0:.0f}",
        f"{pt1:.0f}",
        f"{pt1 - pt0:.0f}",
        int(t_all.size),
    ]


def is_entering_track(ev_size: np.ndarray) -> bool:
    return sc.is_track_touching_edge(
        ev_full=ev_size,
        img_width_px=IMG_WIDTH_PX,
        img_height_px=IMG_HEIGHT_PX,
        edge_margin_px=EDGE_MARGIN_PX,
    )


def estimate_track_area(ev_size: np.ndarray, step_us: int, min_events: int):
    model = sc.fit_track_trajectory_poly(ev_size, deg=DEG)
    if model is None:
        return None

    return sc.max_area_for_window(
        ev=ev_size,
        model=model,
        win_us=WIN_US,
        step_us=step_us,
        bin_px=BIN_PX,
        min_events=min_events,
    )


def equivalent_diameter_mm(area_px2: float) -> float:
    area_mm2 = area_px2 * PX_TO_MM * PX_TO_MM
    return np.sqrt(4.0 * area_mm2 / np.pi)


def process_track(pid: int, ev: np.ndarray, step_us: int, min_events: int):
    ev_full = ev[np.argsort(ev[:, 2])]
    ev_size = _first_half_by_time(ev_full)

    if is_entering_track(ev_size):
        return None

    row = track_metadata_row(pid, ev_full)
    res = estimate_track_area(
        ev_size,
        step_us=step_us,
        min_events=min_events,
    )
    if res is None:
        row += ["", "", "", "", ""]
    else:
        area, n_ev, rho, best_ts = res
        d_mm = equivalent_diameter_mm(area)
        row += [f"{area:.6g}", f"{d_mm:.6g}", int(n_ev), f"{rho:.6g}", int(best_ts)]
    return row


def write_size_csv(
    input_path: str,
    output_path: str,
    step_us: int = 900,
    min_events: int = 4,
) -> int:
    n_rows = 0
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(OUTPUT_COLUMNS)

        for pid, ev in sc.iter_tracks_from_ndjson(input_path):
            row = process_track(pid, ev, step_us=step_us, min_events=min_events)
            if row is None:
                continue

            writer.writerow(row)
            n_rows += 1

    return n_rows


def print_summary(output_path: str, n_rows: int):
    print(f"[done] wrote: {output_path} rows={n_rows}")


def main():
    args = parse_args()
    out_csv = args.output if args.output else _default_output_path(args.input)
    n_rows = write_size_csv(
        args.input,
        out_csv,
        step_us=args.step_us,
        min_events=args.min_events,
    )
    print_summary(out_csv, n_rows)


if __name__ == "__main__":
    main()
