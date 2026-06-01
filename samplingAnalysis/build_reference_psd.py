#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Build reference PSD tables from EVS particle-size CSV files.

import argparse
import csv
import math
from pathlib import Path

import numpy as np

DIAMETER_COL = "D_mm"
SIZE_GT05_SUFFIX = "_size_gt05.csv"
OUT_SUFFIX = "_reference_psd.csv"
DMIN_MM = 0.5
DMAX_MM = 13.0
BIN_RATIO = 1.1447
DURATION_S = 10.0
VGEOM_L = 0.253


def collect_size_csvs(path_text: str) -> list[Path]:
    path = Path(path_text)
    if path.is_dir():
        return sorted(path.glob(f"*{SIZE_GT05_SUFFIX}"))
    return [path]


def make_bins_by_ratio(dmin_mm: float, dmax_mm: float, ratio: float):
    n = int(math.ceil(math.log(dmax_mm / dmin_mm) / math.log(ratio)))
    edges = dmin_mm * np.power(ratio, np.arange(n + 1))
    mid = np.sqrt(edges[:-1] * edges[1:])
    width = edges[1:] - edges[:-1]
    return edges, mid, width


def output_path_for_size_csv(size_path: Path) -> Path:
    name = size_path.name
    name = name.removesuffix(SIZE_GT05_SUFFIX)
    return size_path.with_name(f"{name}{OUT_SUFFIX}")


def read_size_tracks(size_path: Path) -> list[tuple[float, float]]:
    tracks = []
    with size_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t0 = float(row["particle_t_start_us"])
            t1 = float(row["particle_t_end_us"])
            d_mm = float(row[DIAMETER_COL])
            tau_s = (t1 - t0) * 1.0e-6
            tracks.append((d_mm, tau_s))
    return tracks


def build_reference_rows(size_path: Path):
    edges, mid, width = make_bins_by_ratio(DMIN_MM, DMAX_MM, BIN_RATIO)
    tracks = read_size_tracks(size_path)

    n_bins = len(width)
    n_i = np.zeros(n_bins)
    sum_tau = np.zeros(n_bins)
    ref_volume = np.zeros(n_bins)
    sum_tau_volume = np.zeros(n_bins)

    if tracks:
        # Calculate tau for each bins.
        d = np.asarray([x[0] for x in tracks])
        tau = np.asarray([x[1] for x in tracks])
        volume = (math.pi / 6.0) * np.power(d, 3.0)
        bin_idx = np.digitize(d, edges) - 1
        keep = (bin_idx >= 0) & (bin_idx < n_bins)
        if np.any(keep):
            bin_idx = bin_idx[keep]
            tau = tau[keep]
            volume = volume[keep]
            n_i = np.bincount(bin_idx, minlength=n_bins)
            sum_tau = np.bincount(bin_idx, weights=tau, minlength=n_bins)
            ref_volume = np.bincount(bin_idx, weights=volume, minlength=n_bins)
            sum_tau_volume = np.bincount(
                bin_idx,
                weights=tau * volume,
                minlength=n_bins,
            )

    denom = DURATION_S * VGEOM_L

    # Total particle residence time within a size bin normalized by the duration and the geometric observation volume.
    psd_ref = sum_tau / denom
    volume_density_ref = sum_tau_volume / denom

    rows = []
    for i in range(n_bins):
        rows.append(
            {
                "d_bin_left_mm": edges[i],
                "d_bin_right_mm": edges[i + 1],
                "d_mid_mm": mid[i],
                "N_i": int(n_i[i]),
                "sum_tau_i_s": sum_tau[i],
                "PSD_ref": psd_ref[i],
                "ref_volume_mm3": ref_volume[i],
                "sum_tau_volume_mm3_s": sum_tau_volume[i],
                "volume_density_ref": volume_density_ref[i],
            }
        )
    return rows


def write_reference_csv(size_path: Path):
    out_path = output_path_for_size_csv(size_path)
    rows = build_reference_rows(size_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[write] {out_path}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build *_reference_psd.csv from *_size_gt05.csv files."
    )
    parser.add_argument("-i", "--input", required=True, help="*_size_gt05.csv or directory")
    return parser.parse_args()


def main():
    args = parse_args()
    size_paths = collect_size_csvs(args.input)

    for size_path in size_paths:
        write_reference_csv(size_path)


if __name__ == "__main__":
    main()
