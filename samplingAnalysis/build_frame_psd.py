#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Build frame-sampled PSD tables from virtual-frame sampling.

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd


FPS_VALUES = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
PHASE_STEP_US = 1000
DURATION_S = 10.0
VGEOM_L = 0.253

FRAME_SAMPLING_SUFFIX = "_frameSampling.csv"
OUT_SUFFIX = "_frame_psd.csv"
OUTPUT_COLUMNS = [
    "time",
    "fps",
    "frame_period_us",
    "phase_index",
    "phase_us",
    "d_bin_left_mm",
    "d_bin_right_mm",
    "d_mid_mm",
    "N_ref",
    "n_hit_total",
    "nframes",
    "PSD_frame",
]


def collect_frame_sampling_paths(path_text: str) -> list[Path]:
    path = Path(path_text)
    if path.is_dir():
        return sorted(path.glob(f"*{FRAME_SAMPLING_SUFFIX}"))
    return [path]


def phase_values(frame_period_us: int):
    return range(0, frame_period_us, PHASE_STEP_US)


def time_key_from_path(path: Path) -> str:
    return path.name.removesuffix(FRAME_SAMPLING_SUFFIX)


def reference_path_for_frame_sampling(path: Path) -> Path:
    return path.with_name(f"{time_key_from_path(path)}_reference_psd.csv")


def output_path_for_frame_sampling(frame_path: Path) -> Path:
    return frame_path.with_name(f"{time_key_from_path(frame_path)}{OUT_SUFFIX}")


def load_reference(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def aggregate_hits(frame_path: Path, ref: pd.DataFrame) -> dict:
    edges = np.concatenate(
        [
            ref["d_bin_left_mm"].to_numpy(),
            [ref["d_bin_right_mm"].iloc[-1]],
        ]
    )
    n_bins = len(ref)
    frame = pd.read_csv(frame_path)

    # reference PSDと同じ粒径binに、frame検出を割り当てる。
    bin_idx = np.digitize(frame["D_mm"], edges) - 1
    keep = (bin_idx >= 0) & (bin_idx < n_bins)
    frame = frame[keep].copy()
    frame["bin_index"] = bin_idx[keep]

    # aggregate n_det for same fps, phase, and bin.
    grouped = frame.groupby(["fps", "phase_index", "bin_index"])["n_det"].sum()
    return grouped.to_dict()


def build_rows_for_file(frame_path: Path):
    time_key = time_key_from_path(frame_path)
    ref = load_reference(reference_path_for_frame_sampling(frame_path))
    hit_sums = aggregate_hits(frame_path, ref)

    for fps in FPS_VALUES:
        frame_period_us = int(round(1_000_000.0 / fps))
        nframes = DURATION_S * fps
        denom = nframes * VGEOM_L
        for phase_index, phase_us in enumerate(phase_values(frame_period_us)):
            for bin_index, ref_row in ref.iterrows():
                n_hit = hit_sums.get((fps, phase_index, bin_index), 0.0)
                yield {
                    "time": time_key,
                    "fps": fps,
                    "frame_period_us": frame_period_us,
                    "phase_index": phase_index,
                    "phase_us": phase_us,
                    "d_bin_left_mm": ref_row["d_bin_left_mm"],
                    "d_bin_right_mm": ref_row["d_bin_right_mm"],
                    "d_mid_mm": ref_row["d_mid_mm"],
                    "N_ref": int(round(ref_row["N_i"])),
                    "n_hit_total": n_hit,
                    "nframes": nframes,
                    "PSD_frame": n_hit / denom,  # conventional approach to obtain the number concentration for the size bin.
                }


def write_frame_psd_csv(frame_path: Path):
    out_path = output_path_for_frame_sampling(frame_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(build_rows_for_file(frame_path))
    print(f"[write] {out_path}", flush=True)
    return out_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build *_frame_psd.csv files from *_frameSampling.csv files."
    )
    parser.add_argument("-i", "--input", required=True, help="*_frameSampling.csv or directory")
    return parser.parse_args()


def main():
    args = parse_args()
    frame_paths = collect_frame_sampling_paths(args.input)

    for frame_path in frame_paths:
        write_frame_psd_csv(frame_path)


if __name__ == "__main__":
    main()
