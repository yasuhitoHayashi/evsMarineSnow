#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Build virtual-frame detections from EVS particle-size tables.

import argparse
import csv
import math
from pathlib import Path


FPS_VALUES = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
PHASE_STEP_US = 1000
EXPOSURE_US = 100
AREA_COL = "area_px2_win1000"
DIAMETER_COL = "D_mm"
SIZE_GT05_SUFFIX = "_size_gt05.csv"
OUT_SUFFIX = "_frameSampling.csv"

OUTPUT_COLUMNS = [
    "source_file",
    "time",
    "pid",
    "particle_t_start_us",
    "particle_t_end_us",
    "particle_duration_us",
    "area_px2",
    "D_mm",
    "fps",
    "frame_period_us",
    "phase_index",
    "phase_us",
    "exposure_us",
    "n_det",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build *_frameSampling.csv files from *_size_gt05.csv files."
    )
    parser.add_argument("-i", "--input", required=True, help="*_size_gt05.csv or directory")
    return parser.parse_args()


def collect_size_csvs(path_text: str) -> list[Path]:
    path = Path(path_text)
    if path.is_dir():
        return sorted(path.glob(f"*{SIZE_GT05_SUFFIX}"))
    return [path]


def read_particles(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        particles = []
        for row in reader:
            pid = row["pid"]
            t0 = float(row["particle_t_start_us"])
            t1 = float(row["particle_t_end_us"])
            area = float(row[AREA_COL])
            diameter = float(row[DIAMETER_COL])
            particles.append((pid, t0, t1, area, diameter))

    return particles


def detected_phase_counts(
    t0_us: float,
    t1_us: float,
    frame_period_us: int,
    phase_step_us: int,
    exposure_us: int,
) -> dict[int, int]:
    # Count detections for each phase of a virtual frame sequence.
    # Determine overlap with an exposure window, the particle-presence interval is expanded by half the exposure duration on both sides.
    half = 0.5 * exposure_us
    start = t0_us - half
    end = t1_us + half

    counts = {}
    for phase_us in range(0, frame_period_us, phase_step_us):
        first_frame = math.ceil((start - phase_us) / frame_period_us)
        last_frame = math.floor((end - phase_us) / frame_period_us)
        n_det = last_frame - first_frame + 1
        if n_det > 0:
            counts[phase_us] = n_det

    return counts


def output_path_for_size_csv(size_path: Path) -> Path:
    name = size_path.name
    name = name.removesuffix(SIZE_GT05_SUFFIX)
    return size_path.with_name(f"{name}{OUT_SUFFIX}")


def frame_sampling_rows(size_path: Path):
    particles = read_particles(size_path)
    time_label = size_path.name.removesuffix(SIZE_GT05_SUFFIX)

    for fps in FPS_VALUES:
        frame_period_us = int(round(1_000_000.0 / fps))
        for pid, t0, t1, area, diameter in particles:
            phase_counts = detected_phase_counts(
                t0_us=t0,
                t1_us=t1,
                frame_period_us=frame_period_us,
                phase_step_us=PHASE_STEP_US,
                exposure_us=EXPOSURE_US,
            )
            for phase_us, n_det in sorted(phase_counts.items()):
                yield {
                    "source_file": str(size_path),
                    "time": time_label,
                    "pid": pid,
                    "particle_t_start_us": t0,
                    "particle_t_end_us": t1,
                    "particle_duration_us": t1 - t0,
                    "area_px2": area,
                    "D_mm": diameter,
                    "fps": fps,
                    "frame_period_us": frame_period_us,
                    "phase_index": phase_us // PHASE_STEP_US,
                    "phase_us": phase_us,
                    "exposure_us": EXPOSURE_US,
                    "n_det": n_det,
                }


def write_frame_sampling_csv(size_path: Path):
    output_path = output_path_for_size_csv(size_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(frame_sampling_rows(size_path))
    print(f"[write] {output_path}", flush=True)


def main():
    args = parse_args()
    size_paths = collect_size_csvs(args.input)

    for size_path in size_paths:
        write_frame_sampling_csv(size_path)


if __name__ == "__main__":
    main()
