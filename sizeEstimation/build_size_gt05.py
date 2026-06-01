#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Build filtered particle-size CSV files for D_mm >= 0.5 mm.

import argparse
import csv
from pathlib import Path


DIAMETER_COL = "D_mm"
RAW_SIZE_SUFFIX = "_size.csv"
GT05_SIZE_SUFFIX = "_size_gt05.csv"
MIN_D_MM = 0.5


def collect_size_csvs(path_text: str) -> list[Path]:
    path = Path(path_text)
    if path.is_dir():
        return sorted(path.glob(f"*{RAW_SIZE_SUFFIX}"))
    return [path]


def output_path_for_size_csv(size_path: Path) -> Path:
    name = size_path.name
    name = name.removesuffix(RAW_SIZE_SUFFIX)
    return size_path.with_name(f"{name}{GT05_SIZE_SUFFIX}")


def write_size_gt05_csv(size_path: Path, output_path: Path):
    with size_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                if row[DIAMETER_COL] and float(row[DIAMETER_COL]) >= MIN_D_MM:
                    writer.writerow(row)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build *_size_gt05.csv files from raw *_size.csv files."
    )
    parser.add_argument("-i", "--input", required=True, help="*_size.csv or directory")
    return parser.parse_args()


def main():
    args = parse_args()
    size_paths = collect_size_csvs(args.input)

    for size_path in size_paths:
        out_path = output_path_for_size_csv(size_path)
        write_size_gt05_csv(size_path, out_path)
        print(f"[write] {out_path}", flush=True)

    print(f"[done] files={len(size_paths)}", flush=True)


if __name__ == "__main__":
    main()
