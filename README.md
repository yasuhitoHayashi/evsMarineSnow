# evsMarineSnow

Analysis code used for the UEP manuscript.

This repository converts Prophesee event-camera recordings into event-based
particle tracks, projected particle area, equivalent circular diameter, and
particle size distribution (PSD) estimates. It also includes an optional
pseudo-frame analysis for evaluating frame-rate effects.


> [!IMPORTANT]
> The calibration and observation-volume settings are fixed for the UEP
> measurement system. Review them before using the code with another
> instrument.

## Requirements

- Python 3.9 or newer
- NumPy, SciPy, and pandas
- CMake 3.15 or newer
- A C++17 compiler
- [Prophesee Metavision SDK](https://docs.prophesee.ai/stable/installation/index.html)
  for RAW conversion
- Bash for the batch scripts

Install the Python packages:

```bash
python -m pip install numpy scipy pandas
```

## Repository layout

```text
tracking/          event-based particle tracking
sizeEstimation/    projected-area and equivalent-diameter estimation
samplingAnalysis/  reference PSD and optional frame-sampling analysis
```

## Convert RAW files to CSV

Convert a Prophesee RAW file with `metavision_file_to_csv`:

```bash
metavision_file_to_csv -i input.raw -o input.csv
```

## Build the tracker

```bash
cmake -S tracking/cpp -B tracking/cpp/build
cmake --build tracking/cpp/build --config Release --target tracker_cli
```

The executable is normally written to:

```text
tracking/cpp/build/tracker_cli
```

## Run tracking

For one event CSV:

```bash
./tracking/cpp/build/tracker_cli input.csv input.ndjson
```

For every event CSV in a directory:

```bash
bash tracking/evsMarineSnow.sh path/to/event_csv_directory
```

The tracker uses positive-polarity events from the first 10 s and writes one
NDJSON line per retained particle track. The resulting `.ndjson` file is
called the **EVS-track dataset** in the manuscript.

Use the batch script in a directory containing only event CSV inputs.

## Run size estimation

```bash
python sizeEstimation/saveSize.py -i input.ndjson
```

This creates `input_size.csv`, called the **EVS-particle dataset** in the
manuscript. It contains projected area in pixels and equivalent circular
diameter (`D_mm`) in millimetres.

Area is estimated from motion-compensated events during the first temporal
half of each track. Tracks touching the image boundary are excluded.

To process NDJSON files under a directory:

```bash
bash sizeEstimation/saveSize.sh path/to/tracking_output
```

## Run PSD analysis

First retain particles with `D_mm >= 0.5`:

```bash
python sizeEstimation/build_size_gt05.py -i input_size.csv
```

Then build the residence-time-weighted EVS reference PSD:

```bash
python samplingAnalysis/build_reference_psd.py -i input_size_gt05.csv
```

Optional virtual-frame analysis:

```bash
python samplingAnalysis/particle_frame_detections.py -i input_size_gt05.csv
python samplingAnalysis/build_frame_psd.py -i input_frameSampling.csv
```

These steps create:

```text
input_size_gt05.csv
input_reference_psd.csv
input_frameSampling.csv
input_frame_psd.csv
```

The reference PSD is derived from EVS track residence times; it is not an
independent ground-truth measurement. PSD values are integrated within each
size bin and are not normalized by bin width.

## Main analysis settings

- Positive-polarity events (`p = 1`) from the first 10 s
- Sensor size: 1280 × 720 px
- Spatial calibration: 0.153 mm px⁻¹
- Minimum track size: 8 events
- PSD bins: geometric ratio 1.1447 from 0.5 mm; nominal upper setting 13 mm
  (final generated edge: 14.6643 mm)
- Geometric observation volume: 0.253 L

Most settings are fixed in the source code. Only the area-window step and
minimum event count are exposed as `saveSize.py` options.

## Data and citation

- Software archive v1.0:
  [10.5281/zenodo.22205901](https://doi.org/10.5281/zenodo.22205901)
- In situ and simulated RAW data:
  [10.6084/m9.figshare.32404503](https://doi.org/10.6084/m9.figshare.32404503)

Please cite the exact software version or commit used in an analysis.

## License

The Zenodo v1.0 archive is marked CC BY 4.0. A standalone `LICENSE` file is
not currently included in this repository.

Questions and bug reports can be submitted through
[GitHub Issues](https://github.com/yasuhitoHayashi/evsMarineSnow/issues).
