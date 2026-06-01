# evsMarineSnow

Analysis code used for the UEP manuscript.

## Repository Layout

```text
tracking/          event-based particle tracking
sizeEstimation/    particle-size estimation from tracked EVS events
samplingAnalysis/  reference PSD and frame-sampling analysis after size estimation
```

## Python environment
The Python scripts use NumPy, SciPy, and pandas.


## Convert RAW files to CSV
Convert Prophesee RAW files to event CSV files with `metavision_file_to_csv`.

```bash
metavision_file_to_csv -i input.raw
```

## Build the evsMarineSnow tracker
The tracker is a C++17 command-line program built with CMake.

```bash
cmake -S tracking/cpp -B tracking/cpp/build
cmake --build tracking/cpp/build --target tracker_cli
```

The executable is written to:

```text
tracking/cpp/build/tracker_cli
```

## Run tracking
Run the tracker on a directory of event CSV files.

```bash
bash tracking/evsMarineSnow.sh path/to/event_csv_directory
```
For each input CSV file, an `.ndjson` track file, called the `EVS-track dataset`
in the manuscript, is written in the same directory.

## Run size estimation
Estimate projected particle area from each `EVS-track dataset`.

```bash
python sizeEstimation/saveSize.py \
  -i path/to/events.ndjson
```

If no output path is given, `saveSize.py` writes a `*_size.csv` file, called the
`EVS-particle dataset` in the manuscript, next to the input NDJSON. The output
includes projected area in pixels and equivalent circular diameter in
millimeters. Tracks touching the image boundary are excluded.

To process all NDJSON files under a directory:

```bash
bash sizeEstimation/saveSize.sh path/to/tracking_output
```

## Run sampling analysis
First, filter size-estimation outputs to the analysis diameter range
(`D_mm >= 0.5`):

```bash
python sizeEstimation/build_size_gt05.py -i path/to/events_size.csv
```

Then, build the EVS reference PSD, the virtual frame-sampling detections, and
the frame-sampled PSD.

```bash
python samplingAnalysis/build_reference_psd.py -i path/to/events_size_gt05.csv
python samplingAnalysis/particle_frame_detections.py -i path/to/events_size_gt05.csv
python samplingAnalysis/build_frame_psd.py -i path/to/events_frameSampling.csv
```

These scripts can take either a single CSV file or a directory containing the
expected input files.

This creates:

```text
events_size_gt05.csv
events_reference_psd.csv
events_frameSampling.csv
events_frame_psd.csv
```

`build_reference_psd.py` builds the continuous-time EVS reference PSD from
particle residence times. `particle_frame_detections.py` builds virtual-frame
detections across frame rate and phase. `build_frame_psd.py` bins those
detections on the same size bins as the reference PSD and writes the
frame-sampled PSD. PSD values are size-bin values and are not normalized by bin
width.
