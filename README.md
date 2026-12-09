# Thermal degradation of vision-model inference on Raspberry Pi 5

Code, raw data, and analysis for a study of what happens when a vision model runs continuously for 60 minutes on a Raspberry Pi 5: how hot the CPU gets, when the clock throttles, and whether the answer changes with the model, the runtime format, and the cooling.

## Paper

**Title:** *Thermal Degradation of Vision-Model Inference on Raspberry Pi 5: A Cross-Format, Cross-Model Study*

This study compares sustained inference for YOLOv8n, YOLO11n, and YOLO12n using PyTorch, ONNX Runtime, and OpenVINO on a Raspberry Pi 5, with passive and active cooling. Each configuration processes a looped traffic video for 60 minutes while inference latency, CPU temperature and frequency, throttling, memory, CPU use, and throughput are recorded. The results describe one run per configuration and show that active cooling prevented throttling in these runs, while passive cooling commonly reduced CPU frequency.

The paper is under preparation; a public paper link and DOI are not available yet. Add the published paper link and DOI here when assigned.

## What was tested

18 runs of 60 minutes each: 3 models x 3 runtime formats x 2 cooling conditions.

| | PyTorch | ONNX Runtime | OpenVINO |
|---|---|---|---|
| **YOLOv8n** | passive / active | passive / active | passive / active |
| **YOLO11n** | passive / active | passive / active | passive / active |
| **YOLO12n** | passive / active | passive / active | passive / active |

- **Passive:** the official Raspberry Pi 5 active cooler with the fan disconnected (heatsink only).
- **Active:** the same cooler with the fan running.
- **Workload:** one 720p, 30 fps traffic video, looped, processed frame by frame for 60 minutes.
- **Logged:** CPU temperature, clock frequency, throttle flags, CPU use, RAM, and frames per second every 5 seconds, plus the inference time of every frame.

Each configuration was run once (n = 1), so all comparisons are descriptive, not statistical.

## Headline results

- Passive cooling: the clock dropped from 2400 MHz toward 1500 MHz in 8 of 9 configurations. The only exception was YOLOv8n with PyTorch.
- Active cooling: none of the 9 runs throttled, and the firmware throttle flags stayed at zero in every sample.
- OpenVINO had the lowest mean inference time and PyTorch the highest in all six model and cooling combinations. A single-call check at the start had suggested the opposite for OpenVINO.
- For YOLOv8n under passive cooling, mean inference time was 257 ms (PyTorch), 202 ms (ONNX Runtime), and 151 ms (OpenVINO).
- The passive-versus-active slowdown ranged from 0.4% to 29.9% across configurations.
- No configuration kept up with the 30 fps video. The fastest (YOLO11n, OpenVINO, active) averaged 112.2 ms per frame, about 8.7 frames per second.

See the paper for the full tables and caveats.

## Repository layout

```
pi5-thermal-inference-study/
├── README.md
├── CITATION.cff
├── requirements.txt
├── run_all.sh               helper for launching several runs in sequence
├── raw_csv/                 checked-in raw logs from the study
├── src/
│   ├── check_pi.sh          prints temperature, clock, throttle state, RAM
│   ├── logger.py            system logger (5 s interval)
│   ├── run_experiment.py    one experiment: warm-up, then timed inference loop
│   ├── analyze.py           builds summary_table.csv and the figures
│   └── verify_models.py     pre-flight check of model/runtime files
├── results/
│   ├── power_log.csv        manual USB power readings
│   ├── raw_csv/             output directory for new experiment runs
│   ├── figures/             generated analysis plots
│   └── tables/summary_table.csv
└── notebooks/
    └── analysis.ipynb       plots and paper figures
```

`models/` and `data/` are not tracked (weights and the video are not redistributed). See the setup steps below.

## Environment used

| Item | Value |
|---|---|
| Board | Raspberry Pi 5, 8 GB RAM, official power supply (5.1 V, 5 A), headless over SSH |
| OS | Debian GNU/Linux 13 (Trixie), Raspberry Pi kernel 6.12.75, firmware build of 8 May 2025 |
| CPU governor | `ondemand`, no manual overclock |
| Python | 3.13.5 in a virtual environment |
| Key packages | Ultralytics 8.4.66, PyTorch 2.12.0, ONNX Runtime 1.26.0, OpenVINO 2026.2.0, opencv-python-headless 4.13.0.92 (OpenCV 4.13.0), psutil 7.2.2, NumPy 2.4.6, pandas 3.0.3, Matplotlib 3.11.0 |

Exact Python package versions are pinned in `requirements.txt`.

## Reproducing the experiment

**1. Clone and install**

```bash
git clone https://github.com/poorya96/pi5-thermal-inference-study.git
cd pi5-thermal-inference-study
python3 -m venv thermal_study && source thermal_study/bin/activate
pip install -r requirements.txt
```

**2. Get the weights and export them**

Download the pretrained COCO weights `yolov8n.pt`, `yolo11n.pt`, and `yolo12n.pt` from Ultralytics into `models/`. Export each model to ONNX and OpenVINO with Ultralytics (repeat for `yolo11n` and `yolo12n`):

```bash
yolo export model=models/yolov8n.pt format=onnx imgsz=640
yolo export model=models/yolov8n.pt format=openvino imgsz=640
```

These commands produce `models/yolov8n.onnx` and `models/yolov8n_openvino_model/`, respectively, as expected by the runner. No precision option is set, so the exported models use the default precision.

**3. Get the video**

The traffic clip is not included; do not commit or redistribute it unless its license permits this. It is identified as this public YouTube video:

> K. Majek, "4K Road traffic video for object detection and tracking - free download now!," YouTube, Jul. 16, 2018. https://www.youtube.com/watch?v=MNn9qKG2UFI

The study used the 1280 x 720 version (about 5 min 6 s), originally encoded as AV1. OpenCV on aarch64 could not decode AV1, so it was re-encoded without audio to 720p, 30 fps H.264 at about 2 Mb/s and saved as `data/traffic.mp4`:

```bash
ffmpeg -i data/traffic_av1_backup.mp4 \
  -vf "scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps=30" \
  -an -c:v libx264 -pix_fmt yuv420p -b:v 2M -movflags +faststart \
  data/traffic.mp4
sha256sum data/traffic.mp4
```

The final video used for the study is not present in this repository, so its checksum cannot be verified or reported here. Run the command above on the exact prepared file to record its SHA-256 before reproducing an experiment.

**4. Run one experiment**

```bash
python src/run_experiment.py --model yolov8n --format onnx --cooling passive --duration 60
```

`--model` is `yolov8n`, `yolo11n`, or `yolo12n`. `--format` is `pytorch`, `onnx`, or `openvino`. `--cooling` is a label for the output file name (`passive` or `active`); disconnect or connect the fan yourself. `--duration` is in minutes.

Each run first processes 200 warm-up frames that are not logged, then starts the clock and the logger.

**5. Run the sweep (optional)**

The paper's runs were performed manually; `run_all.sh` is a convenience wrapper for repeating the sweep, not the method that produced the checked-in data. It requires manual cooling changes and power-meter readings between runs. The 18 one-hour runs plus cooldowns take about 18 hours.

```bash
bash run_all.sh
```

**6. Analyze**

```bash
python src/analyze.py
```

This reads the checked-in runs in `raw_csv/` and any new runs in `results/raw_csv/`, then writes `results/tables/summary_table.csv` and the figures in `results/figures/`.

## Data files

Raw logs follow `{model}_{format}_{cooling}_{YYYYMMDD_HHMMSS}_{inference|system}.csv` (for example, `yolov8n_onnx_passive_20260624_214042_inference.csv`). The timestamp is when logging started, after the warm-up. The checked-in files are in `raw_csv/`; new runs are written to `results/raw_csv/`.

- `*_inference.csv` (one row per processed frame): `timestamp` is local wall-clock time; `elapsed_seconds` is time since the timed run began; `frame_idx` is the zero-based frame counter; `inference_ms` is the measured duration of the Ultralytics call in milliseconds.
- `*_system.csv` (sampled every 5 seconds): `timestamp` is local wall-clock time; `elapsed_seconds` is time since logging began; `temperature_C` is board CPU temperature; `cpu_freq_MHz` is ARM CPU clock frequency; `throttle_status` is the firmware throttle-status string; `fps` is rolling throughput; `ram_usage_MB` is the logger process's resident memory; `cpu_percent` is CPU utilization.

`results/power_log.csv` contains manually recorded USB-meter readings. Its columns are `model`, `format`, and `cooling` (run identifiers), `watts_t1` (power at 1 minute), and `watts_t45` (power at 45 minutes); these are point readings, not continuous measurements.

`results/tables/summary_table.csv` has one row per run and combines frame and system-log statistics with the manual power readings.

## Measurement notes and limitations

- **Inference time** is the wall-clock time of one Ultralytics call on one frame. It includes preprocessing, network inference, and non-maximum suppression, but not video decoding or log writing. Inference used the default Ultralytics arguments (input size 640, confidence 0.25, IoU 0.7).
- **Logged FPS** is a rolling rate over the last 300 frames and includes decoding and logging.
- **RAM** is the resident memory of the Python process, not of the whole system.
- **Temperature rise** is measured from the first logged sample, which comes after the unlogged warm-up. First samples were already 51.6 to 77.4 C, so rise understates the full heating and differs between formats. Compare end-of-run temperatures instead.
- **Cold-start cost** is not captured in the runs, because the warm-up is not logged.
- **Power** was read manually from a USB meter at the 1-minute and 45-minute marks of each run. It is not a continuous record.
- **Limitations:** n = 1 per model/format/cooling configuration; ambient temperature was not recorded.
- **Rest between runs** was not fixed (about 10 minutes to 12 hours). All passive runs were done first (24 to 26 June 2026), then all active runs (27 to 28 June 2026).
- One run per configuration, one video, one board.

## Data license

The `LICENSE` file covers the code (MIT). The raw data and figures are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## How to cite

Use the repository citation metadata in [`CITATION.cff`](CITATION.cff). The publication DOI will be added after the paper is published.

