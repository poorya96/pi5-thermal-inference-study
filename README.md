# Thermal degradation of vision-model inference on Raspberry Pi 5

Code, raw data, and analysis for a study of what happens when a vision model runs continuously for 60 minutes on a Raspberry Pi 5: how hot the CPU gets, when the clock throttles, and whether the answer changes with the model, the runtime format, and the cooling.

**Paper:** *Thermal Degradation of Vision-Model Inference on Raspberry Pi 5: A Cross-Format, Cross-Model Study* (Poorya Hassanzadeh). Under preparation for journal submission.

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
├── requirements.txt
├── run_all.sh               helper for launching several runs in sequence
├── src/
│   ├── check_pi.sh          prints temperature, clock, throttle state, RAM
│   ├── logger.py            system logger (5 s interval)
│   ├── run_experiment.py    one experiment: warm-up, then timed inference loop
│   ├── analyze.py           builds summary_table.csv and the figures
│   └── export_models.py     exports the .pt weights to ONNX and OpenVINO
├── results/
│   ├── raw_csv/             36 CSVs: one system log and one inference log per run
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
| Key packages | Ultralytics 8.4.66, PyTorch 2.12.0, ONNX Runtime 1.26.0, OpenVINO 2026.2.0, OpenCV 4.13.0, psutil 7.2.2, NumPy 2.4.6, pandas 3.0.3, Matplotlib 3.11.0 |

Exact versions are pinned in `requirements.txt`.

## Reproducing the experiment

**1. Clone and install**

```bash
git clone https://github.com/poorya96/pi5-thermal-inference-study.git
cd pi5-thermal-inference-study
python3 -m venv thermal_study && source thermal_study/bin/activate
pip install -r requirements.txt
```

**2. Get the weights and export them**

Download the pretrained COCO weights `yolov8n.pt`, `yolo11n.pt`, and `yolo12n.pt` from Ultralytics into `models/`, then:

```bash
python src/export_models.py
```

This calls `YOLO(path).export(format="onnx", imgsz=640)` and `format="openvino"` for each model. No precision option is set, so the exported models are FP32.

**3. Get the video**

The traffic clip is not included. It is a public YouTube video:

> K. Majek, "4K Road traffic video for object detection and tracking - free download now!," YouTube, Jul. 16, 2018. https://www.youtube.com/watch?v=MNn9qKG2UFI

The study used the 1280 x 720 version (about 5 min 6 s), which was originally AV1. OpenCV on aarch64 could not decode AV1, so it was re-encoded to H.264 without audio (about 2 Mb/s, 30 fps) and saved as `data/traffic.mp4`:

```bash
ffmpeg -i data/traffic_av1_backup.mp4 -an -c:v libx264 -b:v 2M data/traffic.mp4
sha256sum data/traffic.mp4
```

The exact checksum of the file used in the paper is: `<paste the sha256 of your traffic.mp4 here>`.

**4. Run one experiment**

```bash
python src/run_experiment.py --model yolov8n --format onnx --cooling passive --duration 60
```

`--model` is `yolov8n`, `yolo11n`, or `yolo12n`. `--format` is `pytorch`, `onnx`, or `openvino`. `--cooling` is a label for the output file name (`passive` or `active`); disconnect or connect the fan yourself. `--duration` is in minutes.

Each run first processes 200 warm-up frames that are not logged, then starts the clock and the logger.

**5. Analyze**

```bash
python src/analyze.py
```

This reads `results/raw_csv/` and writes `results/tables/summary_table.csv` and the figures.

## Data files

Raw logs are in `results/raw_csv/`, named `{model}_{format}_{cooling}_{YYYYMMDD_HHMMSS}_{system|inference}.csv`. The timestamp is when logging started, after the warm-up.

- `*_system.csv` (every 5 s): `timestamp`, `elapsed_seconds`, `temperature_C`, `cpu_freq_MHz`, `throttle_status`, `fps`, `ram_usage_MB`, `cpu_percent`
- `*_inference.csv` (every frame): `timestamp`, `elapsed_seconds`, `frame_index`, `inference_ms`

`results/tables/summary_table.csv` has one row per run (mean inference time, temperatures, minimum clock, throttled yes or no, mean RAM and CPU, mean FPS).

## Measurement notes and limitations

- **Inference time** is the wall-clock time of one Ultralytics call on one frame. It includes preprocessing, network inference, and non-maximum suppression, but not video decoding or log writing. Inference used the default Ultralytics arguments (input size 640, confidence 0.25, IoU 0.7).
- **Logged FPS** is a rolling rate over the last 300 frames and includes decoding and logging.
- **RAM** is the resident memory of the Python process, not of the whole system.
- **Temperature rise** is measured from the first logged sample, which comes after the unlogged warm-up. First samples were already 51.6 to 77.4 C, so rise understates the full heating and differs between formats. Compare end-of-run temperatures instead.
- **Cold-start cost** is not captured in the runs, because the warm-up is not logged.
- **Power** was read manually from a USB meter at the 1-minute and 45-minute marks of each run. It is not a continuous record.
- **Ambient temperature** was not recorded.
- **Rest between runs** was not fixed (about 10 minutes to 12 hours). All passive runs were done first (24 to 26 June 2026), then all active runs (27 to 28 June 2026).
- One run per configuration, one video, one board.

