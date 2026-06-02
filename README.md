# Real-Time Object Detection & Tracking

Real-time multi-object detection and tracking built on **YOLOv8** (detection) and
**Deep SORT** (tracking). The project runs on images, video files, and a live
webcam, draws labelled bounding boxes, and assigns a persistent ID to every
tracked object across frames.

![Demo](Screenshot2.png)

## Features

- **YOLOv8 detection** at three model sizes — `n` (fastest) → `m` → `l` (most accurate).
- **Deep SORT tracking** that keeps a stable ID per object across frames.
- **Three input sources** in every script: image, video file, or live webcam.
- **Automatic GPU acceleration** — CUDA is used when available, otherwise CPU.
- **Threaded video pipeline** (`optimised8l.py`, `optimised8s.py`) that decodes
  frames on one thread and runs inference on another for smoother playback.

## Project structure

| File | Description |
| --- | --- |
| `detection_model8s / 8m / 8l.py` | Plain YOLOv8 detection at each model size. |
| `optimised8s.py`, `optimised8l.py` | Threaded, lower-latency pipelines (8l adds Deep SORT IDs). |
| `try.py` | Detection with custom confidence-percentage labels. |
| `Realtime Object Detection/` | Lightweight YOLOv8n variant of the detector. |
| `deep_sort/` | Bundled [Deep SORT](https://github.com/nwojke/deep_sort) tracker (see *Licensing*). |
| `S3.png` | Sample image for the image-detection demo. |

## Installation

```bash
# 1. (optional) create a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# 2. install dependencies
pip install -r requirements.txt
```

> **Model weights** (`yolov8n/s/m/l.pt`) are **not** committed to keep the repo
> lean. Ultralytics downloads them automatically the first time you run a script.

## Usage

Run any script and choose a source when prompted (`1` image, `2` video, `3` webcam):

```bash
python detection_model8m.py     # balanced speed/accuracy
python optimised8l.py           # threaded pipeline + Deep SORT tracking IDs
```

- For the **image** demo, the included `S3.png` is used by default.
- For the **video** demo, drop a video named `track.mp4` in the project root
  (videos are git-ignored), or edit `video_path` at the top of the script.
- Press **`q`** to stop video or webcam playback.

## Licensing & Acknowledgements

This project integrates third-party open-source components. Their licenses apply
in addition to this repository:

- **[Deep SORT](https://github.com/nwojke/deep_sort)** by Nicolai Wojke — bundled
  in `deep_sort/` under the **GNU GPL v3** (see [`deep_sort/LICENSE`](deep_sort/LICENSE)).
- **[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)** — used via
  the `ultralytics` package under the **AGPL v3**.

Because these dependencies are copyleft (GPL / AGPL), any redistribution of this
combined work must comply with those terms.
