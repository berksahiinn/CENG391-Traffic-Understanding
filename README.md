# Traffic Light and Traffic Sign Understanding

CENG391 course project. A computer vision prototype that detects and classifies traffic lights and traffic signs in driving videos, tracks them across frames, and evaluates the system quantitatively.

## Pipeline

Driving video → Object detection (YOLO) → Classification (light state / sign type) → Tracking (ByteTrack) → Annotated video + metrics

## Team

| Member | Responsibility | Folder |
|---|---|---|
| Zümra Aynurlu | Traffic light detection and state classification | `src/traffic_lights/` |
| Berk Şahin | Traffic sign detection and type classification | `src/traffic_signs/` |
| Ege Ayhan | Video processing, tracking, integration | `src/video_pipeline/` |
| Hatice Akpınar | Evaluation, robustness, experiments | `src/evaluation/` |

## How to run

Tested on macOS (Apple M4, MPS) with Python 3.10. The speed runs were also made on Linux with an RTX 4070 Laptop GPU. The pipeline picks Apple MPS, then an NVIDIA GPU (CUDA), and otherwise runs on the CPU, which is much slower.

**1. Environment**

```bash
git clone https://github.com/berksahiinn/CENG391-Traffic-Understanding.git
cd CENG391-Traffic-Understanding
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On a Linux server without a display, OpenCV fails with `libGL.so.1: cannot open shared object file`; then run `pip uninstall -y opencv-python && pip install opencv-python-headless`.

**2. Weights and demo clip** (not in git: `*.pt` files and the `datasets/` folder are ignored)

```bash
mkdir -p models datasets/videos
curl -L -o models/lights_v3.pt "https://drive.usercontent.google.com/download?id=1nqtzSbwD9OeRZwJyv2HSttIMn2tFxxsF&export=download&confirm=t"
curl -L -o models/traffic_signs_y11s_1280.pt https://github.com/berksahiinn/CENG391-Traffic-Understanding/releases/download/signs-y11s-1280-v1/traffic_signs_y11s_1280.pt
curl -L -o datasets/videos/sample_drive.mp4 https://github.com/berksahiinn/CENG391-Traffic-Understanding/releases/download/demo-video-v1/sample_drive.mp4
```

- `lights_v3.pt`: final traffic light model (YOLO11s, classes red, yellow, green, off), Google Drive.
- `traffic_signs_y11s_1280.pt`: final traffic sign model (YOLO11s, 6 classes), Release `signs-y11s-1280-v1`.
- `sample_drive.mp4`: the 20-second Kraków demo clip (CC BY 3.0, see *Data licences*), Release `demo-video-v1`.

**3. Self-checks** (no weights or video needed). Every test line should start with `ok`; one OpenCV warning about `does_not_exist.mp4` is expected (a test opens a missing file on purpose):

```bash
python src/video_pipeline/test_pipeline.py
```

**4. Demo: one command**

```bash
python src/video_pipeline/video_processing.py --video datasets/videos/sample_drive.mp4 --track --smooth 5 --name demo
```

It takes about a minute on the M4. The output goes to `results/video_pipeline/demo/`: `annotated.mp4` (boxes, classes, confidences and track ids drawn on the video), `detections.csv` (one row per box) and `run_info.txt` (settings, machine and speed). With the same weights it should match the committed `results/video_pipeline/krakow_final_track/detections.csv` (identical on the M4; another GPU can differ in a few boxes). Any other driving video works with `--video`; all options are in `src/video_pipeline/README.md`.

## Datasets

The full datasets are not included in this repository. Place downloaded data under `datasets/`. The trained model weights are attached to the GitHub Releases. The `results/` folder contains a small number of example images, crops and video excerpts derived from the datasets below (see *Data licences and attribution*).

- **Traffic lights:** [Bosch Small Traffic Lights Dataset](https://hci.iwr.uni-heidelberg.de/content/bosch-small-traffic-lights-dataset)
- **Traffic signs:** [Mapillary Traffic Sign Dataset](https://www.mapillary.com/dataset/trafficsign) (research edition)

## Detection Output Format

All modules use the same output fields so they can be combined in the video pipeline:

```
frame_index, bbox_xyxy, class_name, confidence, track_id (optional)
```

In CSV files the box is written as four columns `x1, y1, x2, y2` (pixels of the original frame). The video pipeline adds a `source` column (`light`, `sign` or `coco`) because track ids are counted per model, so one tracked object is `(source, track_id)`:

```
frame_index, x1, y1, x2, y2, class_name, confidence, track_id, source, class_raw
```

The last column, `class_raw`, holds the detector's class before temporal smoothing (`--smooth N`); `class_name` is the smoothed class, and the two are the same when smoothing is off.

Details: `src/video_pipeline/README.md`.

## Project Structure

```
src/
├── traffic_lights/    # light detection and state classification
├── traffic_signs/     # sign detection and type classification
├── video_pipeline/    # video processing and tracking
└── evaluation/        # metrics and experiments
results/               # outputs and figures
```

## Usage

Each module's README lists its own commands. Video pipeline (Person 3), from the repo root:

```bash
python src/video_pipeline/video_info.py --video datasets/videos/sample_drive.mp4
python src/video_pipeline/video_processing.py --video datasets/videos/sample_drive.mp4 --track --smooth 5 --name my_run
```

`--name` picks the output folder under `results/video_pipeline/`; the folders already there hold the committed results. Options and results: `src/video_pipeline/README.md`.

## Data licences and attribution

The code in this repository was written by the team for a university course. The example images, crops and videos in `results/` are derived from third-party data and remain under the licences of their sources. They are included only to document our results for non-commercial, educational use.

- **Mapillary Traffic Sign Dataset** (research edition), Ertler et al., ECCV 2020: [mapillary.com/dataset/trafficsign](https://www.mapillary.com/dataset/trafficsign). Used under the Mapillary terms for non-commercial research use. Derived files: `results/traffic_signs/` (sample images, crops, labels and predictions).
- **Bosch Small Traffic Lights Dataset**, Behrendt et al., ICRA 2017: [Zenodo record 12706046](https://zenodo.org/records/12706046). Bosch "License for NonCommercial Purposes". Derived files: `results/traffic_lights/`, the `bosch_*` runs in `results/video_pipeline/` (CSV files, video excerpts and frames) and `results/metrics/`.
- **"City Driving 4K - Kraków Poland 2024"** by Relaxing Roads 4K, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:City_Driving_4K-_Krak%C3%B3w_Poland_2024.webm), licensed under CC BY 3.0. Derived files: the Kraków runs in `results/video_pipeline/` (20-second excerpt, scaled to 1280x720 and 30 fps, with detection boxes drawn on it) and the demo clip in the Release `demo-video-v1`.
- **Ultralytics YOLO11** (AGPL-3.0) was used to train and run the models; COCO-pretrained `yolo11n.pt` weights are provided by Ultralytics.

## References

- Ertler et al., *The Mapillary Traffic Sign Dataset for Detection and Classification on a Global Scale*, ECCV 2020.
- Behrendt et al., *A Deep Learning Approach to Traffic Lights: Detection, Tracking, and Classification*, ICRA 2017.
- Zhang et al., *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022.
- [Ultralytics YOLO](https://docs.ultralytics.com)