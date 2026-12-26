"""Video -> frames -> detection (lights + signs) -> tracking -> annotated video + CSV.

Usage (from the repo root):
  # COCO-pretrained model, detection only
  python src/video_pipeline/video_processing.py --video datasets/videos/sample_drive.mp4 --baseline --name baseline_detect
  # same model with ByteTrack ids
  python src/video_pipeline/video_processing.py --video datasets/videos/sample_drive.mp4 --baseline --track --name baseline_track
  # both fine-tuned models with ByteTrack ids
  python src/video_pipeline/video_processing.py --video datasets/videos/sample_drive.mp4 --track --name finetuned_track
  # same, with the class of each track smoothed over its last 5 frames
  python src/video_pipeline/video_processing.py --video datasets/videos/sample_drive.mp4 --track --smooth 5 --name final_track

Outputs (results/video_pipeline/<name>/):
  annotated.mp4    input video with boxes, labels, confidences and track ids (mp4v, not in git)
  detections.csv   one row per box, common detection format (pipeline_utils.CSV_FIELDS)
  run_info.txt     settings and speed
  bytetrack.yaml   tracker settings of a --track run (track_buffer = one second of video by default)
"""
import argparse
import csv
import platform
import re
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

from pipeline_utils import CONF, CSV_FIELDS, draw_rows, keep_rows, make_rows, smooth_rows

OUT_ROOT = Path("results") / "video_pipeline"
IMGSZ = 1280                    # agreed with Person 1 and 2; a smaller imgsz loses the tiny objects
TRACK_CONF = 0.1                # ByteTrack's second matching pass uses boxes between 0.1 and 0.25
# Ultralytics default ByteTrack settings; only track_buffer is changed, see write_tracker_cfg
TRACKER = Path(ultralytics.__file__).parent / "cfg" / "trackers" / "bytetrack.yaml"

# source name -> weights file. The source name ends up in the CSV "source" column.
MODELS = {
    "light": "models/lights_v3.pt",                        # Person 1, final v3 (YOLO11s), Google Drive
    "sign": "models/traffic_signs_y11s_1280.pt",          # Person 2, final YOLO11s, GitHub Release signs-y11s-1280-v1
}
BASELINE = {"coco": "yolo11n.pt"}   # downloaded automatically by Ultralytics
BASELINE_CLASSES = [9, 11]          # COCO ids: 9 = traffic light, 11 = stop sign

DEVICE = "mps" if torch.backends.mps.is_available() else 0 if torch.cuda.is_available() else "cpu"


def model_paths(baseline, sources=None):
    """Return {source name: weights path}: BASELINE, or MODELS limited to `sources` (None = all)."""
    paths = BASELINE if baseline else MODELS
    return {s: paths[s] for s in sources} if sources else paths


def load_models(paths):
    """Return {source name: YOLO model} for the {source name: weights path} dict from model_paths."""
    missing = [p for p in paths.values() if p != "yolo11n.pt" and not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"missing weights: {', '.join(missing)}. "
                                "See src/video_pipeline/README.md, section 'How to run'.")
    return {source: YOLO(path) for source, path in paths.items()}


def machine():
    """Return the chip name for run_info.txt, e.g. "Apple M4 (Mac16,12)" or the CUDA GPU name."""
    if platform.system() == "Darwin":
        try:  # called after the whole video is processed, so it must never raise
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string", "hw.model"],
                                 capture_output=True, text=True).stdout.split("\n")
        except OSError:
            out = [""]
        if out[0]:
            return f"{out[0]} ({out[1]})" if len(out) > 1 and out[1] else out[0]
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return platform.processor() or platform.machine() or "unknown"


def write_tracker_cfg(out_dir, track_buffer):
    """Write a copy of TRACKER with track_buffer frames into out_dir and return its path.

    ByteTrack keeps a lost track for track_buffer frames. The default 30 is one second at
    30 fps (Kraków) but two seconds at 15 fps (Bosch), so run() sets it from the video's fps.
    """
    text, n = re.subn(r"track_buffer: \d+", f"track_buffer: {track_buffer}", TRACKER.read_text())
    if n != 1:
        raise RuntimeError(f"track_buffer not found in {TRACKER}")
    path = Path(out_dir) / "bytetrack.yaml"
    path.write_text(text)
    return path


def detect(model, frame, track, classes, tracker=None):
    """Run one model on one frame and return its Ultralytics Results object.

    tracker is the path of the ByteTrack settings file; it is only used when track is True.
    """
    if not track:
        return model.predict(frame, imgsz=IMGSZ, conf=CONF, classes=classes,
                             device=DEVICE, verbose=False)[0]
    # persist=True keeps this model's tracker alive between calls; without it ids restart every frame.
    return model.track(frame, imgsz=IMGSZ, conf=TRACK_CONF, classes=classes, device=DEVICE,
                       persist=True, tracker=str(tracker), verbose=False)[0]


def run(video, name, baseline, track, smooth=1, track_buffer=None, sources=None):
    """Process the whole video and write the output files.

    smooth        class of each track = majority of its last `smooth` frames (1 = off)
    track_buffer  frames a lost track is kept; None = one second of this video
    sources       model names to run, e.g. ["light"]; None = all of MODELS
    """
    paths = model_paths(baseline, sources)
    models = load_models(paths)  # fails before any output is created
    classes = BASELINE_CLASSES if baseline else None
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0  # some files report 0
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    track_buffer = track_buffer or round(fps)

    out_dir = OUT_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    tracker = write_tracker_cfg(out_dir, track_buffer) if track else None
    history = {}   # (source, track_id) -> last raw classes, for smooth_rows
    # The writer size must equal the frame size, otherwise OpenCV writes a broken file silently.
    writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError("cv2.VideoWriter could not open annotated.mp4 (no mp4v codec in this OpenCV build?)")
    infer_ms = {source: [] for source in models}
    frame_index, n_rows = 0, 0
    start = time.perf_counter()
    with open(out_dir / "detections.csv", "w", newline="") as f:
        csv_writer = csv.DictWriter(f, CSV_FIELDS)
        csv_writer.writeheader()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rows = []
            for source, model in models.items():
                r = detect(model, frame, track, classes, tracker)
                infer_ms[source].append(r.speed["inference"])
                ids = r.boxes.id.int().tolist() if r.boxes.id is not None else None
                rows += make_rows(frame_index, source, model.names, r.boxes.xyxy.tolist(),
                                  r.boxes.cls.int().tolist(), r.boxes.conf.tolist(), ids)
            rows = smooth_rows(keep_rows(rows, track), history, smooth)  # tracking ran at TRACK_CONF
            draw_rows(frame, rows)
            writer.write(frame)
            csv_writer.writerows(rows)
            n_rows += len(rows)
            frame_index += 1
    seconds = time.perf_counter() - start
    cap.release()
    writer.release()  # without release() the mp4 is left unplayable

    info = [f"video: {video}",
            f"weights: {', '.join(f'{s}={p}' for s, p in paths.items())}",
            f"imgsz: {IMGSZ}  conf: {CONF}  track: {track}"
            + (f"  (ByteTrack, tracked at conf {TRACK_CONF}, output filtered at {CONF},"
               f" track_buffer {track_buffer} frames = {track_buffer / fps:.2f} s)" if track else ""),
            f"smooth: {smooth}  (class_name = majority of the track's last {smooth} classes,"
            " class_raw = detector class)",
            f"device: {DEVICE}  machine: {machine()}",
            f"frames: {frame_index}  rows: {n_rows}",
            f"total_s: {seconds:.1f}  end_to_end_fps: {frame_index / seconds:.1f}"
            "  (decode + all models + tracking + drawing + writing)",
            *[f"mean_inference_ms[{s}]: {np.mean(v):.1f}" for s, v in infer_ms.items() if v],
            f"ultralytics: {ultralytics.__version__}  torch: {torch.__version__}  opencv: {cv2.__version__}"]
    (out_dir / "run_info.txt").write_text("\n".join(info) + "\n")
    print("\n".join(info))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", required=True, help="path to the input video")
    parser.add_argument("--name", required=True, help="output folder under results/video_pipeline/")
    parser.add_argument("--baseline", action="store_true", help="use the COCO model instead of the fine-tuned ones")
    parser.add_argument("--sources", nargs="+", choices=list(MODELS), default=None,
                        help="run only these fine-tuned models, e.g. --sources light (default: all)")
    parser.add_argument("--track", action="store_true", help="turn ByteTrack on")
    parser.add_argument("--smooth", type=int, default=1,
                        help="majority vote over the last N classes of each track (default 1 = off)")
    parser.add_argument("--track-buffer", type=int, default=None,
                        help="frames a lost track is kept (default: the video's fps, i.e. one second)")
    args = parser.parse_args()
    if args.smooth < 1 or (args.track_buffer is not None and args.track_buffer < 1):
        parser.error("--smooth and --track-buffer must be at least 1")
    if args.smooth > 1 and not args.track:
        parser.error("--smooth needs --track (smoothing works per track id)")
    if args.sources and args.baseline:
        parser.error("--sources selects fine-tuned models; it cannot be used with --baseline")
    run(args.video, args.name, args.baseline, args.track, args.smooth, args.track_buffer, args.sources)


if __name__ == "__main__":
    main()
