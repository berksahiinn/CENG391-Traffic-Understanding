"""Make degraded copies of a video with ffmpeg, for the robustness experiment.

Only the image changes: the frame count, frame order and frame size stay the same, so the original
labels still fit every copy. The copies simulate difficult conditions; they are not real night or
motion-blur recordings.

Usage (from the repo root, ffmpeg must be installed):
  python src/evaluation/degrade_video.py --video datasets/videos/bosch_test.mp4
  python src/evaluation/degrade_video.py --video datasets/videos/sample_drive.mp4 --frames 60   # quick try
  python src/evaluation/degrade_video.py --video datasets/videos/bosch_test.mp4 \
      --only noise20_median reference_median dark_histeq reference_histeq                 # compensation
"""
import argparse
import subprocess
from pathlib import Path

# name -> ffmpeg filter. Fixed before looking at any result.
DEGRADATIONS = {
    "reference": None,                               # no change, only re-encoded like the others
    "dark": "eq=brightness=-0.25:contrast=0.8",      # linear: alpha * I + c
    "dim": "eq=brightness=-0.175:contrast=0.6",      # mild: about 0.6 * I, dark areas survive
    "gamma06": "eq=gamma=0.6",                       # darker, mostly in the mid-tones
    "gamma16": "eq=gamma=1.6",                       # brighter, mostly in the mid-tones
    "blur15": "gblur=sigma=1.5",                     # Gaussian blur, sigma in pixels
    "blur30": "gblur=sigma=3",
    "noise20": "noise=alls=20:allf=t:all_seed=42",   # new random noise in every frame, fixed seed
}

# Compensation: the same degradation followed by a classic enhancement from the course notes, with ONE
# encoding (the noise is the same as in "noise20" because the seed is fixed).
# The "reference_*" copies are controls: does the method harm a clean video?
# Fixed on 30 Dec 2026, after the degradation results but before any compensation result.
COMPENSATIONS = {
    "noise20_median": DEGRADATIONS["noise20"] + ",median=radius=1",   # 3x3 median filter (Lecture 5)
    "reference_median": "median=radius=1",
}
# Histogram equalisation (Lecture 4) of the brightness only: OpenCV equalizeHist on the Y channel of YCrCb,
# colour channels unchanged (the colour is the state of a light). ffmpeg's own histeq filter was not used:
# on a Krakow test frame it changed the colours (grey road -> pink). name -> ffmpeg filter applied before.
HISTEQ = {
    "dark_histeq": DEGRADATIONS["dark"],
    "reference_histeq": None,
}
ALL_COPIES = {**DEGRADATIONS, **COMPENSATIONS, **HISTEQ}
ENCODING = ["-an", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p"]  # same as frames_to_video.py


def count_frames(path):
    """Decode the video and return its real number of frames."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True).stdout
    return int(out.strip().strip(","))


def build_command(video, out_path, video_filter, frames=None):
    """Return the ffmpeg command for one degraded copy."""
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-i", str(video)]
    if video_filter:
        cmd += ["-vf", video_filter]
    if frames:
        cmd += ["-frames:v", str(frames)]
    return cmd + ENCODING + [str(out_path)]


def frame_size(path):
    """Return (width, height) of the first video stream."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "csv=p=0", str(path)], check=True, capture_output=True, text=True).stdout
    w, h = out.strip().split(",")[:2]
    return int(w), int(h)


def equalize_brightness(frame):
    """Histogram equalisation of the Y (brightness) channel; Cr and Cb (colour) stay as they are."""
    import cv2
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_RGB2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)


def make_histeq_copy(video, out_path, pre_filter, frames=None):
    """ffmpeg decodes (+ pre_filter) -> Python equalises each frame -> ffmpeg encodes once.
    Returns the two ffmpeg commands as one string for the log."""
    import numpy as np
    w, h = frame_size(video)
    dec = ["ffmpeg", "-loglevel", "error", "-i", str(video)]
    if pre_filter:
        dec += ["-vf", pre_filter]
    if frames:
        dec += ["-frames:v", str(frames)]
    dec += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    enc = (["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
            "-r", frame_rate(video), "-i", "-"] + ENCODING + [str(out_path)])
    reader = subprocess.Popen(dec, stdout=subprocess.PIPE)
    writer = subprocess.Popen(enc, stdin=subprocess.PIPE)
    size = w * h * 3
    while True:
        buf = reader.stdout.read(size)
        if len(buf) < size:
            break
        frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        writer.stdin.write(equalize_brightness(frame).tobytes())
    writer.stdin.close()
    if reader.wait() != 0 or writer.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {out_path}")
    return f"{' '.join(dec)} | cv2.equalizeHist(Y of YCrCb) | {' '.join(enc)}"


def frame_rate(path):
    """Return the frame rate of the first video stream as ffmpeg writes it, e.g. '15/1'."""
    return subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
         "-of", "csv=p=0", str(path)], check=True, capture_output=True, text=True).stdout.strip().strip(",")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", required=True, help="input video")
    parser.add_argument("--out", default="datasets/videos/degraded", help="output folder")
    parser.add_argument("--frames", type=int, help="use only the first N frames (default: all)")
    parser.add_argument("--only", nargs="+", choices=list(ALL_COPIES),
                        help="make only these copies (default: the 8 degradations, no compensation)")
    args = parser.parse_args()

    video, out_dir = Path(args.video), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    total = count_frames(video)
    expected = min(total, args.frames) if args.frames else total
    version = subprocess.run(["ffmpeg", "-version"], check=True, capture_output=True, text=True).stdout.splitlines()[0]
    log = [f"input: {video}  frames: {total}  frames used: {expected}", version]

    for name in args.only or DEGRADATIONS:
        out_path = out_dir / f"{video.stem}_{name}.mp4"
        if name in HISTEQ:
            command_text = make_histeq_copy(video, out_path, HISTEQ[name], args.frames)
        else:
            cmd = build_command(video, out_path, ALL_COPIES[name], args.frames)
            subprocess.run(cmd, check=True)
            command_text = " ".join(cmd)
        written = count_frames(out_path)
        if written != expected:  # a lost frame would shift every label after it
            raise RuntimeError(f"{out_path}: {written} frames, expected {expected}")
        print(f"{name:16s} {written} frames  {out_path.stat().st_size / 1e6:6.1f} MB  {out_path}")
        log.append(f"{name}: {command_text}")

    # append, so that a later run with --only does not delete the commands of the earlier copies
    with open(out_dir / f"{video.stem}_commands.txt", "a") as f:
        f.write("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
