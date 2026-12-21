"""Make degraded copies of a video with ffmpeg, for the robustness experiment.

Only the image changes: the frame count, frame order and frame size stay the same, so the original
labels still fit every copy. The copies simulate difficult conditions; they are not real night or
motion-blur recordings.

Usage (from the repo root, ffmpeg must be installed):
  python src/evaluation/degrade_video.py --video datasets/videos/bosch_test.mp4
  python src/evaluation/degrade_video.py --video datasets/videos/sample_drive.mp4 --frames 60   # quick try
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


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", required=True, help="input video")
    parser.add_argument("--out", default="datasets/videos/degraded", help="output folder")
    parser.add_argument("--frames", type=int, help="use only the first N frames (default: all)")
    parser.add_argument("--only", nargs="+", choices=list(DEGRADATIONS), help="make only these copies")
    args = parser.parse_args()

    video, out_dir = Path(args.video), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    total = count_frames(video)
    expected = min(total, args.frames) if args.frames else total
    version = subprocess.run(["ffmpeg", "-version"], check=True, capture_output=True, text=True).stdout.splitlines()[0]
    log = [f"input: {video}  frames: {total}  frames used: {expected}", version]

    for name in args.only or DEGRADATIONS:
        out_path = out_dir / f"{video.stem}_{name}.mp4"
        cmd = build_command(video, out_path, DEGRADATIONS[name], args.frames)
        subprocess.run(cmd, check=True)
        written = count_frames(out_path)
        if written != expected:  # a lost frame would shift every label after it
            raise RuntimeError(f"{out_path}: {written} frames, expected {expected}")
        print(f"{name:10s} {written} frames  {out_path.stat().st_size / 1e6:6.1f} MB  {out_path}")
        log.append(f"{name}: {' '.join(cmd)}")

    (out_dir / f"{video.stem}_commands.txt").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
