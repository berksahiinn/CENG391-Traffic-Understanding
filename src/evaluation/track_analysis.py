"""Check the light tracks of the video pipeline against the Bosch test labels: gaps and colour changes.

The labels have no track ids, so identity metrics are not possible. Instead, every box of a track is
matched to a labelled light in its frame (IoU >= 0.5, colour ignored, same matching as evaluation.py).
This gives the true colour along the track.

A colour change of a track is
  real       if the labels of the same track make the same change at most WINDOW frames away,
  error      if the track has labels before and after the change, but they do not make this change,
  unlabelled if there is no matched label on one of the two sides.

Usage (from the repo root):
  python src/evaluation/track_analysis.py --pred results/video_pipeline/bosch_v3_track/detections.csv \
      --gt datasets/bosch_test/test.yaml --out results/metrics/tracks_bosch_v3
"""
import argparse
from pathlib import Path

import pandas as pd

from evaluation import load_bosch_yaml, match

WINDOW = 3  # frames; fixed in the team plan before looking at any result


def load_tracks(path, gt):
    """Light rows of a tracking run, with the matched true colour in 'label' (None = no matched light)."""
    df = pd.read_csv(path)
    df = df[df["source"] == "light"].copy()
    df["image"] = df["frame_index"].astype(str)
    matched, gt = match(df, gt, class_aware=False)
    matched["label"] = [gt["class_name"].iloc[i] if i >= 0 else None for i in matched["gt_idx"]]
    return matched.sort_values(["track_id", "frame_index"])


def judge_change(track, f0, f1, old, new):
    """Compare one colour change (old at frame f0 -> new at frame f1) with the labels of the track."""
    lab = track[track["label"].notna()]
    frames, labels = lab["frame_index"].tolist(), lab["label"].tolist()
    for i in range(1, len(labels)):
        if labels[i] == new != labels[i - 1] and abs(frames[i] - f1) <= WINDOW:
            # The label turns 'new' here. Was it 'old' just before? Look at the previous matched box and at
            # all boxes up to WINDOW frames back (some lights are labelled 'off' for one frame in between).
            recent = [c for f, c in zip(frames[:i], labels[:i]) if f >= frames[i] - WINDOW] + [labels[i - 1]]
            if old in recent:
                return "real"
    has_before = any(f0 - WINDOW <= f <= f0 for f in frames)
    has_after = any(f1 <= f <= f1 + WINDOW for f in frames)
    return "error" if has_before and has_after else "unlabelled"


def colour_changes(tracks, col):
    """One row per colour change inside a track."""
    rows = []
    for tid, t in tracks.groupby("track_id"):
        frames, colours = t["frame_index"].tolist(), t[col].tolist()
        for i in range(1, len(t)):
            if colours[i] != colours[i - 1]:
                back = i + 1 < len(t) and colours[i + 1] == colours[i - 1]
                rows.append([tid, frames[i - 1], frames[i], colours[i - 1], colours[i],
                             judge_change(t, frames[i - 1], frames[i], colours[i - 1], colours[i]), back])
    return pd.DataFrame(rows, columns=["track_id", "frame_before", "frame_after", "old", "new", "verdict",
                                       "one_box_flicker"])


def label_changes(tracks, col):
    """One row per true colour change along a track, with the delay until the output shows the new colour."""
    rows = []
    for tid, t in tracks.groupby("track_id"):
        lab = t[t["label"].notna()]
        frames, labels = lab["frame_index"].tolist(), lab["label"].tolist()
        starts = [i for i in range(1, len(lab)) if labels[i] != labels[i - 1]]
        for k, i in enumerate(starts):
            end = frames[starts[k + 1]] if k + 1 < len(starts) else float("inf")  # until the next true change
            seen = t[(t["frame_index"] >= frames[i]) & (t["frame_index"] < end) & (t[col] == labels[i])]
            delay = seen["frame_index"].iloc[0] - frames[i] if len(seen) else None
            rows.append([tid, frames[i], labels[i - 1], labels[i], delay])
    return pd.DataFrame(rows, columns=["track_id", "frame", "old", "new", "delay_frames"])


def near_true_change(tracks, changes):
    """True for boxes at most WINDOW frames after a true colour change of their own track."""
    near = pd.Series(False, index=tracks.index)
    for tid, frame in zip(changes["track_id"], changes["frame"]):
        near |= (tracks["track_id"] == tid) & tracks["frame_index"].between(frame, frame + WINDOW)
    return near


def track_table(tracks):
    """One row per track: length and gaps (frames without an output box between two boxes of the track)."""
    rows = []
    for tid, t in tracks.groupby("track_id"):
        gaps = t["frame_index"].diff().dropna() - 1
        gaps = gaps[gaps > 0]
        rows.append([tid, t["frame_index"].min(), t["frame_index"].max(), len(t), len(gaps),
                     int(gaps.sum()), int(gaps.max()) if len(gaps) else 0, t["label"].notna().mean()])
    return pd.DataFrame(rows, columns=["track_id", "first_frame", "last_frame", "boxes", "gaps", "gap_frames",
                                       "longest_gap", "share_on_labelled_light"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pred", required=True, help="detections.csv of a tracking run (with class_raw)")
    ap.add_argument("--gt", required=True, help="Bosch test.yaml")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    tracks = load_tracks(a.pred, load_bosch_yaml(a.gt))
    table = track_table(tracks)
    table.to_csv(out / "tracks.csv", index=False)
    print(f"tracks {len(table)} | boxes {table.boxes.sum()} | tracks with a gap {(table.gaps > 0).sum()} | "
          f"gaps {table.gaps.sum()} | missing frames {table.gap_frames.sum()} | longest gap {table.longest_gap.max()}")
    print(f"tracks never on a labelled light {(table.share_on_labelled_light == 0).sum()}")

    summary = []
    for name, col in [("raw", "class_raw"), ("smoothed", "class_name")]:
        ch, lc = colour_changes(tracks, col), label_changes(tracks, col)
        ch.to_csv(out / f"colour_changes_{name}.csv", index=False)
        lc.to_csv(out / f"label_changes_{name}.csv", index=False)
        wrong = tracks["label"].notna() & (tracks[col] != tracks["label"])
        v = ch["verdict"].value_counts()
        summary.append([name, len(ch), v.get("real", 0), v.get("error", 0), v.get("unlabelled", 0),
                        int(ch["one_box_flicker"].sum()), len(lc), int(lc["delay_frames"].notna().sum()),
                        lc["delay_frames"].mean(), lc["delay_frames"].max(), int(wrong.sum()),
                        int((wrong & near_true_change(tracks, lc)).sum())])
    summary = pd.DataFrame(summary, columns=["output", "changes", "real", "error", "unlabelled", "one_box_flicker",
                                             "true_changes", "true_changes_shown", "mean_delay_frames",
                                             "max_delay_frames", "wrong_colour_boxes",
                                             "wrong_just_after_true_change"])
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.T.to_string(header=False))


if __name__ == "__main__":
    main()
