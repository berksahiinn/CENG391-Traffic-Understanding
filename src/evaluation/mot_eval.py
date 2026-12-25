"""Tracking metrics (MOTA, IDF1, ID switches) for the signs on the labelled Kraków clip.

Labels: data/krakow_signs_gt/gt/gt.txt (Person 2, CVAT export, MOT 1.1). The labels have track ids,
so identity metrics are possible here, unlike on the Bosch lights. Only 3 physical signs are labelled:
the numbers are a small sanity check, not a benchmark.

Matching per frame: IoU >= 0.5 (same as the rest of the protocol), Hungarian assignment (motmetrics).
class-agnostic = any sign class; class-aware = the class must also be correct (a wrong class counts
as a false positive plus a miss).

Usage (from the repo root; pip install motmetrics):
  python src/evaluation/mot_eval.py --pred results/video_pipeline/krakow_final_track/detections.csv \
      --gt data/krakow_signs_gt/gt --out results/metrics/mot_krakow_signs
"""
import argparse
from pathlib import Path

import motmetrics as mm
import numpy as np
import pandas as pd

from evaluation import _iou

IOU_T, CONF = 0.5, 0.25
METRICS = ["num_frames", "mota", "motp", "idf1", "idp", "idr", "num_switches", "num_false_positives",
           "num_misses", "num_matches", "num_unique_objects", "mostly_tracked", "partially_tracked",
           "mostly_lost", "num_fragmentations", "precision", "recall"]


def load_mot_gt(folder):
    """MOT 1.1 export -> frame_index (0-based), track_id, x1, y1, x2, y2, class_name."""
    names = Path(folder, "labels.txt").read_text().split()
    gt = pd.read_csv(Path(folder, "gt.txt"), header=None,
                     names=["frame", "track_id", "x", "y", "w", "h", "not_ignored", "class_id", "visibility"])
    gt = gt[gt["not_ignored"] == 1]
    return pd.DataFrame({"frame_index": gt["frame"] - 1, "track_id": gt["track_id"],
                         "x1": gt["x"], "y1": gt["y"], "x2": gt["x"] + gt["w"], "y2": gt["y"] + gt["h"],
                         "class_name": [names[i - 1] for i in gt["class_id"]]})


def load_pred(path, class_col):
    """Sign rows of a tracking run of the video pipeline."""
    df = pd.read_csv(path)
    df = df[(df["source"] == "sign") & (df["confidence"] >= CONF)].copy()
    df["class_name"] = df[class_col]
    return df


def accumulate(gt, pred, n_frames, class_aware):
    """Feed every frame to a motmetrics accumulator."""
    acc = mm.MOTAccumulator(auto_id=True)
    g_by, p_by = dict(list(gt.groupby("frame_index"))), dict(list(pred.groupby("frame_index")))
    empty = gt.iloc[:0]
    for f in range(n_frames):
        g, p = g_by.get(f, empty), p_by.get(f, empty)
        # distance = 1 - IoU; NaN = not allowed to match (motmetrics' own iou_matrix fails with NumPy 2)
        pb = p[["x1", "y1", "x2", "y2"]].to_numpy(float)
        iou = np.array([_iou(b, pb) for b in g[["x1", "y1", "x2", "y2"]].to_numpy(float)]).reshape(len(g), len(p))
        dist = np.where(iou >= IOU_T, 1 - iou, np.nan)
        if class_aware and dist.size:
            same = g["class_name"].to_numpy()[:, None] == p["class_name"].to_numpy()[None, :]
            dist = np.where(same, dist, np.nan)
        acc.update(g["track_id"].tolist(), p["track_id"].astype(int).tolist(), dist)
    return acc


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pred", required=True, help="detections.csv of a tracking run")
    ap.add_argument("--gt", required=True, help="folder with gt.txt and labels.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=600, help="number of frames of the clip")
    a = ap.parse_args()
    gt = load_mot_gt(a.gt)
    rows = []
    for col, label in [("class_raw", "raw"), ("class_name", "smoothed")]:
        pred = load_pred(a.pred, col)
        for aware in (False, True):
            if not aware and label == "smoothed":
                continue  # smoothing changes only the class, so class-agnostic results are the same as raw
            acc = accumulate(gt, pred, a.frames, aware)
            m = mm.metrics.create().compute(acc, metrics=METRICS, name="x").iloc[0]
            rows.append({"class_column": label, "matching": "class_aware" if aware else "class_agnostic", **m})
    res = pd.DataFrame(rows)
    res["motp"] = 1 - res["motp"]  # motmetrics gives the mean distance (1 - IoU); report the mean IoU
    res = res.rename(columns={"motp": "motp_mean_iou"})
    Path(a.out).mkdir(parents=True, exist_ok=True)
    res.to_csv(Path(a.out) / "summary.csv", index=False)
    print(f"labelled tracks {gt.track_id.nunique()}, boxes {len(gt)}, predicted sign tracks "
          f"{pred.track_id.nunique()}, boxes {len(pred)}")
    print(res.set_index(["class_column", "matching"]).T.to_string())


if __name__ == "__main__":
    main()
