"""Final light model (v3) on the Bosch test sequence: from original PNGs to the full video pipeline.
Four settings, one table, the team's evaluation (src/evaluation/evaluation.py: conf 0.25, IoU 0.5,
greedy; video frame i = image 24068 + 2i):
  png            : original PNG frames, detector only        (results/traffic_lights/bosch_test_png_v3)
  video_detect   : compressed video, detector only            (results/video_pipeline/bosch_v3_detect)
  video_track_raw: video + ByteTrack, class before smoothing  (bosch_v3_track, class_raw)
  video_track_smooth: video + ByteTrack + --smooth 5          (bosch_v3_track, class_name)
png -> video_detect = effect of video compression; video_detect -> track_raw = effect of tracking
(ByteTrack keeps only boxes that belong to a track); track_raw -> track_smooth = effect of smoothing.
Smoothing changes only classes, never boxes, so class-agnostic numbers of the two track rows are equal.
Temporal stability: class changes inside a track (a track whose class goes red->green->red counts 2)."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from evaluation import evaluate, write, load_bosch_yaml, LIGHT_CLASSES

GT = "datasets/bosch_test/test.yaml"
VP = Path("results/video_pipeline")
OUT = Path("results/traffic_lights/video_v3")
classes = list(LIGHT_CLASSES.values())
gt = load_bosch_yaml(GT)

track = pd.read_csv(VP / "bosch_v3_track/detections.csv")
track_raw = track.assign(class_name=track["class_raw"])
runs = {"png": pd.read_csv("results/traffic_lights/bosch_test_png_v3/detections.csv"),
        "video_detect": pd.read_csv(VP / "bosch_v3_detect/detections.csv"),
        "video_track_raw": track_raw,
        "video_track_smooth": track}


def class_changes(df):
    """Number of class changes inside tracks (light rows only, frames in order)."""
    d = df[(df["source"] == "light") & df["track_id"].notna()].sort_values("frame_index")
    return int(sum((g["class_name"] != g["class_name"].shift()).sum() - 1 for _, g in d.groupby("track_id")))


rows = []
for name, df in runs.items():
    pred = df[df["source"] == "light"].assign(image=lambda d: d["frame_index"].astype(str))
    pred = pred[["image", "x1", "y1", "x2", "y2", "class_name", "confidence"]]
    res = evaluate(pred, gt, classes, dim="w")
    write(res, OUT / name)
    for k in ("class_agnostic", "class_aware"):
        s = res[k]["summary"]
        r = dict(setting=name, matching=k, **s,
                 f1=2 * s["precision"] * s["recall"] / max(s["precision"] + s["recall"], 1e-9))
        r.update({f"recall_{x.class_name}": x.recall for x in res[k]["by_class"].itertuples()})
        r.update({f"recall_occluded_{x.occluded}": x.recall for x in res[k]["by_occlusion"].itertuples()})
        r["track_class_changes"] = class_changes(df) if name.startswith("video_track") else None
        rows.append(r)
table = pd.DataFrame(rows)
table.to_csv(OUT / "comparison.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(table.round(3).to_string(index=False))
print(f"Saved: {OUT}")
