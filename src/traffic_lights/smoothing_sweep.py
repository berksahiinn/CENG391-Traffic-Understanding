"""Sensitivity of the light results to the smoothing window N (Bosch test video, final model v3).
Smoothing only changes classes, never boxes, so it can be replayed offline on the tracked run
(results/video_pipeline/bosch_v3_track, class_raw = detector class) with the pipeline's own function
(smooth_rows in src/video_pipeline/pipeline_utils.py) - the video does not have to be run again.
Check: the replay with N = 5 must give exactly the class_name column the pipeline wrote (--smooth 5).
N = 5 was fixed before the experiment; this sweep is a sensitivity analysis on the test video
(Bosch has no separate validation video), not a way to choose N.
Reported per N: class-aware P/R/F1 (team evaluation), recall per state, and class changes inside
tracks: all changes (a track going red -> green -> red counts 2; real light changes are included)
and one-frame flickers (a class that lasts a single row of a track between two equal classes, A B A)."""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT / "video_pipeline"))
from evaluation import load_bosch_yaml, match, summary, recall_by_class
from pipeline_utils import smooth_rows

GT = "datasets/bosch_test/test.yaml"
RUN = Path("results/video_pipeline/bosch_v3_track/detections.csv")
OUT = Path("results/traffic_lights/smoothing_sweep")
NS = [1, 3, 5, 7, 9, 15]

d = pd.read_csv(RUN)
gt = load_bosch_yaml(GT)


def replay(n):
    rows = [dict(source=r.source, track_id=None if pd.isna(r.track_id) else int(r.track_id),
                 class_raw=r.class_raw, class_name=r.class_raw) for r in d.itertuples()]
    hist = {}
    for _, idx in d.groupby("frame_index", sort=True).indices.items():
        smooth_rows([rows[i] for i in idx], hist, n)
    return pd.Series([r["class_name"] for r in rows], index=d.index)


def class_changes(df):
    """(all class changes inside tracks, one-frame flickers A B A)"""
    t = df[df["track_id"].notna()].sort_values("frame_index")
    changes = flickers = 0
    for _, g in t.groupby("track_id"):
        s = g["class_name"].tolist()
        changes += sum(a != b for a, b in zip(s, s[1:]))
        flickers += sum(s[i - 1] == s[i + 1] != s[i] for i in range(1, len(s) - 1))
    return changes, flickers


assert (replay(5) == d["class_name"]).all(), "replay with N=5 does not match the pipeline output"
print("check ok: replay with N=5 == pipeline output (--smooth 5)")

rows = []
for n in NS:
    df = d.assign(class_name=replay(n))
    light = df[df["source"] == "light"]
    pred = light.assign(image=light["frame_index"].astype(str))[["image", "x1", "y1", "x2", "y2", "class_name", "confidence"]]
    p, g = match(pred, gt, class_aware=True)
    s = summary(p, g)
    r = dict(N=n, **s, f1=2 * s["precision"] * s["recall"] / max(s["precision"] + s["recall"], 1e-9),
             rows_changed=int((light["class_name"] != light["class_raw"]).sum()),
             track_class_changes=class_changes(light)[0], one_frame_flickers=class_changes(light)[1])
    r.update({f"recall_{x.class_name}": x.recall for x in recall_by_class(g).itertuples()})
    rows.append(r)
table = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
table.to_csv(OUT / "sweep.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(table.round(4).to_string(index=False))
print(f"Saved: {OUT / 'sweep.csv'}")
