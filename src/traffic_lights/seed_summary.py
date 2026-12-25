"""Training-seed variability of the final light model (v3 = YOLO11s, same data and settings, seeds 0/1/2),
next to v1 and v2 (one seed each). Reads the val results that class_thresholds.py already wrote
(results/traffic_lights/thresholds_<tag>/comparison.csv, JPEG val, team evaluation, fixed conf 0.25).
Question: is the v3 - v1 difference larger than what retraining v3 with another seed changes?"""
from pathlib import Path
import pandas as pd

R = Path("results/traffic_lights")
RUNS = {"v1 (seed 0)": "v1_jpg", "v2 (seed 0)": "v2_jpg",
        "v3 seed 0": "v3_jpg", "v3 seed 1": "v3s1_jpg", "v3 seed 2": "v3s2_jpg"}
COLS = ["precision", "recall", "f1", "recall_red", "recall_yellow", "recall_green", "recall_off"]

rows = []
for name, tag in RUNS.items():
    f = R / f"thresholds_{tag}" / "comparison.csv"
    if not f.exists():
        print(f"missing: {f}"); continue
    d = pd.read_csv(f)
    d = d[d["setting"] == "fixed_0.25"].copy()
    d["f1"] = 2 * d["precision"] * d["recall"] / (d["precision"] + d["recall"])
    for r in d.itertuples():
        rows.append(dict(model=name, matching=r.matching, **{c: getattr(r, c) for c in COLS}))
table = pd.DataFrame(rows)

out = []
for m, g in table.groupby("matching", sort=False):
    seeds = g[g["model"].str.startswith("v3 seed")]
    out.append(g)
    if len(seeds) > 1:
        out.append(pd.DataFrame([dict(model=f"v3 mean ({len(seeds)} seeds)", matching=m, **seeds[COLS].mean())]))
        out.append(pd.DataFrame([dict(model=f"v3 std ({len(seeds)} seeds)", matching=m, **seeds[COLS].std(ddof=1))]))
        v1 = g[g["model"] == "v1 (seed 0)"]
        if len(v1):
            out.append(pd.DataFrame([dict(model="v3 mean - v1", matching=m, **(seeds[COLS].mean() - v1[COLS].iloc[0]))]))
summary = pd.concat(out, ignore_index=True)
summary.to_csv(R / "seed_summary.csv", index=False)
pd.set_option("display.width", 200)
for m, g in summary.groupby("matching", sort=False):
    print(f"\n=== val, fixed conf 0.25, {m} ===")
    print(g.drop(columns="matching").round(3).to_string(index=False))
print(f"\nSaved: {R / 'seed_summary.csv'}")
