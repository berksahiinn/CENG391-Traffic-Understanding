"""Per-class statistics of the Bosch test labels: box width and occlusion rate.
Used to explain why the 'off' state is the hardest class (labels only, no model)."""
import csv
from pathlib import Path
import numpy as np, yaml

GT = "datasets/bosch_test/test.yaml"
OUT = Path("results/traffic_lights/class_stats_test.csv")

def state(label):
    lab = label.lower()
    if lab == "off":
        return "off"
    for s in ("red", "yellow", "green"):
        if s in lab:
            return s
    return None

L = yaml.load(open(GT), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
w = {s: [] for s in ("red", "yellow", "green", "off")}
occ = {s: 0 for s in w}
for e in L:
    for b in e["boxes"]:
        s = state(b["label"])
        if s:
            w[s].append(b["x_max"] - b["x_min"])
            occ[s] += bool(b["occluded"])

rows = []
for s, v in w.items():
    v = np.array(v)
    rows.append([s, len(v), round(float(np.median(v)), 1), round(float(np.mean(v < 10)), 3), round(occ[s] / len(v), 3)])
OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="") as f:
    csv.writer(f).writerows([["class", "n", "median_width_px", "share_below_10px", "occluded_rate"], *rows])
print(f"{'class':7} {'n':>5} {'median_w':>9} {'<10px':>7} {'occluded':>9}")
for s, n, m, small, o in rows:
    print(f"{s:7} {n:5d} {m:9.1f} {small:7.1%} {o:9.1%}")
print(f"Saved: {OUT}")
