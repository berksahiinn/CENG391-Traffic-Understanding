"""Figure for the report: what do 'off' lights look like? Random crops of off lights from the training
set and the test set, next to lit (green) test lights for reference. Each crop shows the light with
some context around it and is enlarged with nearest-neighbour so the real pixels stay visible.
Caption under each crop: box width in px (as in the original 1280x720 image); 'occ' = occluded.
Labels only - no model is used. Random samples (fixed seed), so the figure is representative."""
import argparse, random
from pathlib import Path
import cv2, numpy as np, yaml

ap = argparse.ArgumentParser()
ap.add_argument("--train-images", default="datasets/bosch_yolo/images/train")
ap.add_argument("--train-labels", default="datasets/bosch_yolo/labels/train")
ap.add_argument("--test-src", default="datasets/dataset_test_rgb")
ap.add_argument("--test-labels", default="datasets/bosch_test/test.yaml")
ap.add_argument("--per-row", type=int, default=12)
ap.add_argument("--out", default="results/traffic_lights/off_crops.png")
a = ap.parse_args()

CELL, CAP, W, H = 96, 16, 1280, 720
rng = random.Random(0)

# ---- training set: YOLO labels, class 3 = off (occlusion flag is not kept in YOLO labels)
train = []
imgs = {p.stem: p for p in Path(a.train_images).iterdir() if p.suffix.lower() in (".png", ".jpg")}
for lbl in sorted(Path(a.train_labels).glob("*.txt")):
    for line in lbl.read_text().splitlines():
        p = line.split()
        if len(p) >= 5 and p[0] == "3" and lbl.stem in imgs:
            cx, cy, w, h = (float(v) for v in p[1:5])
            train.append((imgs[lbl.stem], (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H, None))

# ---- test set: Bosch yaml
files = {p.stem: p for p in Path(a.test_src).rglob("*.png")}
test_off, test_green = [], []
for e in yaml.load(open(a.test_labels), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)):
    f = files.get(Path(e["path"]).stem)
    if f is None:
        continue
    for b in e["boxes"]:
        x1, x2 = sorted([b["x_min"], b["x_max"]]); y1, y2 = sorted([b["y_min"], b["y_max"]])
        item = (f, x1, y1, x2, y2, bool(b["occluded"]))
        if b["label"] == "off":
            test_off.append(item)
        elif b["label"].lower().startswith("green"):
            test_green.append(item)
print(f"off lights: train {len(train)}, test {len(test_off)} | green test lights: {len(test_green)}")


def crop(item):
    path, x1, y1, x2, y2, occ = item
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(12, 1.5 * max(x2 - x1, y2 - y1))          # light + context, at least 24x24 px
    X1, Y1 = int(max(0, cx - half)), int(max(0, cy - half))
    X2, Y2 = int(min(img.shape[1], cx + half)), int(min(img.shape[0], cy + half))
    c = cv2.resize(img[Y1:Y2, X1:X2], (CELL, CELL), interpolation=cv2.INTER_NEAREST)
    cap = np.full((CAP, CELL, 3), 255, np.uint8)
    txt = f"{x2 - x1:.1f}px" + (" occ" if occ else "")
    cv2.putText(cap, txt, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([c, cap])


def section(title, items, rows):
    k = min(len(items), rows * a.per_row)
    picks = rng.sample(items, k) if k else []
    cells = [crop(it) for it in picks] + [np.full((CELL + CAP, CELL, 3), 255, np.uint8)] * (rows * a.per_row - k)
    grid = [np.hstack([np.pad(c, ((2, 2), (2, 2), (0, 0)), constant_values=255)
                       for c in cells[r * a.per_row:(r + 1) * a.per_row]]) for r in range(rows)]
    head = np.full((26, grid[0].shape[1], 3), 255, np.uint8)
    cv2.putText(head, title, (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([head, *grid])


fig = np.vstack([section(f"'off' lights - training set (random {min(len(train), 2 * a.per_row)} of {len(train)})", train, 2),
                 section(f"'off' lights - test set (random {min(len(test_off), 2 * a.per_row)} of {len(test_off)})", test_off, 2),
                 section(f"green lights - test set, for reference (random {min(len(test_green), a.per_row)})", test_green, 1)])
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(a.out, fig)
print(f"Saved: {a.out} ({fig.shape[1]}x{fig.shape[0]})")
