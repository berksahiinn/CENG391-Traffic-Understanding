"""Per-class confidence thresholds for the light model, chosen on the VALIDATION set only.
1) predict val at a low threshold (0.05); 2) for each state, sweep 0.05..0.50 and keep the threshold
with the best class-aware F1; 3) evaluate the fixed 0.25 setting and the per-class setting with the
team's matching (src/evaluation/evaluation.py). The test set is NOT used here.
--source selects the val images: PNG originals or the JPEG (q95) copies used for training on Colab."""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from ultralytics import YOLO
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from evaluation import load_yolo_txt, match, summary, recall_by_class, LIGHT_CLASSES

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="datasets/weights/lights_v1.pt")
ap.add_argument("--source", default="datasets/bosch_yolo/images/val")
ap.add_argument("--tag", default="v1")
a = ap.parse_args()
OUT = Path(f"results/traffic_lights/thresholds_{a.tag}"); OUT.mkdir(parents=True, exist_ok=True)
PRED = Path(f"datasets/traffic_lights_eval/pred_val_conf005_{a.tag}")
W, H = 1280, 720
classes = list(LIGHT_CLASSES.values())

if not PRED.exists():                                   # 1) low-threshold predictions on val
    PRED.mkdir(parents=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = YOLO(a.weights)
    for r in model.predict(source=a.source, imgsz=1280, conf=0.05,
                           batch=1, device=dev, stream=True, verbose=False):
        lines = [f"{k} {(b[0]+b[2])/2/W:.6f} {(b[1]+b[3])/2/H:.6f} {(b[2]-b[0])/W:.6f} {(b[3]-b[1])/H:.6f} {c:.4f}"
                 for b, k, c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist())]
        (PRED / f"{Path(r.path).stem}.txt").write_text("\n".join(lines))
pred = load_yolo_txt(PRED)
gt = load_yolo_txt("datasets/bosch_yolo/labels/val")

sweep, best = [], {}                                    # 2) per-class sweep (class-aware)
for c in classes:
    pc, gc = pred[pred.class_name == c], gt[gt.class_name == c]
    for t in np.round(np.arange(0.05, 0.501, 0.05), 2):
        p, g = match(pc, gc, class_aware=True, conf=t)
        s = summary(p, g)
        f1 = 2 * s["precision"] * s["recall"] / max(s["precision"] + s["recall"], 1e-9)
        sweep.append(dict(class_name=c, threshold=t, **s, f1=f1))
    df = pd.DataFrame([r for r in sweep if r["class_name"] == c])
    best[c] = float(df.loc[df.f1.idxmax(), "threshold"])
pd.DataFrame(sweep).to_csv(OUT / "sweep.csv", index=False)
(OUT / "class_thresholds.json").write_text(json.dumps(best, indent=2))

def run(th):                                            # 3) evaluate a threshold setting
    keep = pred[pred.apply(lambda r: r.confidence >= th[r.class_name], axis=1)]
    out = {}
    for aware in (False, True):
        p, g = match(keep, gt, class_aware=aware, conf=0.0)
        out["class_aware" if aware else "class_agnostic"] = (summary(p, g), recall_by_class(g))
    return out
rows = []
for name, th in [("fixed_0.25", {c: 0.25 for c in classes}), ("per_class", best)]:
    res = run(th)
    for k, (s, rc) in res.items():
        rows.append(dict(setting=name, matching=k, **s, **{f"recall_{r.class_name}": r.recall for r in rc.itertuples()}))
table = pd.DataFrame(rows)
table.to_csv(OUT / "comparison.csv", index=False)
(OUT / "run_info.txt").write_text(f"weights={a.weights} source={a.source} predict_conf=0.05 imgsz=1280\n")
pd.set_option("display.width", 200)
print("Chosen thresholds (val):", best)
print(table[["setting", "matching", "TP", "FP", "precision", "recall",
             "recall_red", "recall_yellow", "recall_green", "recall_off"]].round(3).to_string(index=False))
print("Saved:", OUT)
