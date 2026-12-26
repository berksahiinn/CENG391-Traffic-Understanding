"""Recall of a light model on the validation set, split by Bosch's 'occluded' flag.
Uses the team's evaluation code (src/evaluation/evaluation.py), so matching is identical
(conf 0.25, IoU 0.5, greedy). The YOLO val labels have no occlusion flag, so the GT is rebuilt
from bosch/train.yaml with the same clipping rules as convert_to_yolo.py.
Usage: python val_occlusion.py [PRED_DIR] [OUT_DIR]
  defaults: v1 predictions (datasets/traffic_lights_eval/pred_labels) -> results/metrics/lights_finetuned_val_occlusion
  predictions saved at a lower confidence are fine: evaluate() keeps conf >= 0.25."""
import sys, yaml
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from evaluation import load_yolo_txt, evaluate, write, bosch_state, LIGHT_CLASSES, LIGHT_W, LIGHT_H

PRED = sys.argv[1] if len(sys.argv) > 1 else "datasets/traffic_lights_eval/pred_labels"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/metrics/lights_finetuned_val_occlusion"
VAL_BAGS = set(Path("results/traffic_lights/val_bags.txt").read_text().split())

data = yaml.load(open("bosch/train.yaml"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
rows = []
for d in data:
    p = Path(d["path"])
    if p.parent.name not in VAL_BAGS:
        continue
    name = f"{p.parent.name}_{p.stem}"
    for b in d["boxes"]:
        s = bosch_state(b["label"])
        x1, x2 = sorted([b["x_min"], b["x_max"]]); y1, y2 = sorted([b["y_min"], b["y_max"]])
        x1, x2, y1, y2 = max(0, x1), min(LIGHT_W, x2), max(0, y1), min(LIGHT_H, y2)
        if s is None or x2 - x1 < 1 or y2 - y1 < 1:
            continue
        rows.append([name, x1, y1, x2, y2, s, bool(b["occluded"])])
gt = pd.DataFrame(rows, columns=["image", "x1", "y1", "x2", "y2", "class_name", "occluded"])

pred = load_yolo_txt(PRED)
res = evaluate(pred, gt, list(LIGHT_CLASSES.values()), dim="w")
write(res, OUT)
for k in ("class_agnostic", "class_aware"):
    print(f"\n=== {k} ===")
    print(res[k]["summary"])
    print(res[k]["by_occlusion"].to_string(index=False))
print(f"\nGT boxes: {len(gt)} (expected 1756) | occluded: {int(gt['occluded'].sum())}")
print("Saved:", OUT)
