"""Standard Ultralytics metrics (P, R, mAP50, mAP50-95 per class) of the light models on the validation set,
in the same format as results/traffic_signs/<run>/metrics_ultralytics_*.txt.
model.val() with its defaults (conf 0.001, NMS IoU 0.7), imgsz 1280, on the JPEG val copies that the
models were validated on during training (datasets/bosch_yolo_jpg). These are NOT the team protocol
(conf 0.25, IoU 0.5); they are the usual detector numbers (mAP needs the full confidence range).
best.pt = the epoch with the highest val fitness in Ultralytics (mAP50-95), e.g. epoch 26 for v3 seed 0,
so val numbers are slightly optimistic; the test numbers (team protocol) are the fair ones.
Small differences to the Colab log are expected (Apple MPS vs. CUDA, different Ultralytics version)."""
import argparse
from pathlib import Path
import pandas as pd, torch, ultralytics, yaml
from ultralytics import YOLO

MODELS = {"v1": ("datasets/weights/lights_v1.pt", "YOLO11n, Colab tl_runs/traffic_lights_y11n_1280_best.pt"),
          "v2": ("datasets/weights/lights_v2.pt", "YOLO11n + oversampling, tl_runs/y11n_1280_e30_os3/weights/best.pt"),
          "v3": ("datasets/weights/lights_v3.pt", "YOLO11s seed 0 = FINAL, tl_runs/y11s_1280_e30/weights/best.pt"),
          "v3s1": ("datasets/weights/lights_v3_seed1.pt", "YOLO11s seed 1, tl_runs/y11s_1280_e30_seed1/weights/best.pt"),
          "v3s2": ("datasets/weights/lights_v3_seed2.pt", "YOLO11s seed 2, tl_runs/y11s_1280_e30_seed2/weights/best.pt")}
ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=list(MODELS), help="which of: " + " ".join(MODELS))
ap.add_argument("--data-dir", default="datasets/bosch_yolo_jpg")
ap.add_argument("--imgsz", type=int, default=1280)
a = ap.parse_args()

OUT = Path("results/traffic_lights/ultralytics_val")
OUT.mkdir(parents=True, exist_ok=True)
dev = "mps" if torch.backends.mps.is_available() else 0 if torch.cuda.is_available() else "cpu"
data_dir = Path(a.data_dir).resolve()
data_yaml = data_dir / "data_local.yaml"                       # same as data.yaml, but with the local path
yaml.safe_dump({"path": str(data_dir), "train": "images/val", "val": "images/val",
                "names": {0: "red", 1: "yellow", 2: "green", 3: "off"}}, open(data_yaml, "w"), sort_keys=False)

rows = []
for tag in a.models:
    path, note = MODELS[tag]
    if not Path(path).exists():
        print(f"skip {tag}: {path} not found"); continue
    model = YOLO(path)
    m = model.val(data=str(data_yaml), split="val", imgsz=a.imgsz, batch=8, device=dev, plots=False,
                  project=str(Path("runs/traffic_lights_eval").resolve()), name=f"{tag}_val", exist_ok=True,
                  verbose=False)
    lines = [f"Model: {path} ({note})",
             "Note: best.pt was selected on val, so val numbers are slightly optimistic; "
             "the test numbers (team protocol, conf 0.25) are the fair ones.",
             f"Settings: ultralytics {ultralytics.__version__} model.val() defaults (conf 0.001, NMS IoU 0.7), "
             f"device {dev}, JPEG val as in training",
             f"\n=== val (ultralytics val, imgsz={a.imgsz}) ===",
             f"{'class':14s} {'P':>6s} {'R':>6s} {'mAP50':>6s} {'mAP50-95':>8s}",
             f"{'all':14s} {m.box.mp:6.3f} {m.box.mr:6.3f} {m.box.map50:6.3f} {m.box.map:8.3f}"]
    rows.append(dict(model=tag, cls="all", P=m.box.mp, R=m.box.mr, mAP50=m.box.map50, mAP50_95=m.box.map))
    for i, cid in enumerate(m.box.ap_class_index):
        p, r, ap50, ap95 = m.box.class_result(i)
        lines.append(f"{model.names[int(cid)]:14s} {p:6.3f} {r:6.3f} {ap50:6.3f} {ap95:8.3f}")
        rows.append(dict(model=tag, cls=model.names[int(cid)], P=p, R=r, mAP50=ap50, mAP50_95=ap95))
    (OUT / f"metrics_ultralytics_val_{tag}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\n")

table = pd.DataFrame(rows)
table.to_csv(OUT / "summary.csv", index=False)
allrows = table[table["cls"] == "all"].set_index("model")[["P", "R", "mAP50", "mAP50_95"]]
seeds = allrows.loc[[t for t in ("v3", "v3s1", "v3s2") if t in allrows.index]]
print(allrows.round(3).to_string())
if len(seeds) > 1:
    print(f"\nv3 over {len(seeds)} seeds: mAP50 {seeds['mAP50'].mean():.3f} +/- {seeds['mAP50'].std(ddof=1):.3f}, "
          f"mAP50-95 {seeds['mAP50_95'].mean():.3f} +/- {seeds['mAP50_95'].std(ddof=1):.3f}")
print(f"Saved: {OUT}")
