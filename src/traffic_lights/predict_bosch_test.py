"""Run a light model on the ORIGINAL Bosch test PNGs, read directly from dataset_test_rgb.zip
(no unpacking). Writes the video pipeline's CSV format, so the result can be evaluated with
`evaluation.py lights_video` exactly like the video run, but without video compression.
frame_index = (image number - 24068) / 2, the mapping used for the Bosch test video."""
import argparse, csv, time, zipfile
from pathlib import Path
import cv2, numpy as np, torch
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--zip", default="datasets/dataset_test_rgb.zip")
ap.add_argument("--weights", default="datasets/weights/lights_v1.pt")
ap.add_argument("--out", default="results/traffic_lights/bosch_test_png_v1")
ap.add_argument("--imgsz", type=int, default=1280)
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--limit", type=int, default=0, help="only the first N frames (quick check)")
a = ap.parse_args()

FIRST, STEP = 24068, 2
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
model = YOLO(a.weights)

z = zipfile.ZipFile(a.zip)
names = [n for n in z.namelist() if n.lower().endswith(".png") and "test" in n.lower()]
names.sort(key=lambda n: int(Path(n).stem))
nums = [int(Path(n).stem) for n in names]
bad = [n for n in nums if (n - FIRST) % STEP]
print(f"PNG frames in zip: {len(names)} (expected 8334) | first {nums[0]}, last {nums[-1]} | off-grid: {len(bad)}")

for n in z.namelist():                          # labels, if they are inside the zip
    if n.endswith("test.yaml"):
        Path("datasets/bosch_test").mkdir(parents=True, exist_ok=True)
        Path("datasets/bosch_test/test.yaml").write_bytes(z.read(n))
        print("Labels extracted -> datasets/bosch_test/test.yaml")

if a.limit:
    names = names[:a.limit]
rows, t_model = [], []
t0 = time.time()
for i, n in enumerate(names):
    num = int(Path(n).stem)
    img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
    r = model.predict(img, imgsz=a.imgsz, conf=a.conf, device=dev, verbose=False)[0]
    t_model.append(sum(r.speed.values()))
    for b, k, c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist()):
        rows.append([(num - FIRST) // STEP, num, *[round(v, 3) for v in b], model.names[k], round(c, 4), "", "light"])
    if (i + 1) % 500 == 0:
        print(f"{i + 1}/{len(names)} frames, {len(rows)} boxes, {time.time() - t0:.0f} s")

with open(out / "detections.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["frame_index", "image_number", "x1", "y1", "x2", "y2", "class_name", "confidence", "track_id", "source"])
    w.writerows(rows)
info = (f"weights={a.weights} imgsz={a.imgsz} conf={a.conf} device={dev}\n"
        f"frames={len(names)} boxes={len(rows)} total_time={time.time() - t0:.0f}s "
        f"model_ms_per_frame(pre+inf+post, Ultralytics timer)={np.mean(t_model):.1f}\n")
(out / "run_info.txt").write_text(info)
print(info + f"Saved: {out / 'detections.csv'}")
