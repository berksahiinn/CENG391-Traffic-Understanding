"""Run a light model on the ORIGINAL Bosch test PNGs (no video compression). --src is either the
dataset_test_rgb.zip file (read without unpacking) or the unpacked dataset_test_rgb folder.
Only the 8,334 labelled frames listed in test.yaml are used (image numbers 24068, 24070, ..., 40734),
i.e. exactly the frames of the Bosch test video: video frame i = image 24068 + 2i.
Writes the video pipeline's CSV format, so the result can be evaluated with
`evaluation.py lights_video` exactly like the video run."""
import argparse, csv, time, zipfile
from pathlib import Path
import cv2, numpy as np, torch, yaml
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="datasets/dataset_test_rgb")
ap.add_argument("--labels", default="datasets/bosch_test/test.yaml")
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

labelled = {int(Path(e["path"]).stem) for e in
            yaml.load(open(a.labels), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))}
src = Path(a.src)
if src.is_dir():
    files = {int(p.stem): p for p in src.rglob("*.png")}
    read = lambda num: cv2.imread(str(files[num]), cv2.IMREAD_COLOR)
else:
    z = zipfile.ZipFile(src)
    files = {int(Path(n).stem): n for n in z.namelist() if n.lower().endswith(".png")}
    read = lambda num: cv2.imdecode(np.frombuffer(z.read(files[num]), np.uint8), cv2.IMREAD_COLOR)
nums = sorted(n for n in files if n in labelled)
print(f"PNGs found: {len(files)} | labelled frames: {len(labelled)} | used: {len(nums)} (expected 8334)")
missing = labelled - set(files)
if missing:
    print(f"WARNING: {len(missing)} labelled frames have no PNG")
bad = [n for n in nums if (n - FIRST) % STEP]
print(f"first {nums[0]}, last {nums[-1]}, off-grid: {len(bad)}")

if a.limit:
    nums = nums[:a.limit]
rows, t_model = [], []
t0 = time.time()
for i, num in enumerate(nums):
    img = read(num)
    r = model.predict(img, imgsz=a.imgsz, conf=a.conf, device=dev, verbose=False)[0]
    t_model.append(sum(r.speed.values()))
    for b, k, c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist()):
        rows.append([(num - FIRST) // STEP, num, *[round(v, 3) for v in b], model.names[k], round(c, 4), "", "light"])
    if (i + 1) % 500 == 0:
        print(f"{i + 1}/{len(nums)} frames, {len(rows)} boxes, {time.time() - t0:.0f} s")

with open(out / "detections.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["frame_index", "image_number", "x1", "y1", "x2", "y2", "class_name", "confidence", "track_id", "source"])
    w.writerows(rows)
info = (f"weights={a.weights} src={a.src} imgsz={a.imgsz} conf={a.conf} device={dev} labels={a.labels}\n"
        f"frames={len(nums)} boxes={len(rows)} total_time={time.time() - t0:.0f}s "
        f"model_ms_per_frame(pre+inf+post, Ultralytics timer)={np.mean(t_model):.1f}\n")
(out / "run_info.txt").write_text(info)
print(info + f"Saved: {out / 'detections.csv'}")
