"""Tiled (sliced) inference for small traffic lights. No training needed.

Bosch frames are 1280x720 and the light model already runs at imgsz 1280, so the full frame is
NOT shrunk. Tiling therefore works as a zoom: the frame is cut into a grid of overlapping tiles
and the model's letterbox enlarges every tile to imgsz (2x2 grid: about 1.8x), so a 5 px light
looks about 9 px wide to the model. Same idea as src/traffic_signs/09_tiling_sahi.py (SAHI),
written directly with Ultralytics so it runs on Apple MPS without an extra package.

Two modes, same model, same images, same evaluation (src/evaluation/evaluation.py: conf 0.25,
IoU 0.5, greedy matching, size bins by box width):
  normal : full frame only. Identical to the earlier runs, so it is also a sanity check.
  tiled  : full frame + all tiles. A tile box touching an inner tile border is dropped (a cut light
           is found whole in the neighbouring tile or in the full frame). Boxes of the different
           passes are merged greedily by confidence, class-agnostic, with intersection over the
           smaller box >= 0.5 (the same merge metric and threshold as 09_tiling_sahi.py).

--split val : validation set (the decision is made here)
--split test: the Bosch test PNGs (8,334 labelled frames, video frame i = image 24068 + 2i), run once

Outputs in results/traffic_lights/tiling_<tag>/<split>/:
  normal/, tiled/          team-format metric CSVs (summary, recall by size/class/occlusion, confusion)
  predictions_<mode>.csv   all boxes (image key, x1, y1, x2, y2, class_name, confidence)
  comparison.csv           both modes side by side, incl. time per frame
  run_info.txt             settings and timing"""
import argparse, sys, time
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch, yaml
from ultralytics import YOLO
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from evaluation import evaluate, write, load_yolo_txt, load_bosch_yaml, LIGHT_CLASSES

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="datasets/weights/lights_v3.pt")
ap.add_argument("--tag", default="v3")
ap.add_argument("--split", default="val", choices=["val", "test"])
ap.add_argument("--grid", type=int, default=2, help="tiles per side (2 -> 2x2 tiles)")
ap.add_argument("--overlap", type=float, default=0.1, help="extra tile size as a fraction (0.1 = 10%%)")
ap.add_argument("--imgsz", type=int, default=1280)
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--limit", type=int, default=0, help="only the first N frames (quick check)")
ap.add_argument("--val-images", default="datasets/bosch_yolo_jpg/images/val")
ap.add_argument("--val-labels", default="datasets/bosch_yolo/labels/val")
ap.add_argument("--test-src", default="datasets/dataset_test_rgb")
ap.add_argument("--test-labels", default="datasets/bosch_test/test.yaml")
a = ap.parse_args()

FIRST, STEP, EDGE, MERGE_IOS = 24068, 2, 2.0, 0.5
classes = list(LIGHT_CLASSES.values())
out = Path(f"results/traffic_lights/tiling_{a.tag}/{a.split}" + (f"_first{a.limit}" if a.limit else ""))
out.mkdir(parents=True, exist_ok=True)
dev = "mps" if torch.backends.mps.is_available() else "cuda:0" if torch.cuda.is_available() else "cpu"
model = YOLO(a.weights)

# ---------------------------------------------------------------- frames and ground truth
if a.split == "val":
    paths = sorted(Path(a.val_images).glob("*.jpg")) + sorted(Path(a.val_images).glob("*.png"))
    frames = [(p.stem, p) for p in paths]
else:
    L = yaml.load(open(a.test_labels), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    labelled = {int(Path(e["path"]).stem) for e in L}
    files = {int(p.stem): p for p in Path(a.test_src).rglob("*.png") if p.stem.isdigit()}
    frames = [(str((n - FIRST) // STEP), files[n]) for n in sorted(labelled) if n in files]
    if len(frames) != len(labelled):
        print(f"WARNING: {len(labelled) - len(frames)} labelled frames have no PNG")
if a.limit:
    frames = frames[:a.limit]
assert frames, "no images found - check the paths"
keys = {k for k, _ in frames}
gt = load_yolo_txt(a.val_labels) if a.split == "val" else load_bosch_yaml(a.test_labels, FIRST, STEP)
gt = gt[gt["image"].isin(keys)].reset_index(drop=True)


# ---------------------------------------------------------------- inference helpers
def to_np(r):
    b = r.boxes
    return (b.xyxy.cpu().numpy().reshape(-1, 4), b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy())


def tile_grid(W, H):
    tw, th = int(np.ceil(W / a.grid * (1 + a.overlap))), int(np.ceil(H / a.grid * (1 + a.overlap)))
    tw, th = min(tw, W), min(th, H)
    pos = lambda full, t: [round(i * (full - t) / (a.grid - 1)) for i in range(a.grid)] if a.grid > 1 else [0]
    return [(x, y, tw, th) for y in pos(H, th) for x in pos(W, tw)]


def merge(b, c, s):
    """Greedy by confidence; drop a box whose intersection over the smaller box with a kept box >= 0.5."""
    keep = []
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    for i in np.argsort(-s):
        ok = True
        for j in keep:
            ix = max(0.0, min(b[i, 2], b[j, 2]) - max(b[i, 0], b[j, 0]))
            iy = max(0.0, min(b[i, 3], b[j, 3]) - max(b[i, 1], b[j, 1]))
            if ix * iy / max(min(area[i], area[j]), 1e-9) >= MERGE_IOS:
                ok = False
                break
        if ok:
            keep.append(i)
    return b[keep], c[keep], s[keep]


def predict_tiles(img, full):
    H, W = img.shape[:2]
    T = tile_grid(W, H)
    rs = model.predict([img[y:y + th, x:x + tw] for x, y, tw, th in T],
                       imgsz=a.imgsz, conf=a.conf, device=dev, verbose=False)
    B, C, S = [full[0]], [full[1]], [full[2]]
    for (x, y, tw, th), r in zip(T, rs):
        b, c, s = to_np(r)
        cut = (((x > 0) & (b[:, 0] <= EDGE)) | ((x + tw < W) & (b[:, 2] >= tw - EDGE)) |
               ((y > 0) & (b[:, 1] <= EDGE)) | ((y + th < H) & (b[:, 3] >= th - EDGE)))
        B.append(b[~cut] + [x, y, x, y]); C.append(c[~cut]); S.append(s[~cut])
    return merge(np.concatenate(B), np.concatenate(C), np.concatenate(S))


# ---------------------------------------------------------------- run both modes
rows = {"normal": [], "tiled": []}
times = {"normal": [], "tiled": []}
sync = lambda: torch.mps.synchronize() if dev == "mps" else torch.cuda.synchronize() if dev != "cpu" else None
warm = cv2.imread(str(frames[0][1]), cv2.IMREAD_COLOR)            # warm-up, not timed
predict_tiles(warm, to_np(model.predict(warm, imgsz=a.imgsz, conf=a.conf, device=dev, verbose=False)[0]))
print(f"device {dev} | frames {len(frames)} | GT boxes {len(gt)} | tiles {tile_grid(*warm.shape[1::-1])}")

t_start = time.time()
for i, (key, path) in enumerate(frames):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    sync(); t0 = time.perf_counter()
    full = to_np(model.predict(img, imgsz=a.imgsz, conf=a.conf, device=dev, verbose=False)[0])
    t1 = time.perf_counter()
    tiled = predict_tiles(img, full)
    sync(); t2 = time.perf_counter()
    times["normal"].append(t1 - t0); times["tiled"].append(t2 - t0)   # tiled = full frame + tiles
    for mode, (b, c, s) in (("normal", full), ("tiled", tiled)):
        rows[mode] += [[key, *np.round(bb, 3), classes[k], round(float(cf), 4)] for bb, k, cf in zip(b, c, s)]
    if (i + 1) % 200 == 0:
        print(f"{i + 1}/{len(frames)} frames, {time.time() - t_start:.0f} s")

# ---------------------------------------------------------------- evaluate (team protocol)
comp = []
for mode in ("normal", "tiled"):
    pred = pd.DataFrame(rows[mode], columns=["image", "x1", "y1", "x2", "y2", "class_name", "confidence"])
    pred.to_csv(out / f"predictions_{mode}.csv", index=False)
    res = evaluate(pred, gt, classes, dim="w")
    write(res, out / mode)
    for k in ("class_agnostic", "class_aware"):
        s = res[k]["summary"]
        r = dict(mode=mode, matching=k, **s,
                 f1=2 * s["precision"] * s["recall"] / max(s["precision"] + s["recall"], 1e-9))
        r.update({f"recall_{x.class_name}": x.recall for x in res[k]["by_class"].itertuples()})
        r.update({f"recall_{x.size_bin}": x.recall for x in res[k]["by_size"].itertuples()})
        r["ms_per_frame"] = 1000 * np.mean(times[mode])
        comp.append(r)
comp = pd.DataFrame(comp)
comp.to_csv(out / "comparison.csv", index=False)
info = (f"weights={a.weights} split={a.split} frames={len(frames)} GT={len(gt)} device={dev} imgsz={a.imgsz} "
        f"conf={a.conf}\ngrid={a.grid}x{a.grid} overlap={a.overlap} tiles={tile_grid(*warm.shape[1::-1])} "
        f"edge_drop={EDGE}px merge=greedy class-agnostic IoS>={MERGE_IOS}\n"
        f"time per frame (model + merge, image reading excluded): normal {1000 * np.mean(times['normal']):.1f} ms, "
        f"tiled {1000 * np.mean(times['tiled']):.1f} ms ({np.mean(times['tiled']) / np.mean(times['normal']):.1f}x)\n")
(out / "run_info.txt").write_text(info)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(comp.round(3).to_string(index=False))
print(info + f"Saved: {out}")
