"""Tiling (sliced inference) with SAHI for small traffic signs. No training needed.

Idea: normally the whole image (about 4160x3120) is shrunk to 1280 px, so a small sign
becomes even smaller. With tiling, the ORIGINAL image is cut into overlapping 1280x1280
tiles and every tile is given to the model without shrinking, so a sign looks about
3 times bigger to the model. SAHI then merges the boxes of all tiles.

Every image is processed in two modes with the same model and the same code:
  normal : the whole image at once (same as 06_evaluate.py)
  tiled  : all tiles + one pass on the whole image (perform_standard_pred=True),
           so large signs that are cut by tile borders are still found
Both modes use the same evaluation rule as 06_evaluate.py (conf 0.25, IoU >= 0.5,
class must be correct, recall by GT box height at model input). Time per image is
measured for both modes (GPU synchronised), so the cost of tiling is visible.

Usage (repo root, venv active; install once with: pip install sahi):
  quick test on 5 images:  python src/traffic_signs/09_tiling_sahi.py --limit 5
  full validation split:   python src/traffic_signs/09_tiling_sahi.py

Outputs in results/traffic_signs/tiling_<run>/:
  metrics_<split>.txt                      metrics of both modes + settings + time
  predictions_<mode>_<split>.csv           predictions (common detection format)
"""
import argparse
import csv
import importlib.util
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import sahi
import torch
from sahi import AutoDetectionModel
from sahi.predict import get_prediction, get_sliced_prediction

# Reuse the data paths, class names and matching helpers of 06_evaluate.py,
# so both scripts evaluate in exactly the same way.
_spec = importlib.util.spec_from_file_location("evaluate06", Path(__file__).parent / "06_evaluate.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

POSTPROCESS = dict(postprocess_type="GREEDYNMM", postprocess_match_metric="IOS",
                   postprocess_match_threshold=0.5, postprocess_class_agnostic=False)


def predict(mode, model, img_rgb, args):
    """Return (boxes Nx4, classes N, scores N) for one RGB image."""
    if mode == "normal":
        res = get_prediction(img_rgb, model, verbose=0)
    else:
        res = get_sliced_prediction(img_rgb, model, slice_height=args.slice, slice_width=args.slice,
                                    overlap_height_ratio=args.overlap, overlap_width_ratio=args.overlap,
                                    perform_standard_pred=True, verbose=0, **POSTPROCESS)
    preds = res.object_prediction_list
    boxes = np.array([[p.bbox.minx, p.bbox.miny, p.bbox.maxx, p.bbox.maxy] for p in preds]).reshape(-1, 4)
    classes = np.array([p.category.id for p in preds], dtype=int)
    scores = np.array([p.score.value for p in preds])
    return boxes, classes, scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="y11n_1280", help="training run whose best.pt is used")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--slice", type=int, default=1280, help="tile size in original pixels")
    p.add_argument("--overlap", type=float, default=0.2, help="overlap between tiles (0-1)")
    p.add_argument("--limit", type=int, default=0, help="only the first N images (0 = all), for testing")
    args = p.parse_args()

    weights = Path("runs") / "traffic_signs" / args.run / "weights" / "best.pt"
    out_dir = Path("results") / "traffic_signs" / f"tiling_{args.run}"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = AutoDetectionModel.from_pretrained(model_type="ultralytics", model_path=str(weights),
                                               confidence_threshold=ev.CONF, image_size=ev.IMGSZ,
                                               device=device)

    img_paths = sorted((ev.DATA_DIR / "images" / args.split).glob("*.jpg"))
    if args.limit:
        img_paths = img_paths[:args.limit]
    modes = ["normal", "tiled"]
    stats = {m: dict(tp=np.zeros(len(ev.NAMES), int), fp=np.zeros(len(ev.NAMES), int),
                     size={b: [0, 0] for b in ev.SIZE_BINS}, times=[], rows=[]) for m in modes}
    n_gt = np.zeros(len(ev.NAMES), int)

    # Warm-up (not timed): the first GPU call is always slow
    warm = cv2.cvtColor(cv2.imread(str(img_paths[0])), cv2.COLOR_BGR2RGB)
    for m in modes:
        predict(m, model, warm, args)

    for frame_index, path in enumerate(img_paths):
        img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        scale = ev.IMGSZ / max(W, H)               # original px -> model input px (normal mode)
        gt = ev.read_gt(ev.DATA_DIR / "labels" / args.split / (path.stem + ".txt"), W, H)
        for g in gt:
            n_gt[int(g[0])] += 1
        for m in modes:
            S = stats[m]
            if device != "cpu":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            boxes, classes, scores = predict(m, model, img, args)
            if device != "cpu":
                torch.cuda.synchronize()
            S["times"].append(time.perf_counter() - t0)

            # Same class-aware greedy matching as 06_evaluate.py (highest confidence first)
            order = np.argsort(-scores)
            used = np.zeros(len(gt), bool)
            for b, c, s in zip(boxes[order], classes[order], scores[order]):
                S["rows"].append([frame_index, path.name, f"{b[0]:.1f}", f"{b[1]:.1f}",
                                  f"{b[2]:.1f}", f"{b[3]:.1f}", ev.NAMES[c], f"{s:.4f}"])
                same = (gt[:, 0] == c) & ~used if len(gt) else np.zeros(0, bool)
                if same.any():
                    ious = ev.iou(b, gt[:, 1:]); ious[~same] = 0; k = ious.argmax()
                    if ious[k] >= ev.IOU_T:
                        used[k] = True; S["tp"][c] += 1
                        continue
                S["fp"][c] += 1
            for k, g in enumerate(gt):
                sb = ev.size_bin((g[4] - g[2]) * scale)
                S["size"][sb][0] += int(used[k]); S["size"][sb][1] += 1
        print(f"{frame_index + 1}/{len(img_paths)} {path.name}: "
              + ", ".join(f"{m} {stats[m]['times'][-1] * 1000:.0f} ms" for m in modes))

    gpu = torch.cuda.get_device_name(0) if device != "cpu" else platform.processor()
    lines = [f"Model: {weights} | split: {args.split} | images: {len(img_paths)}",
             f"Device: {gpu} | sahi {sahi.__version__} | torch {torch.__version__}",
             f"conf={ev.CONF}, IoU>={ev.IOU_T}, class-aware | imgsz={ev.IMGSZ}",
             f"Tiled: slice {args.slice}x{args.slice} original px, overlap {args.overlap}, "
             f"perform_standard_pred=True, merge: {POSTPROCESS}",
             "Time: wall-clock per image incl. SAHI pre/post-processing, GPU synchronised, "
             "image reading not included, first image used for warm-up"]
    for m in modes:
        S = stats[m]
        lines += [f"\n=== {m} ===",
                  f"Mean time per image: {np.mean(S['times']) * 1000:.0f} ms",
                  f"{'class':14s} {'P':>6s} {'R':>6s} {'TP':>4s} {'FP':>4s} {'GT':>4s}"]
        for c in list(range(len(ev.NAMES))) + ["all"]:
            t = S["tp"].sum() if c == "all" else S["tp"][c]
            f_ = S["fp"].sum() if c == "all" else S["fp"][c]
            g = n_gt.sum() if c == "all" else n_gt[c]
            name = "all" if c == "all" else ev.NAMES[c]
            lines.append(f"{name:14s} {t / max(t + f_, 1):6.3f} {t / max(g, 1):6.3f} {t:4d} {f_:4d} {g:4d}")
        lines.append("Recall by GT height at model input (normal-mode scale, all classes):")
        for b in ev.SIZE_BINS:
            a, n = S["size"][b]
            lines.append(f"   {b:8s} {a / max(n, 1):.3f}  ({a}/{n})")
        with open(out_dir / f"predictions_{m}_{args.split}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame_index", "image", "x1", "y1", "x2", "y2", "class_name", "confidence"])
            w.writerows(S["rows"])
    ratio = np.mean(stats["tiled"]["times"]) / np.mean(stats["normal"]["times"])
    lines.append(f"\nTiled is {ratio:.1f}x slower than normal per image.")

    txt = "\n".join(lines)
    print(txt)
    suffix = f"_first{args.limit}" if args.limit else ""
    (out_dir / f"metrics_{args.split}{suffix}.txt").write_text(txt + "\n")
    print(f"\nSaved metrics and predictions to {out_dir}")


if __name__ == "__main__":
    main()
