"""95% bootstrap confidence intervals for the sign results, and paired intervals for differences
between models. No new predictions: the saved prediction CSVs of 06_evaluate.py are re-scored.

Why bootstrap: val and test have only about 220 images (313 / 323 boxes, some classes fewer than
40). A different set of images would give somewhat different numbers. The bootstrap estimates how
much: draw 218 images WITH replacement from the 218 test images (some twice, some not at all),
compute precision / recall on that sample, repeat 2000 times. The middle 95% of the 2000 values
is the 95% confidence interval.

Why per image (no blocks): MTSD images are independent street-level photos, not video frames,
so single images can be resampled (the traffic-light script uses blocks because neighbouring
video frames are nearly identical).

Paired: every model is scored on the SAME drawn images in each round, so the interval of a
difference (e.g. YOLO11s minus YOLO11n) reflects the models, not which images were drawn.
A difference whose interval does not contain 0 is unlikely to be chance (at the 95% level).

Matching is the same rule as 06_evaluate.py (conf 0.25 already applied, class-aware, greedy by
confidence, IoU >= 0.5). It is done once per image; each bootstrap round only adds up the
per-image TP / FP / GT counts. The script first prints the totals on the full set: they must
equal the numbers of 06_evaluate.py (check that the CSV rounding did not change any match).

Inputs:
  results/traffic_signs/train_<run>/predictions_<split>.csv   (from 06_evaluate.py)
  results/traffic_signs/handover/gt_<split>.csv, image_sizes.csv, splits/<split>.txt (from 08)

Usage (repo root, venv active):
  python src/traffic_signs/11_bootstrap_ci.py --split test --runs y11n_1280 y11s_1280
  python src/traffic_signs/11_bootstrap_ci.py --split val --runs y11n_1280 y11n_1280_noflip100 y11s_1280 y11n_1280_other
The first run is the reference; differences are (other run - reference).

Outputs: results/traffic_signs/bootstrap/ci_<split>.txt and ci_<split>.csv
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

RES = Path("results") / "traffic_signs"
HANDOVER = RES / "handover"
NAMES = ["stop", "yield", "speed_limit", "no_entry", "priority_road", "no_parking"]
SIZE_BINS = ["<10px", "10-20px", ">=20px"]
IMGSZ, IOU_T = 1280, 0.5


def size_bin(h_px):
    return "<10px" if h_px < 10 else "10-20px" if h_px < 20 else ">=20px"


def iou(box, boxes):
    """IoU between one box [x1,y1,x2,y2] and an array of boxes (N,4)."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (box[2] - box[0]) * (box[3] - box[1])
    area_b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area_a + area_b - inter + 1e-9)


def read_boxes(path, with_conf):
    """CSV in the common format -> {image: [(class_id, box, conf), ...]}."""
    out = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            box = [float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])]
            out[r["image"]].append((NAMES.index(r["class_name"]), box,
                                    float(r["confidence"]) if with_conf else 1.0))
    return out


# Count vector per image: tp[6], fp[6], gt[6], found[3 size bins], gt[3 size bins]
N_C, N_S = len(NAMES), len(SIZE_BINS)
TP, FP, GT, SF, SG = (slice(0, N_C), slice(N_C, 2 * N_C), slice(2 * N_C, 3 * N_C),
                      slice(3 * N_C, 3 * N_C + N_S), slice(3 * N_C + N_S, 3 * N_C + 2 * N_S))
N_COUNTS = 3 * N_C + 2 * N_S


def image_counts(preds, gts, scale):
    """Match one image (same rule as 06_evaluate.py) and return its count vector."""
    v = np.zeros(N_COUNTS, int)
    gt_cls = np.array([g[0] for g in gts], int)
    gt_box = np.array([g[1] for g in gts], float).reshape(-1, 4)
    used = np.zeros(len(gts), bool)
    for c, b, _ in sorted(preds, key=lambda p: -p[2]):
        same = (gt_cls == c) & ~used
        if same.any():
            ious = iou(b, gt_box); ious[~same] = 0; k = ious.argmax()
            if ious[k] >= IOU_T:
                used[k] = True; v[TP][c] += 1
                continue
        v[FP][c] += 1
    for k, (c, b, _) in enumerate(gts):
        v[GT][c] += 1
        s = SIZE_BINS.index(size_bin((b[3] - b[1]) * scale))
        v[SG][s] += 1; v[SF][s] += int(used[k])
    return v


def metrics(tot):
    """tot: summed count vectors, shape (..., N_COUNTS) -> dict name -> array (...)."""
    def div(a, b):
        return np.divide(a, b, out=np.full(np.shape(a), np.nan, float), where=np.asarray(b) > 0)
    tp, fp, gt = tot[..., TP], tot[..., FP], tot[..., GT]
    m = {}
    P = div(tp.sum(-1), tp.sum(-1) + fp.sum(-1)); R = div(tp.sum(-1), gt.sum(-1))
    m["all P"], m["all R"], m["all F1"] = P, R, div(2 * P * R, P + R)
    for i, n in enumerate(NAMES):
        m[f"{n} P"] = div(tp[..., i], tp[..., i] + fp[..., i])
        m[f"{n} R"] = div(tp[..., i], gt[..., i])
    for i, s in enumerate(SIZE_BINS):
        m[f"recall {s}"] = div(tot[..., SF][..., i], tot[..., SG][..., i])
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--runs", nargs="+", default=["y11n_1280", "y11s_1280"],
                   help="training run names; the first one is the reference")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    images = (HANDOVER / "splits" / f"{args.split}.txt").read_text().split()
    with open(HANDOVER / "image_sizes.csv", newline="") as f:
        scale = {r["image"]: IMGSZ / max(int(r["width"]), int(r["height"])) for r in csv.DictReader(f)}
    gts = read_boxes(HANDOVER / f"gt_{args.split}.csv", with_conf=False)

    # counts[run] has shape (n_images, N_COUNTS)
    counts = {}
    for run in args.runs:
        preds = read_boxes(RES / f"train_{run}" / f"predictions_{args.split}.csv", with_conf=True)
        counts[run] = np.array([image_counts(preds[im], gts[im], scale[im]) for im in images])

    lines = [f"Split: {args.split} | images: {len(images)} | bootstrap rounds: {args.n_boot} "
             f"| seed: {args.seed}",
             "Resampling unit: image (with replacement). Matching: conf 0.25, IoU>=0.5, class-aware.",
             "Check: totals on the full set must equal 06_evaluate.py:"]
    for run, c in counts.items():
        t = c.sum(0)
        lines.append(f"  {run:22s} TP {t[TP].sum()}  FP {t[FP].sum()}  GT {t[GT].sum()}")

    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, len(images), size=(args.n_boot, len(images)))   # same draws for all runs
    point = {run: metrics(c.sum(0)) for run, c in counts.items()}
    boot = {run: metrics(c[idx].sum(1)) for run, c in counts.items()}    # (n_boot,) per metric

    def ci(x):
        return np.nanpercentile(x, 2.5), np.nanpercentile(x, 97.5)

    rows = []
    for run in args.runs:
        lines.append(f"\n=== {run}: value [95% CI] ===")
        for k in point[run]:
            lo, hi = ci(boot[run][k])
            lines.append(f"  {k:20s} {point[run][k]:.3f}  [{lo:.3f}, {hi:.3f}]")
            rows.append([args.split, run, k, f"{point[run][k]:.4f}", f"{lo:.4f}", f"{hi:.4f}", ""])
    ref = args.runs[0]
    for run in args.runs[1:]:
        lines.append(f"\n=== difference {run} - {ref}: value [95% CI]  (* = CI excludes 0) ===")
        for k in point[run]:
            d = boot[run][k] - boot[ref][k]
            lo, hi = ci(d)
            star = "*" if lo > 0 or hi < 0 else ""
            lines.append(f"  {k:20s} {point[run][k] - point[ref][k]:+.3f}  [{lo:+.3f}, {hi:+.3f}] {star}")
            rows.append([args.split, f"{run} - {ref}", k, f"{point[run][k] - point[ref][k]:.4f}",
                         f"{lo:.4f}", f"{hi:.4f}", star])

    text = "\n".join(lines)
    print(text)
    out_dir = RES / "bootstrap"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"ci_{args.split}.txt").write_text(text + "\n")
    with open(out_dir / f"ci_{args.split}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "model", "metric", "value", "ci_low", "ci_high", "excludes_0"])
        w.writerows(rows)
    print(f"\nSaved {out_dir / f'ci_{args.split}.txt'} and .csv")


if __name__ == "__main__":
    main()
