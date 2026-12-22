"""95% confidence intervals for the light results (block bootstrap), and paired intervals for the
differences between settings. No new predictions: the saved prediction files are re-scored.

Why blocks: neighbouring frames of a sequence are nearly identical, so resampling single frames would
give intervals that are too narrow. Frames are put in time order and cut into blocks of consecutive
frames; each bootstrap sample draws blocks with replacement. Paired: both settings of a comparison
use the same drawn blocks, so the interval of the difference only reflects the data, not luck.

Matching is per image (team evaluation: conf 0.25, IoU 0.5, greedy), so it is done once; every
bootstrap sample just adds up the per-image TP / FP / GT counts of its frames.
  val : JPEG val set (865 images, 2 sequences), models v1 / v2 / v3, blocks of 20 frames
        (predictions from class_thresholds.py: datasets/traffic_lights_eval/pred_val_conf005_<tag>)
  test: Bosch test (8,334 frames), v1 vs v3 on PNG and v3 PNG vs v3 video, blocks of 50 frames
A difference whose interval does not contain 0 is unlikely to be chance (at the 95% level)."""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from evaluation import load_yolo_txt, load_bosch_yaml, match, LIGHT_CLASSES

ap = argparse.ArgumentParser()
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--block-val", type=int, default=20)
ap.add_argument("--block-test", type=int, default=50)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
OUT = Path("results/traffic_lights/bootstrap")
OUT.mkdir(parents=True, exist_ok=True)
CL = list(LIGHT_CLASSES.values())
rng = np.random.default_rng(a.seed)


def counts(pred, gt, images, aware):
    """Per-image counts: TP, FP, GT and per-class GT / found (recall), in the given image order."""
    p, g = match(pred, gt, class_aware=aware)
    c = pd.DataFrame(index=pd.Index(images, name="image"))
    c["tp"] = g.groupby("image")["matched"].sum()
    c["gt"] = g.groupby("image").size()
    c["pred"] = p.groupby("image").size()
    for k in CL:
        gk = g[g["class_name"] == k]
        c[f"gt_{k}"] = gk.groupby("image").size()
        c[f"tp_{k}"] = gk.groupby("image")["matched"].sum()
    c = c.fillna(0)
    c["fp"] = c["pred"] - c["tp"]
    return c.drop(columns="pred").to_numpy(float), list(c.drop(columns="pred").columns)


def metrics(s, cols):
    """Metrics from summed counts (works on one row or on many bootstrap rows)."""
    i = {k: n for n, k in enumerate(cols)}
    tp, fp, g = s[..., i["tp"]], s[..., i["fp"]], s[..., i["gt"]]
    P = tp / np.maximum(tp + fp, 1); R = tp / np.maximum(g, 1)
    out = {"precision": P, "recall": R, "f1": 2 * P * R / np.maximum(P + R, 1e-9)}
    for k in ("yellow", "off"):
        out[f"recall_{k}"] = s[..., i[f"tp_{k}"]] / np.maximum(s[..., i[f"gt_{k}"]], 1)
    return out


def block_samples(n_frames, block):
    starts = np.arange(0, n_frames, block)
    blocks = [np.arange(s, min(s + block, n_frames)) for s in starts]
    draws = rng.integers(0, len(blocks), size=(a.n_boot, len(blocks)))
    return blocks, draws


def boot(mats, cols, block, names):
    """mats: {setting: per-image count matrix (same image order)}. Returns rows of point + CI."""
    blocks, draws = block_samples(len(next(iter(mats.values()))), block)
    B = np.stack([np.stack([m[b].sum(0) for b in blocks]) for m in mats.values()])   # settings x blocks x cols
    sums = B[:, draws].sum(2)                                                          # settings x boot x cols
    res, rows = {}, []
    for j, name in enumerate(mats):
        point, bs = metrics(mats[name].sum(0), cols), metrics(sums[j], cols)
        res[name] = bs
        for m in point:
            lo, hi = np.percentile(bs[m], [2.5, 97.5])
            rows.append(dict(setting=name, metric=m, value=point[m], ci_low=lo, ci_high=hi))
    for x, y in names:                                     # paired differences x - y
        px, py = metrics(mats[x].sum(0), cols), metrics(mats[y].sum(0), cols)
        for m in px:
            d = res[x][m] - res[y][m]
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append(dict(setting=f"{x} - {y}", metric=m, value=px[m] - py[m], ci_low=lo, ci_high=hi,
                             significant=bool(lo > 0 or hi < 0)))
    return rows


# ------------------------------------------------------------------ validation (v1 / v2 / v3, JPEG)
lbl = Path("datasets/bosch_yolo/labels/val")
order = lambda s: (s.rsplit("_", 1)[0], int(s.rsplit("_", 1)[1]))   # (sequence, frame number) = time order
val_imgs = sorted((p.stem for p in lbl.glob("*.txt")), key=order)
gt_val = load_yolo_txt(lbl)
all_rows = []
for aware in (True, False):
    mats, cols = {}, None
    for tag in ("v1", "v2", "v3"):
        d = Path(f"datasets/traffic_lights_eval/pred_val_conf005_{tag}_jpg")
        if not d.exists():
            print(f"skip {tag}: {d} not found"); continue
        mats[tag], cols = counts(load_yolo_txt(d), gt_val, val_imgs, aware)
    pairs = [p for p in (("v3", "v1"), ("v3", "v2"), ("v2", "v1")) if p[0] in mats and p[1] in mats]
    for r in boot(mats, cols, a.block_val, pairs):
        all_rows.append(dict(split="val", matching="class_aware" if aware else "class_agnostic", **r))

# ------------------------------------------------------------------ test (frame order = time order)
gt_test = load_bosch_yaml("datasets/bosch_test/test.yaml")
frames = [str(i) for i in range(8334)]
def video_csv(path):
    df = pd.read_csv(path)
    df = df[df["source"] == "light"]
    return df.assign(image=df["frame_index"].astype(str))[["image", "x1", "y1", "x2", "y2", "class_name", "confidence"]]
test_runs = {"v1_png": "results/traffic_lights/bosch_test_png_v1/detections.csv",
             "v3_png": "results/traffic_lights/bosch_test_png_v3/detections.csv",
             "v3_video": "results/video_pipeline/bosch_v3_detect/detections.csv"}
for aware in (True, False):
    mats, cols = {}, None
    for name, path in test_runs.items():
        mats[name], cols = counts(video_csv(path), gt_test, frames, aware)
    for r in boot(mats, cols, a.block_test, [("v3_png", "v1_png"), ("v3_png", "v3_video")]):
        all_rows.append(dict(split="test", matching="class_aware" if aware else "class_agnostic", **r))

table = pd.DataFrame(all_rows)
table.to_csv(OUT / "bootstrap_ci.csv", index=False)
(OUT / "run_info.txt").write_text(f"n_boot={a.n_boot} block_val={a.block_val} block_test={a.block_test} seed={a.seed} "
                                  f"conf=0.25 IoU=0.5 (team evaluation)\n")
show = table[table["metric"].isin(["precision", "recall", "f1", "recall_yellow", "recall_off"])].copy()
show["95% CI"] = show.apply(lambda r: f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}]" if " - " in r.setting
                            else f"[{r.ci_low:.3f}, {r.ci_high:.3f}]", axis=1)
show["sig"] = show.get("significant").map({True: "*", False: ""}).fillna("")
pd.set_option("display.width", 200)
for (sp, mt), g in show.groupby(["split", "matching"], sort=False):
    print(f"\n=== {sp} | {mt} ===")
    print(g[["setting", "metric", "value", "95% CI", "sig"]].round(3).to_string(index=False))
print(f"\nSaved: {OUT / 'bootstrap_ci.csv'}  (* = 95% interval of the difference excludes 0)")
