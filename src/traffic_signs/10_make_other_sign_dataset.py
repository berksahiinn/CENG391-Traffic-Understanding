"""Build a copy of the sign dataset with one extra class, other_sign (task 2.6).

Idea: MTSD annotates many signs that are not one of our 6 classes (other-sign, no-stopping,
warning signs, ...). In C:\\data\\signs_yolo they are unlabeled, so the detector learns them as
background and sometimes predicts them as speed_limit or no_parking. Here every such sign
becomes class 6 "other_sign", so the detector can learn "a sign, but not one of ours".

Only the labels change. The images and the split are exactly the same as in C:\\data\\signs_yolo
(split lists from results/traffic_signs/handover/splits/), and the 6 original classes are copied
unchanged from the old label files. The old dataset is not modified.

Images are hard links to the files in C:\\data\\signs_yolo (no extra disk space). If a hard link
is not possible, the image is copied.

Output: C:\\data\\signs_yolo_other\\{images,labels}\\{train,val,test}, data.yaml (7 classes),
and results/traffic_signs/other_sign_dataset_counts.csv.

Usage (repo root, venv active):
  python src/traffic_signs/10_make_other_sign_dataset.py
"""
import csv
import json
import os
import re
import shutil
from collections import Counter
from pathlib import Path

OLD_DIR = Path(r"C:\data\signs_yolo")
NEW_DIR = Path(r"C:\data\signs_yolo_other")
ANN_DIR = Path(r"C:\data\mtsd_ann\mtsd_v2_fully_annotated\annotations")
CLASS_MAP = Path("src/traffic_signs/class_map.yaml")
SPLIT_DIR = Path("results/traffic_signs/handover/splits")
COUNTS_CSV = Path("results/traffic_signs/other_sign_dataset_counts.csv")
NAMES = ["stop", "yield", "speed_limit", "no_entry", "priority_road", "no_parking", "other_sign"]
OTHER_ID = 6

# MTSD label prefixes of our 6 classes (same rules as 02_convert_to_yolo.py)
RULES = re.findall(r'^\s*"([^"]+)":\s*\d+', CLASS_MAP.read_text(encoding="utf-8"), re.M)


def is_target(label):
    return any(label.startswith(prefix) for prefix in RULES)


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy(src, dst)


def main():
    if NEW_DIR.exists():
        raise SystemExit(f"{NEW_DIR} already exists. Delete it first if you want to rebuild it.")

    rows = []
    for split in ["train", "val", "test"]:
        (NEW_DIR / "images" / split).mkdir(parents=True)
        (NEW_DIR / "labels" / split).mkdir(parents=True)
        images = [l.strip() for l in (SPLIT_DIR / f"{split}.txt").read_text().splitlines() if l.strip()]
        counts = Counter()
        families = Counter()
        for img_name in images:
            stem = Path(img_name).stem
            link_or_copy(OLD_DIR / "images" / split / img_name, NEW_DIR / "images" / split / img_name)

            # 6 original classes: copied unchanged
            lines = (OLD_DIR / "labels" / split / f"{stem}.txt").read_text().split()
            lines = [" ".join(lines[i:i + 5]) for i in range(0, len(lines), 5)]
            for ln in lines:
                counts[int(ln.split()[0])] += 1

            # every other annotated MTSD sign becomes other_sign
            data = json.loads((ANN_DIR / f"{stem}.json").read_text(encoding="utf-8"))
            W, H = data["width"], data["height"]
            for obj in data["objects"]:
                if is_target(obj["label"]):
                    continue
                b = obj["bbox"]
                x1, y1 = max(0.0, b["xmin"]), max(0.0, b["ymin"])
                x2, y2 = min(float(W), b["xmax"]), min(float(H), b["ymax"])
                if x2 <= x1 or y2 <= y1:
                    continue
                lines.append(f"{OTHER_ID} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                             f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
                counts[OTHER_ID] += 1
                families[obj["label"].split("--")[0]] += 1

            (NEW_DIR / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")

        rows.append([split, len(images)] + [counts[c] for c in range(len(NAMES))])
        print(f"{split}: {len(images)} images, boxes per class "
              + ", ".join(f"{NAMES[c]} {counts[c]}" for c in range(len(NAMES))))
        print(f"   other_sign by MTSD family: {dict(families.most_common())}")

    with open(NEW_DIR / "data.yaml", "w", encoding="utf-8") as f:
        f.write(f"path: {NEW_DIR.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n")
        for i, n in enumerate(NAMES):
            f.write(f"  {i}: {n}\n")

    with open(COUNTS_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "n_images"] + NAMES)
        w.writerows(rows)
    print(f"Wrote {NEW_DIR} and {COUNTS_CSV}")


if __name__ == "__main__":
    main()
