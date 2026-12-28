# Final numbers for the report (Person 4)

Use only these numbers in the final report, and cite the file next to each one. Protocol everywhere:
conf 0.25, IoU 0.5, greedy matching; **agnostic** = was the object found, **aware** = found with the right class.
Final models (chosen on val only, tested once): lights **v3 = YOLO11s**, signs **YOLO11s** (`y11s_1280`).
Status on 28 Dec 2026: every source file below is on main (PRs #15-#21 merged), except the IoU 0.3 check
under section 3 (`*_iou03/` folders of the final models), which is on the `evaluation` branch until its next PR.
mAP50 values come from the model owners' Ultralytics `model.val()` runs; Person 4 did not recompute them
(the val images are not on Person 4's machine), but P/R at conf 0.25 on the same val sets were reproduced exactly.
mAP50 is measured on val, where the models were selected, so it is slightly optimistic; do not put it in one
table with the conf 0.25 test numbers as if they were comparable.

## 1. Traffic lights, v3

| Number | Value | Source file |
|---|---|---|
| val, agnostic P / R | 0.854 / 0.755 (TP 1325, FP 226, FN 431 of 1756) | `results/metrics/size_min/lights_v3_val/summary.csv` |
| val, aware P / R / F1 | 0.826 / 0.729 / 0.775 | same file; F1: `results/traffic_lights/seed_summary.csv` |
| val, 3 seeds (aware F1 mean ± std) | 0.774 ± 0.001 | `results/traffic_lights/seed_summary.csv` |
| Bosch test PNG, agnostic P / R | 0.876 / 0.845 (TP 11400, FP 1621 of 13486) | `results/metrics/lights_png_bosch_test_v3/summary.csv` |
| Bosch test PNG, aware P / R | 0.873 / 0.843 | same |
| Bosch test PNG, classification accuracy (state correct among found lights) | 0.997 (11363/11400); per true state red 1.000, yellow 0.934, green 1.000, off 0.000 (26 found, all with a colour) | `results/metrics/lights_png_bosch_test_v3/classification_accuracy.csv` |
| val, classification accuracy | 0.965 (1278/1325) | `results/metrics/size_min/lights_v3_val/classification_accuracy.csv` |
| Bosch test PNG, recall by width <10 / 10-20 / >=20 px | 0.788 (6796/8624) / 0.949 / 0.930 | `.../lights_png_bosch_test_v3/recall_by_size_class_agnostic.csv` |
| Bosch test PNG, recall occluded / not occluded | 0.534 (1114/2088) / 0.902 | `.../lights_png_bosch_test_v3/recall_by_occlusion_class_agnostic.csv` |
| `off` lights with the right state (test PNG) | 0 of 442 | `results/traffic_lights/video_v3/comparison.csv` (recall_off, aware) |
| val occlusion (supporting only, n=61) | 0.230 (14/61) vs 0.773 not occluded | `results/metrics/lights_v3_val_occlusion/` |
| v1 -> v3 on the Bosch test video, agnostic recall | 0.730 -> 0.848; <10 px 0.622 -> 0.788 | `results/metrics/lights_video_bosch_test_detect/`, `.../lights_video_bosch_v3_detect/` |
| val mAP50 / mAP50-95 (Ultralytics `model.val()`, conf 0.001) | 0.557 / 0.300; per class red 0.821, yellow 0.523, green 0.788, off 0.095 | `results/traffic_lights/ultralytics_val/metrics_ultralytics_val_v3.txt` |
| val mAP50, 3 seeds / v1 / v2 | 0.556 ± 0.001 / 0.533 / 0.528 | `results/traffic_lights/ultralytics_val/summary.csv` |

## 2. Traffic signs, YOLO11s

| Number | Value | Source file |
|---|---|---|
| test, aware P / R | 0.676 / 0.718 (TP 232, FP 111, FN 91 of 323) | `results/metrics/size_min/signs_y11s_test/summary.csv`; same in `results/traffic_signs/train_y11s_1280/metrics_conf025_test.txt` |
| test, agnostic P / R | 0.694 / 0.737 (TP 238) | same |
| test, classification accuracy | 0.971 (231/238) | `.../signs_y11s_test/classification_accuracy.csv` |
| val, aware P / R | 0.738 / 0.728 | `.../signs_y11s_val/summary.csv` |
| test, mAP50 / mAP50-95 (Ultralytics) | 0.735 / 0.527 | `results/traffic_signs/train_y11s_1280/metrics_ultralytics_test.txt` |

## 3. Common size definition min(w, h) at model input (class-agnostic recall)

Figure: `results/metrics/figures/recall_by_common_size.{png,pdf}`.

| Model / set | <10 px | 10-20 px | >=20 px | Source |
|---|---|---|---|---|
| Lights v3 / Bosch test PNG | 0.788 (6796/8624) | 0.948 (4208/4437) | 0.932 (396/425) | `size_min/lights_v3_test_png/` |
| Signs YOLO11s / test | 0.398 (33/83) | 0.782 (93/119) | 0.926 (112/121) | `size_min/signs_y11s_test/` |
| Signs YOLO11n (first model) / test | 0.241 (20/83) | 0.689 (82/119) | 0.893 (108/121) | `size_min/signs_test/` |

Write under the figure: same definition, but different datasets and models, so it is not a "which task is easier" comparison.

**IoU sensitivity check with the final models** (IoU 0.3 instead of 0.5; NOT the protocol, only shows how many
errors are near misses; class-agnostic, size = min(w, h); IoU 0.5 values from `size_min/`, IoU 0.3 from `*_iou03/`):

| Model / set | TP (0.5 -> 0.3) | FP (0.5 -> 0.3) | Found <10 px (0.5 -> 0.3) | Source (IoU 0.3) |
|---|---|---|---|---|
| Lights v3 / val | 1325 -> 1400 | 226 -> 151 | 643 -> 712 of 1013 | `results/metrics/lights_v3_val_iou03/` |
| Signs YOLO11s / val | 229 -> 231 | 80 -> 78 | 34 -> 34 of 87 | `results/metrics/signs_y11s_val_iou03/` |
| Signs YOLO11s / test | 238 -> 240 | 105 -> 103 | 33 -> 34 of 83 | `results/metrics/signs_y11s_test_iou03/` |

Same conclusion as with the first models: signs almost unchanged (small signs are not detected at all); for
lights, 75 of the 226 FPs (one third) lie on a real light with IoU 0.3-0.5, and 301 of the 1013 lights below
10 px are still missed at IoU 0.3. The v3 val predictions come from a CSV rounded to 0.1 px (v1 used the
6-decimal txt); both IoU columns use the same file, so the comparison is consistent.

## 4. Video pipeline and tracking (Bosch test video, lights v3)

| Number | Value | Source file |
|---|---|---|
| detect, agnostic P / R | 0.833 / 0.848 (TP 11436, FP 2285) | `results/metrics/lights_video_bosch_v3_detect/summary.csv` |
| track (confirmed tracks only), agnostic P / R | 0.913 / 0.740 (TP 9979, FP 956) | `.../lights_video_bosch_v3_track_raw/summary.csv` |
| correct-state boxes, raw vs smoothed (N=5) | 9956 vs 9913 | `.../lights_video_bosch_v3_track_{raw,smooth5}/summary.csv` |
| track buffer 30 frames, agnostic TP / FP | 9981 / 964 (almost no change) | `.../lights_video_bosch_v3_track_buf30_raw/summary.csv` |
| colour changes raw -> smoothed | 32 -> 25 (real 23 -> 21, error 8 -> 3, unlabelled 1 -> 1) | `results/metrics/tracks_bosch_v3/summary.csv` |
| one-box flicker (A->B->A) raw -> smoothed | 4 -> 0 | same (also Zümra's `results/traffic_lights/smoothing_sweep/sweep.csv`) |
| delay at true changes raw -> smoothed | 0 -> 1.6 frames mean, max 2 (about 0.13 s at 15 fps) | same |
| wrong-colour boxes raw -> smoothed | 23 -> 66 (51 within 3 frames after a true change) | same |
| tracks / with gaps / longest gap | 205 / 71 / 22 frames | `results/metrics/tracks_bosch_v3/tracks.csv` |

Careful with wording: "32 -> 25" are **all** colour changes, not flicker. Flicker is 4 -> 0.
N=5 was fixed before any result; Zümra's sweep was run on the test sequence and is only a sensitivity check.

## 5. Sign tracking on the labelled Kraków clip (600 frames, 3 signs, 451 boxes)

| MOTA | MOTP (mean IoU) | IDF1 | ID switches | FP | misses | Source |
|---|---|---|---|---|---|---|
| 0.601 | 0.671 | 0.789 | 0 | 66 | 114 | `results/metrics/mot_krakow_signs/summary.csv` |

Only 3 signs: write it as a sanity check, not a benchmark.

## 6. Speed (final models, both together, imgsz 1280, batch 1)

| Number | Machine | Covers | Source |
|---|---|---|---|
| **21.1 FPS** (47.4 ms/frame), Kraków clip | Apple M3 Pro, MPS (Person 4) | decode + both models + tracking; no drawing / writing | `results/metrics/speed/m3pro_mps_final_track/summary.txt` |
| 21.3 FPS (47.0 ms/frame), Kraków clip | Apple M3 Pro, MPS (Person 4) | same, without tracking | `results/metrics/speed/m3pro_mps_final/summary.txt` |
| **35.3 FPS** Kraków / **38.0 FPS** Bosch, with tracking | RTX 4070 Laptop GPU, CUDA (Ege) | decode + both models + tracking + drawing + video writing | `results/video_pipeline/speed_rtx4070/{krakow_final_track,bosch_v3_track}.txt` |
| 36.3 FPS Kraków / 39.4 FPS Bosch, no tracking | RTX 4070 Laptop GPU, CUDA (Ege) | same, without tracking | `results/video_pipeline/speed_rtx4070/{krakow_final_detect,bosch_v3_detect}.txt` |
| first models (YOLO11n): 41.2 FPS | Apple M3 Pro, MPS (Person 4) | decode + both models + tracking | `results/metrics/speed/m3pro_mps_track/summary.txt` |

Always say what a speed number covers and on which machine; the M3 Pro and RTX 4070 numbers measure different things
(ours excludes drawing and writing), so do not rank the machines with them. Final models (YOLO11s) take about twice as
long per model as the first ones (YOLO11n). Do NOT use Ege's MacBook Air M4 numbers for the final models (6.2 / 5.2 FPS
on Bosch): fanless laptop with other apps open, not a controlled measurement (Ege's note in `src/video_pipeline/README.md`).

## 7. Synthetic degradations (Bosch test video, lights v3, detect only, class-agnostic)

Copies made by Person 4 (`src/evaluation/degrade_video.py`, ffmpeg, all re-encoded with libx264 crf 18), runs by Ege
(`results/video_pipeline/bosch_deg_<name>/`, Apple M4), scores by Person 4. Table: `results/metrics/degradation/table.csv`;
figure: `results/metrics/figures/degradation_bosch_v3.{png,pdf}`.

| Copy | ffmpeg filter | Precision | Recall | <10 px recall | occluded recall | FP |
|---|---|---|---|---|---|---|
| reference | none (re-encoded only) | 0.836 | 0.843 | 0.781 | 0.522 | 2223 |
| dim | `eq=brightness=-0.175:contrast=0.6` | 0.833 | 0.837 | 0.776 | 0.526 | 2255 |
| dark | `eq=brightness=-0.25:contrast=0.8` | 0.668 | 0.659 | 0.562 | 0.261 | 4422 |
| gamma 0.6 | `eq=gamma=0.6` | 0.685 | 0.753 | 0.679 | 0.382 | 4675 |
| gamma 1.6 | `eq=gamma=1.6` | 0.894 | 0.794 | 0.725 | 0.416 | 1274 |
| blur σ=1.5 | `gblur=sigma=1.5` | 0.838 | 0.670 | 0.533 | 0.199 | 1749 |
| blur σ=3 | `gblur=sigma=3` | 0.755 | 0.403 | 0.232 | 0.041 | 1769 |
| noise 20 | `noise=alls=20:allf=t:all_seed=42` | 0.959 | 0.024 | 0.017 | 0.001 | 14 |

* Compare each copy with `reference`, not with the original video: re-encoding alone moves recall 0.848 -> 0.843.
* Blur hurts small lights most (<10 px: 0.781 -> 0.232 at σ=3); with blur the model also calls more non-lights `off`
  (off FPs 104 -> 229 -> 468, `degradation/<name>/confusion_matrix.csv`).
* noise 20 makes the model almost blind (328 of 13486 lights found). Checked independently by Person 4 on its own copy
  of the video (20 sample frames: 23 boxes on reference, 2 on noise 20), so it is not a broken file. Its high precision
  only means that it draws almost no boxes.
* These are simulated conditions on an already compressed video, not real night, glare or motion blur.

## 8. Traffic signs: experiments on val and uncertainty (added by Person 2)

All runs below were compared with the first model YOLO11n (`y11n_1280`) on **val only** (217 images, 313 boxes),
before the final model was chosen; the test set was not used for any of them. conf 0.25, IoU 0.5, **class-aware**.
Size bins here are Person 2's definition: **box height** at model input (not min(w,h) of section 3).

| Experiment (val) | P / R (TP, FP) | Ultralytics mAP50 / mAP50-95 | Decision | Source |
|---|---|---|---|---|
| YOLO11n, flip 0.5 (reference) | 0.754 / 0.626 (196, 64) | 0.689 / 0.507 | first model | `results/traffic_signs/train_y11n_1280/metrics_conf025.txt`, `metrics_ultralytics.txt` |
| YOLO11n, no horizontal flip | 0.687 / 0.623 (195, 89); stop P 0.449 (FP 27 vs 5) | 0.679 / 0.500 | not adopted | `results/traffic_signs/train_y11n_1280_noflip100/` |
| YOLO11n + extra class `other_sign` (scored on the 6 classes only) | 0.729 / 0.585 (183, 68) | 0.636 / 0.474 (mean of 6 classes) | not adopted | `results/traffic_signs/train_y11n_1280_other/metrics_*_val.txt` |
| YOLO11n + SAHI tiling (1280 px slices, overlap 0.2), no retraining | 0.647 / 0.866 (271, 148); recall <10 px 0.814 (57/70) vs 0.143 (10/70); 139 vs 20 ms/image (6.8x slower) | not measured | not adopted (slow; video frames are already 1280 px) | `results/traffic_signs/tiling_y11n_1280/metrics_val.txt` |
| **YOLO11s** (final) | 0.738 / 0.728 (228, 81); recall <10 px 0.286 (20/70) | 0.795 / 0.599 | **chosen** | `results/traffic_signs/train_y11s_1280/metrics_*_val.txt` |

Bootstrap 95% CIs (`src/traffic_signs/11_bootstrap_ci.py`, resampling images with replacement, 2000 rounds, seed 0,
paired: all models use the same resamples; * = CI excludes 0). Sources: `results/traffic_signs/bootstrap/ci_test.txt`, `ci_val.txt`.

| Comparison | Precision | Recall | F1 | Recall <10 px (height) |
|---|---|---|---|---|
| **test**, YOLO11s - YOLO11n | +0.009 [-0.039, +0.059] | +0.090 [+0.047, +0.135] * | +0.049 [+0.012, +0.088] * | +0.189 [+0.095, +0.295] * |
| val, no flip - YOLO11n | -0.067 [-0.120, -0.012] * | -0.003 [-0.041, +0.034] | -0.031 [-0.065, +0.004] | -0.029 [-0.094, +0.028] |
| val, other_sign - YOLO11n | -0.025 [-0.083, +0.031] | -0.042 [-0.085, +0.000] | -0.035 [-0.076, +0.004] | see `ci_val.txt` |
| val, YOLO11s - YOLO11n | -0.016 [-0.069, +0.037] | +0.102 [+0.062, +0.142] * | +0.049 [+0.011, +0.085] * | +0.143 [+0.041, +0.244] * |

Test values with CI: YOLO11s P 0.676 [0.630, 0.726], R 0.718 [0.669, 0.773]; YOLO11n P 0.668 [0.609, 0.723],
R 0.628 [0.570, 0.686]. Per-class CIs are wide (e.g. test stop recall 0.857 [0.692, 1.000], 21 boxes), so do not
rank classes by small differences.
