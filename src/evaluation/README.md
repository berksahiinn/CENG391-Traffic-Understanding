# Evaluation protocol (Person 4)

Owner: Person 4. This file fixes **what** we measure, **on which data**, and **how**, so that every
number in the report can be reproduced with one command. Status labels: **DONE** (measured, in
`results/metrics/`), **PARTIAL**, **PLANNED** (not done yet, must be written as planned in the report).

**Final models (team decision, chosen on val only):** traffic lights **v3 = YOLO11s** (`lights_v3.pt`),
traffic signs **YOLO11s** (`traffic_signs_y11s_1280.pt`), both imgsz 1280, conf 0.25. Their results are in
**section 5A**. Sections 5 (first part) and 6 (first table) keep the first models (YOLO11n) used in the
progress report, for comparison.

## 1. Questions and metrics

The course brief asks the system to "report detection/classification performance and speed" and to
handle distance/scale, temporal consistency, and small or partially occluded objects.

| # | Question | Metric(s) | Needs | Status |
|---|---|---|---|---|
| 1 | Are objects found? | Precision, Recall (class-agnostic), mAP50 | GT boxes + predictions | DONE (mAP50 from Ultralytics) |
| 2 | Is the light state / sign type correct? | Class-aware P/R, confusion matrix, classification accuracy, per-class recall | GT class of matched boxes | DONE |
| 3 | How fast is it? | Latency (ms/frame) and FPS, model-only and end-to-end | Timestamps on one machine | DONE (Apple M3 Pro, see 6) |
| 4 | Small / far / occluded / dark / blurred objects? | Recall per size bin; recall occluded vs. not; recall under synthetic degradations | Box sizes, occlusion flag, images | PARTIAL (size bins DONE, also with the common definition `min(w, h)`; occlusion DONE for lights on the Bosch test sequence; degradations DONE for lights on the Bosch test video, see 5A) |
| 5 | Is tracking temporally consistent? | Effect of tracking on P/R against labels; colour changes checked against labels; MOTA / IDF1 / ID switches | Tracker output on labelled video | DONE: lights on the Bosch test sequence (no track ids in the labels, so colour changes are checked instead of identities); signs on the labelled Kraków clip (MOTA, IDF1, ID switches, 3 signs only) |

## 2. Data used for evaluation

| Model | Dataset | Split used | Images / boxes | Note |
|---|---|---|---|---|
| Traffic lights (YOLO11n, imgsz 1280) | Bosch Small Traffic Lights | val (sequence-based, other dates/routes than train) | 865 / 1756 | `best.pt` was **selected on this val set** (epoch 23) and there is no separate test set, so results may be optimistic |
| Traffic signs (YOLO11n, imgsz 1280) | Mapillary Traffic Sign Dataset, 6 classes | **test** (random image split, seed 42) | 218 / 323 | Fair number; val (217 / 313) was used for model selection |
| Traffic lights on video (video pipeline output) | Bosch Small Traffic Lights, **official test sequence** (`test.yaml`), made into a video by Person 3 | test (never used for training, model selection or thresholds) | 8334 frames / 13486 boxes (2088 occluded) | Independent test set for the light model. Predictions come from the H.264 video and a CSV rounded to 0.1 px, so this measures the system on video. Consecutive 15 fps frames show the same lights, so boxes are not independent samples |
| Video pipeline | 20 s Kraków driving video (CC BY 3.0), 1280x720, 30 fps, 600 frames | - | - | Used for speed. Rebuilt independently by Person 4 from the recipe in `src/video_pipeline/README.md` (Person 3); frames match Person 3's sample frames (PSNR 35-40 dB at the same frame index) |
| Sign tracking | Same Kraków clip, signs labelled by Person 2 in CVAT track mode (`data/krakow_signs_gt/`, MOT 1.1) | - | 600 frames / 451 boxes, 3 physical signs | Has track ids, so identity metrics are possible. Only 3 signs: a sanity check, not a benchmark |

Small classes give unstable numbers and are always reported with their counts: yellow (56) and off (70)
lights; stop (21) and priority_road (27) signs in test.

## 3. Matching rule (fixed for every model)

* Keep predictions with confidence >= **0.25**.
* Per image, visit predictions from highest to lowest confidence (greedy).
* A prediction is a **TP** if it overlaps a not-yet-matched GT box with **IoU >= 0.5**; otherwise **FP**.
  Unmatched GT boxes are **FN**.
* **Class-agnostic**: class ignored ("was the object found?").
  **Class-aware**: GT class must also be equal ("found and correctly classified?").

This is the same rule Person 1 and Person 2 used; `evaluation.py` reproduces their numbers exactly
(lights 1201 TP / 151 FP, signs test 203 TP / 101 FP). The team agreed on conf 0.25 / IoU 0.5 as the
common protocol (25 Nov 2026); other IoU values appear only as sensitivity checks.

## 4. Metric definitions

* Precision = TP / (TP + FP); Recall = TP / (TP + FN).
* **mAP50**: taken from Ultralytics `model.val()` (confidence threshold 0.001). It is **not** computed
  from our prediction files, because those are cut at conf 0.25 and the precision-recall curve would be
  truncated (AP would be underestimated).
* **Confusion matrix**: rows = true class (+ `FP` row for predictions on no object),
  columns = predicted class (+ `missed`). Built from class-agnostic matches. Its diagonal can differ by
  a few boxes from class-aware TP (lights: 1170 vs. 1173) because the two use separate greedy matchings.
* **Classification accuracy** = correct class / all class-agnostic matches. It isolates
  "wrong colour/type" from "not found".
* **Size bins** (<10, [10, 20), >=20 px at model input; a box of exactly 10 px is in 10-20).
  Lights use box **width** (Person 1, images are already 1280x720, so original px = model px).
  Signs use box **height** at model input (Person 2): `height * 1280 / max(W, H)` of the original image,
  with image sizes from `results/traffic_signs/handover/image_sizes.csv`.
  Decision for the progress report: each model keeps its owner's definition, every table/figure states
  it, and light and sign size results are **not compared** with each other.
  **Final report (team decision): common definition = shorter box side `min(w, h)` at model input**
  (`--size-dim min`; lights scale 1, signs the same scale as above). Outputs in `results/metrics/size_min/`.
* Size bins and per-class recall are recall only: a false positive has no GT box, so it has no size or
  true class.

## 5. Current results (conf 0.25, IoU 0.5)

| Model / split | Matching | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|---|
| Lights / val | class-agnostic | 1201 | 151 | 555 | 0.888 | 0.684 |
| Lights / val | class-aware | 1173 | 179 | 583 | 0.868 | 0.668 |
| Signs / test | class-agnostic | 210 | 94 | 113 | 0.691 | 0.650 |
| Signs / test | class-aware | 203 | 101 | 120 | 0.668 | 0.628 |

Classification accuracy on detected objects: lights 0.974 (1170/1201; off only 9/20),
signs test 0.967 (203/210), signs val 0.966 (196/203). mAP50 (Ultralytics): lights val 0.533,
signs test 0.643.

Recall by size (all numbers reproduce Person 1's / Person 2's own results exactly):

| Model / split | Size definition | Matching | <10 px | 10-20 px | >=20 px |
|---|---|---|---|---|---|
| Lights / val | box width | class-agnostic | 0.523 (530/1013) | 0.894 (420/470) | 0.919 (251/273) |
| Signs / test | box height at model input | class-aware | 0.189 (10/53) | 0.551 (70/127) | 0.860 (123/143) |
| Signs / val | box height at model input | class-aware | 0.143 (10/70) | 0.655 (72/110) | 0.857 (114/133) |

Figures (from `plot_metrics.py`): `results/metrics/figures/` - confusion matrices for lights val,
signs val and signs test (cell text = count, colour = share of row) and recall by size (both
matchings, one panel per model).

**IoU sensitivity check (not the protocol, IoU 0.3 instead of 0.5)**, outputs in `*_iou03/`:

| Model / split | TP (agnostic) 0.5 -> 0.3 | FP 0.5 -> 0.3 | <10 px recall 0.5 -> 0.3 |
|---|---|---|---|
| Lights / val | 1201 -> 1273 | 151 -> 79 | 530 -> 586 of 1013 |
| Signs / test | 210 -> 212 | 94 -> 92 | 12 -> 13 of 53 |
| Signs / val | 203 -> 205 | 57 -> 55 | 14 -> 14 of 70 |

For signs, missed small signs are missing detections, not boxes that are slightly off. For lights,
about half of the false positives lie on a real light with IoU 0.3-0.5, mostly in the smallest bin
(poor box fit on tiny objects, or imprecise labels on boxes of a few pixels - the data cannot tell
which). Even at IoU 0.3, 427 of 1013 lights below 10 px are missed.

**Lights on the Bosch test sequence (independent test set, video pipeline output, conf 0.25, IoU 0.5)**,
outputs in `lights_video_bosch_test_{detect,track}/`:

| Run | Matching | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|---|
| detect (no tracking) | class-agnostic | 9846 | 1681 | 3640 | 0.854 | 0.730 |
| detect (no tracking) | class-aware | 9825 | 1702 | 3661 | 0.852 | 0.729 |
| track (confirmed tracks only) | class-agnostic | 8604 | 757 | 4882 | 0.919 | 0.638 |

| Run | <10 px | 10-20 px | >=20 px | not occluded | occluded |
|---|---|---|---|---|---|
| detect | 0.622 (5361/8624) | 0.923 (4094/4436) | 0.918 (391/426) | 0.805 (9176/11398) | 0.321 (670/2088) |
| track | 0.501 | 0.886 | 0.831 | 0.715 | 0.220 |

(recall, class-agnostic, size = box width)

* The light model reaches a similar level on the independent test set as on val (recall 0.730 vs.
  0.684, precision 0.854 vs. 0.888), so the val numbers are not clearly optimistic. The two sets come
  from different drives, so this is not a strict comparison.
* Occluded lights are found far less often (0.32 vs. 0.81).
* `off` lights: none of the 442 is detected with the right state (426 missed, 16 found with a colour).
* Tracking keeps only confirmed tracks, so it works as a temporal filter: fewer false positives
  (1681 -> 757) but also fewer found lights, mostly small ones. It does not recover missed lights.

## 5A. Final models (conf 0.25, IoU 0.5)

**Traffic lights, v3 (YOLO11s)**. PNG run by Person 1 (`results/traffic_lights/bosch_test_png_v3/`),
video runs by Person 3 (`results/video_pipeline/bosch_v3_*`), all scored by Person 4 with `evaluation.py`.

| Set / run | Matching | TP | FP | FN | Precision | Recall | Folder in `results/metrics/` |
|---|---|---|---|---|---|---|---|
| val (865 images, 1756 boxes) | class-agnostic | 1325 | 226 | 431 | 0.854 | 0.755 | `size_min/lights_v3_val` |
| val | class-aware | 1281 | 270 | 475 | 0.826 | 0.729 | `size_min/lights_v3_val` |
| Bosch test, PNG images | class-agnostic | 11400 | 1621 | 2086 | 0.876 | 0.845 | `lights_png_bosch_test_v3` |
| Bosch test, PNG images | class-aware | 11366 | 1655 | 2120 | 0.873 | 0.843 | `lights_png_bosch_test_v3` |
| Bosch test video, detect | class-agnostic | 11436 | 2285 | 2050 | 0.833 | 0.848 | `lights_video_bosch_v3_detect` |
| Bosch test video, detect | class-aware | 11399 | 2322 | 2087 | 0.831 | 0.845 | `lights_video_bosch_v3_detect` |
| Bosch test video, track (raw class) | class-agnostic | 9979 | 956 | 3507 | 0.913 | 0.740 | `lights_video_bosch_v3_track_raw` |
| Bosch test video, track (raw class) | class-aware | 9956 | 979 | 3530 | 0.910 | 0.738 | `lights_video_bosch_v3_track_raw` |
| Bosch test video, track (smoothed, N=5) | class-aware | 9913 | 1022 | 3573 | 0.907 | 0.735 | `lights_video_bosch_v3_track_smooth5` |
| Bosch test video, track, buffer 30 frames (raw) | class-agnostic | 9981 | 964 | 3505 | 0.912 | 0.740 | `lights_video_bosch_v3_track_buf30_raw` |

Recall on the Bosch test sequence (class-agnostic, size = box width):

| Run | <10 px | 10-20 px | >=20 px | not occluded | occluded |
|---|---|---|---|---|---|
| PNG | 0.788 (6796/8624) | 0.949 (4208/4436) | 0.930 (396/426) | 0.902 (10286/11398) | 0.534 (1114/2088) |
| video, detect | 0.788 (6799/8624) | 0.956 (4240/4436) | 0.932 (397/426) | 0.905 (10318/11398) | 0.535 (1118/2088) |
| video, track (raw) | 0.639 | 0.925 | 0.850 | 0.808 | 0.370 |

* v3 vs. v1 on the same video: recall 0.730 -> 0.848, mostly from small lights (<10 px 0.622 -> 0.788).
* PNG vs. video: almost the same recall (0.845 vs. 0.848) but more false positives on the video
  (1621 vs. 2285). The two runs were made on different machines, so this is not a clean compression test.
* Tracking still works as a filter (FP 2285 -> 956, recall 0.848 -> 0.740). A longer track buffer
  (30 frames instead of 15) changes almost nothing.
* Smoothing (majority vote over N=5 frames, N fixed before any result) changes only the class:
  correct-state boxes 9956 -> 9913. The colour-change analysis below explains why.
* Occlusion on val (Person 1, `results/metrics/lights_v3*_val_occlusion/` on her branch): 14/61 = 0.230.
  Too few lights; the Bosch test sequence (2088 occluded lights) is the main evidence.

**Colour changes of the light tracks vs. the labels** (`track_analysis.py`, `results/metrics/tracks_bosch_v3/`).
Every box of a track is matched to a labelled light in its frame (IoU >= 0.5, colour ignored). A colour
change of a track is **real** if the matched labels make the same change within 3 frames (window fixed
before looking at results), **error** if labels exist on both sides but do not change, else **unlabelled**.

| Output | Colour changes | real | error | unlabelled | one-box flicker (A->B->A) | mean / max delay at true changes (frames) | wrong-colour boxes |
|---|---|---|---|---|---|---|---|
| raw (`class_raw`) | 32 | 23 | 8 | 1 | 4 | 0 / 0 | 23 |
| smoothed N=5 (`class_name`) | 25 | 21 | 3 | 1 | 0 | 1.6 / 2 | 66 (51 within 3 frames after a true change) |

Smoothing removes the flicker but shows real changes about 2 frames (0.13 s at 15 fps) later, which is
where most of its wrong-colour boxes come from. All 8 raw errors come from 3 tracks, so the sample is
small. Tracks: 205, 71 with gaps (191 gaps, 641 missing frames, longest 22); 56 tracks never lie on a
labelled light. Person 1's smoothing sweep (`results/traffic_lights/smoothing_sweep/`) gives the same
counts; it was run on the test sequence and is a sensitivity check, not a way to choose N.

**Traffic signs, YOLO11s** (predictions by Person 2, `results/traffic_signs/train_y11s_1280/`; folders
`results/metrics/size_min/signs_y11s_{val,test}`):

| Split | Matching | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|---|
| test (218 / 323) | class-agnostic | 238 | 105 | 85 | 0.694 | 0.737 |
| test | class-aware | 232 | 111 | 91 | 0.676 | 0.718 |
| val (217 / 313) | class-aware | 228 | 81 | 85 | 0.738 | 0.728 |

Classification accuracy on test 0.971 (231/238). All numbers match Person 2's own files.

**Recall by the common size definition `min(w, h)` at model input** (class-agnostic; figure
`results/metrics/figures/recall_by_common_size.{png,pdf}`):

| Model / set | <10 px | 10-20 px | >=20 px |
|---|---|---|---|
| Lights v3 / Bosch test PNG | 0.788 (6796/8624) | 0.948 (4208/4437) | 0.932 (396/425) |
| Lights v3 / val | 0.635 (643/1013) | 0.913 (429/470) | 0.927 (253/273) |
| Signs YOLO11s / test | 0.398 (33/83) | 0.782 (93/119) | 0.926 (112/121) |
| Signs YOLO11s / val | 0.391 (34/87) | 0.826 (90/109) | 0.897 (105/117) |
| Signs YOLO11n (first model) / test | 0.241 (20/83) | 0.689 (82/119) | 0.893 (108/121) |

Same definition, but different datasets, regions and models: the figure shows where each model loses
objects, not that one task is easier. Most lights are tall and narrow, so `min(w, h)` is their width.

**Sign tracking on the labelled Kraków clip** (`mot_eval.py`, `results/metrics/mot_krakow_signs/`;
run `krakow_final_track` by Person 3, conf 0.25, IoU 0.5):

| MOTA | MOTP (mean IoU) | IDF1 | IDP | IDR | ID switches | FP | misses | matches | fragmentations |
|---|---|---|---|---|---|---|---|---|---|
| 0.601 | 0.671 | 0.789 | 0.836 | 0.747 | 0 | 66 | 114 | 337 of 451 | 22 |

Class-aware and smoothed give the same numbers. Of the 3 signs,
2 are mostly tracked and 1 partially tracked. With 3 signs this is only a sanity check.

**Synthetic degradations** (DONE). `degrade_video.py` made 8 copies of
`bosch_test.mp4` (all 8334 frames, checked): `reference` (only re-encoded), `dark`
(`eq=brightness=-0.25:contrast=0.8`), `dim` (`eq=brightness=-0.175:contrast=0.6`), `gamma06`, `gamma16`,
`blur15` (Gaussian sigma 1.5), `blur30` (sigma 3), `noise20` (temporal noise, strength 20, seed 42). All
are re-encoded with libx264 crf 18, yuv420p, so each degradation is compared with `reference`, not with
the original file. `dim` was added before any result because `dark` turns about 70% of the pixels of
the (mostly dark) Bosch frames black. Person 3 runs v3 detect-only on each as `bosch_deg_<name>`;
Person 4 scores them with `evaluation.py lights_video` (outputs `results/metrics/degradation/<name>/`, one-row-per-copy
table `degradation/table.csv`, figure `figures/degradation_bosch_v3.{png,pdf}`).

| Copy | Precision | Recall | <10 px recall | occluded recall | TP | FP |
|---|---|---|---|---|---|---|
| reference (re-encoded only) | 0.836 | 0.843 | 0.781 | 0.522 | 11373 | 2223 |
| dim | 0.833 | 0.837 | 0.776 | 0.526 | 11288 | 2255 |
| dark | 0.668 | 0.659 | 0.562 | 0.261 | 8888 | 4422 |
| gamma 0.6 | 0.685 | 0.753 | 0.679 | 0.382 | 10149 | 4675 |
| gamma 1.6 | 0.894 | 0.794 | 0.725 | 0.416 | 10711 | 1274 |
| blur σ=1.5 | 0.838 | 0.670 | 0.533 | 0.199 | 9040 | 1749 |
| blur σ=3 | 0.755 | 0.403 | 0.232 | 0.041 | 5438 | 1769 |
| noise 20 | 0.959 | 0.024 | 0.017 | 0.001 | 328 | 14 |

(class-agnostic, size = box width, 13486 labelled lights)

* Re-encoding alone changes little (recall 0.848 -> 0.843), so `reference` is the right baseline.
* The mild `dim` setting has almost no effect; `dark` lowers recall to 0.66 and doubles the false positives.
* Blur hurts the small lights most (<10 px 0.781 -> 0.232 at σ=3) and makes the model call more non-lights `off`
  (`off` false positives 104 -> 229 -> 468).
* `noise20` makes the model almost blind (328 of 13486 found). Person 4 checked this on its own copy of the video
  (v3 on 20 sample frames: 23 boxes on `reference`, 2 on `noise20`), so it is not a broken file. The high
  precision only means that almost no boxes are drawn.
* Simulated conditions on an already compressed video, not real night, glare or motion blur.

## 6. Speed (DONE on one machine)

Script: `speed.py`. Method: batch 1, imgsz 1280, conf 0.25, the first 20 frames are run but not
timed (warm-up), the next 300 frames are timed with `time.perf_counter()`, and the GPU is synchronised
before each timer stops. Per frame we time video decoding, the light model and the sign model
(each = pre-processing + inference + post-processing, wall clock).
**End-to-end = decode + both models (+ tracker).** Drawing boxes and writing the output video are
**not** included: they are visualisation, not part of the system, and their cost depends on the codec.
(The earlier plan included them; this was changed when the script was written.)

Machine: Apple M3 Pro, 18 GB, macOS 15.6.1, Python 3.12.7, torch 2.15.0, ultralytics 8.4.211,
OpenCV 5.0.0. Input: the Kraków clip, 1280x720. Results in `results/metrics/speed/<run>/summary.txt`
(with per-frame times in `per_frame.csv`).

| Run | Device | Tracking | Both models, ms/frame (mean / p95) | End-to-end FPS |
|---|---|---|---|---|
| `m3pro_mps` | MPS (GPU) | no | 22.6 / 23.0 | 43.5 |
| `m3pro_mps_track` | MPS (GPU) | ByteTrack | 23.9 / 25.6 | 41.2 |
| `m3pro_cpu` | CPU | no | 157.6 / 170.1 | 6.3 |

The clip is 30 fps, so on the GPU the system runs faster than real time (also at p95); on the CPU it
does not. Tracking adds about 1.3 ms per frame.

**Final models** (light v3 + sign YOLO11s, same machine, same method, 26 Dec 2026):

| Run | Device | Tracking | Both models, ms/frame (mean / p95) | End-to-end ms/frame | End-to-end FPS |
|---|---|---|---|---|---|
| `m3pro_mps_final` | MPS (GPU) | no | 46.6 / 47.9 | 47.0 | 21.3 |
| `m3pro_mps_final_track` | MPS (GPU) | ByteTrack | 47.0 / 48.3 | 47.4 | **21.1** |

The YOLO11s models take about twice as long as the YOLO11n models (about 23 ms instead of 11 ms per
model); in exchange, val accuracy is higher (lights class-aware F1 0.755 -> 0.775, team's selection on
val). 21 FPS is faster than real time for the 15 fps Bosch video, but not for a 30 fps camera.
Tracking costs less than about 1-2 ms per frame in both runs; the difference between the two runs is
within run-to-run variation. Ultralytics' own "inference" time stays at about 3.5 ms per model although
the wall clock doubled, which supports the note below.

Notes:
* Report the wall-clock numbers. Ultralytics' own "inference" time on MPS (about 3.9 ms per model) is
  much lower than the wall clock (about 11 ms); on the CPU the two differ by only about 1.7 ms, so the
  gap on MPS is not resizing or NMS. Most likely the Ultralytics timer stops before the GPU has finished
  (the wait happens when the boxes are copied back to the CPU). We do not use it as a result.
* Other numbers in the team come from other machines or definitions and must not be compared directly:
  Tesla T4 15.9 ms (Person 1, fine-tuned light model, model only), RTX 4060 19.8 ms (Person 2),
  5.7 ms (Person 1, COCO baseline model, Ultralytics inference on MPS, chip not recorded); video pipeline
  19.7 FPS on Apple M4 (Person 3, commit 103efb4, includes drawing and video writing; its 3.7 / 3.5 ms
  are Ultralytics inference times).

What each speed number covers (state this next to every speed number in the report):

| Number | Machine | Decode | Light + sign model | Tracking | Drawing + video writing | Source |
|---|---|---|---|---|---|---|
| 43.5 FPS | Apple M3 Pro, MPS | yes | yes | no | no | Person 4, `speed/m3pro_mps` |
| 41.2 FPS | Apple M3 Pro, MPS | yes | yes | yes | no | Person 4, `speed/m3pro_mps_track` |
| 6.3 FPS | Apple M3 Pro, CPU | yes | yes | no | no | Person 4, `speed/m3pro_cpu` |
| 21.3 FPS (final models) | Apple M3 Pro, MPS | yes | yes | no | no | Person 4, `speed/m3pro_mps_final` |
| 21.1 FPS (final models) | Apple M3 Pro, MPS | yes | yes | yes | no | Person 4, `speed/m3pro_mps_final_track` |
| 19.7 FPS (Kraków) | Apple M4, MPS | yes | yes | yes | yes | Person 3, `results/video_pipeline/finetuned_track/run_info.txt` |
| 20.2 / 18.1 FPS (Bosch, detect / track) | Apple M4, MPS | yes | yes | no / yes | yes | Person 3, `results/video_pipeline/bosch_test_{detect,track}/run_info.txt` |
| 36.3 / 35.3 FPS (Kraków, final models, detect / track) | RTX 4070 Laptop GPU, CUDA | yes | yes | no / yes | yes | Person 3, `results/video_pipeline/speed_rtx4070/krakow_final_{detect,track}.txt` |
| 39.4 / 38.0 FPS (Bosch, final models, detect / track) | RTX 4070 Laptop GPU, CUDA | yes | yes | no / yes | yes | Person 3, `results/video_pipeline/speed_rtx4070/bosch_v3_{detect,track}.txt` |

Person 3's final-model runs on the MacBook Air M4 (6.2 / 5.2 FPS on Bosch) are not a controlled measurement
(fanless, other apps open; see `src/video_pipeline/README.md`) and are not used. The rows above with the first models
(YOLO11n) are kept for comparison only.

## 7. Robustness and tracking

* **Synthetic degradations** (DONE, see 5A). Apply the degradations to
  `datasets/videos/bosch_test.mp4` with ffmpeg (Person 4, `degrade_video.py`), re-run the video pipeline
  (Person 3) and measure each run with `evaluation.py lights_video` against the same `test.yaml`
  (Person 4). Methods follow the CENG391 lab notebooks: brightness/contrast `I' = clip(alpha*I + c)` and
  gamma (ffmpeg `eq`), Gaussian blur (`gblur`), noise (`noise`). Report precision and recall vs. the
  `reference` copy. These are simulated conditions on an already compressed video, not real night or
  motion blur, and are labelled so.
* **Occlusion**: DONE for lights on the Bosch test sequence (`occluded` flag in `test.yaml`, see 5).
  On val the flag was dropped during YOLO conversion; a per-box list from Person 1 would add val.
* **Tracking / temporal consistency** (DONE for lights, by Person 3): track lengths and colour changes
  for both videos are in `src/video_pipeline/README.md`. Person 4 recounted them from the committed
  `detections.csv` files and got the same numbers: Bosch test 147 light tracks, 68 with >= 15 boxes,
  longest 697 boxes; 19 tracks change colour (22 changes: 17 red->green, 2 green->yellow,
  2 yellow->red, 1 red->yellow); no single-frame colour flicker. Kraków: one light track of 2 frames.
  Track gaps are reported for Kraków by Person 3 (Bosch can be added). Identity metrics (IDF1, ID
  switches) are not possible: no labelled track ids. Precision rising and recall falling with tracking
  (see 5) is the expected effect of keeping only confirmed tracks (Person 3's design choice).
  These counts are for the first light model; for v3 and the check of every colour change against the
  labels see 5A.
* **Labelled video**: DONE for lights on the Bosch test sequence (detection, state, size, occlusion,
  tracking vs. no tracking, colour changes; see 5 and 5A). Bosch labels have no track ids, so ID
  switches / IDF1 are not possible for lights. For signs, Person 2 labelled the Kraków clip with track
  ids, so MOTA / IDF1 / ID switches are DONE there (see 5A).

## 8. Reproducibility record

Every result folder is made by one command from the repo root (activate `.venv` first).
The scripts only read their inputs and write into `results/metrics/...`.

Inputs that are not in git:
* `datasets/traffic_lights_eval/{val_gt_labels,pred_labels}.zip` - Person 1's Drive, `tl_runs/finetuned_eval/`
  (use `pred_labels.zip`, 6 decimals; `val_predictions.csv` is rounded to 0.1 px and changes one match).
* `models/traffic_lights_y11n_1280_best.pt` (Person 1's Drive link) and `models/traffic_signs_y11n_1280.pt`
  (GitHub Release `signs-y11n-1280-v1`); both trained with ultralytics 8.4.208. SHA-256:
  lights `30554dc9...d6f60408`, signs `e64c1ac0...ab09d14c`.
* Final models: `models/lights_v3.pt` (Person 1's Drive link in `src/video_pipeline/README.md`) and
  `models/traffic_signs_y11s_1280.pt` (GitHub Release `signs-y11s-1280-v1`). SHA-256 of the copies used
  for speed: lights `69c138bf...2967f1bc`, signs `3204cce2...144ef532`.
* `datasets/videos/bosch_test.mp4` - from Person 3 (SHA-256 `daf0063a...b3c5c`, 8334 frames, 15 fps);
  the degraded copies are rebuilt with `degrade_video.py` (commands in `<stem>_commands.txt`).
* `data/krakow_signs_gt/` (in git) - sign labels for the Kraków clip, Person 2.

Extra Python packages for `mot_eval.py` only: `pip install motmetrics` (Person 4 used motmetrics 1.4.0,
scipy 1.18.1). motmetrics' own IoU helper fails on NumPy 2, so `mot_eval.py` uses our `_iou` instead.
* `datasets/videos/sample_drive.mp4` - rebuild with the commands in `src/video_pipeline/README.md`
  (needs ffmpeg; Person 4 used ffmpeg 9.0.2).
* `datasets/bosch_test/test.yaml` - inside `dataset_test_rgb.zip` (12.2 GB) of Zenodo record 12706046
  (Bosch licence for non-commercial use; not in git). The file is 2.4 MB; Person 4 fetched only this
  member with HTTP range requests instead of the whole zip.

```bash
# metrics (add --iou 0.3 and an *_iou03 output folder for the sensitivity check)
python src/evaluation/evaluation.py lights --pred datasets/traffic_lights_eval/pred_labels.zip \
  --gt datasets/traffic_lights_eval/val_gt_labels.zip --out results/metrics/lights_finetuned_val --size-dim w
python src/evaluation/evaluation.py signs --pred results/traffic_signs/train_y11n_1280/predictions_test.csv \
  --gt results/traffic_signs/handover/gt_test.csv --out results/metrics/signs_finetuned_test \
  --size-dim h --sizes results/traffic_signs/handover/image_sizes.csv
# (signs val: replace "test" with "val" in the three paths)
python src/evaluation/evaluation.py lights_video --pred results/video_pipeline/bosch_test_detect/detections.csv \
  --gt datasets/bosch_test/test.yaml --out results/metrics/lights_video_bosch_test_detect --size-dim w
# (tracking run: replace "detect" with "track" in both paths)

# figures (reads only the CSVs above)
python src/evaluation/plot_metrics.py

# speed
python src/evaluation/speed.py --video datasets/videos/sample_drive.mp4 --device mps --name m3pro_mps
python src/evaluation/speed.py --video datasets/videos/sample_drive.mp4 --device mps --name m3pro_mps_track --track
python src/evaluation/speed.py --video datasets/videos/sample_drive.mp4 --device cpu --name m3pro_cpu
```

Final models (section 5A):

```bash
G=datasets/bosch_test/test.yaml; P=results/video_pipeline; M=results/metrics
# lights v3: Bosch test PNGs, video detect, video track (raw class, smoothed class, buffer 30)
python src/evaluation/evaluation.py lights_video --pred results/traffic_lights/bosch_test_png_v3/detections.csv \
  --gt $G --out $M/lights_png_bosch_test_v3 --size-dim w
python src/evaluation/evaluation.py lights_video --pred $P/bosch_v3_detect/detections.csv --gt $G \
  --out $M/lights_video_bosch_v3_detect --size-dim w
python src/evaluation/evaluation.py lights_video --pred $P/bosch_v3_track/detections.csv --gt $G \
  --out $M/lights_video_bosch_v3_track_raw --size-dim w --class-col class_raw
python src/evaluation/evaluation.py lights_video --pred $P/bosch_v3_track/detections.csv --gt $G \
  --out $M/lights_video_bosch_v3_track_smooth5 --size-dim w
python src/evaluation/evaluation.py lights_video --pred $P/bosch_v3_track_buf30/detections.csv --gt $G \
  --out $M/lights_video_bosch_v3_track_buf30_raw --size-dim w --class-col class_raw
# colour changes and gaps of the light tracks
python src/evaluation/track_analysis.py --pred $P/bosch_v3_track/detections.csv --gt $G --out $M/tracks_bosch_v3

# common size definition min(w, h)
python src/evaluation/evaluation.py lights_video --pred results/traffic_lights/bosch_test_png_v3/detections.csv \
  --gt $G --out $M/size_min/lights_v3_test_png --size-dim min
python src/evaluation/evaluation.py lights --pred results/traffic_lights/tiling_v3/val/predictions_normal.csv \
  --gt datasets/traffic_lights_eval/val_gt_labels.zip --out $M/size_min/lights_v3_val --size-dim min
H=results/traffic_signs/handover; T=results/traffic_signs/train_y11s_1280
python src/evaluation/evaluation.py signs --pred $T/predictions_test.csv --gt $H/gt_test.csv \
  --out $M/size_min/signs_y11s_test --size-dim min --sizes $H/image_sizes.csv
# (val: replace "test" with "val"; first sign model: train_y11n_1280 -> size_min/signs_{val,test})
python src/evaluation/plot_metrics.py
# IoU 0.3 sensitivity check with the final models (compare with the size_min/ folders above)
python src/evaluation/evaluation.py lights --pred results/traffic_lights/tiling_v3/val/predictions_normal.csv \
  --gt datasets/traffic_lights_eval/val_gt_labels.zip --out $M/lights_v3_val_iou03 --size-dim min --iou 0.3
python src/evaluation/evaluation.py signs --pred $T/predictions_test.csv --gt $H/gt_test.csv \
  --out $M/signs_y11s_test_iou03 --size-dim min --sizes $H/image_sizes.csv --iou 0.3
# (val: replace "test" with "val")

# sign tracking on the labelled Kraków clip (needs motmetrics)
python src/evaluation/mot_eval.py --pred $P/krakow_final_track/detections.csv --gt data/krakow_signs_gt/gt \
  --out $M/mot_krakow_signs

# degraded copies of the Bosch video (about 6 GB, not in git), then score Person 3's runs on them
python src/evaluation/degrade_video.py --video datasets/videos/bosch_test.mp4
for n in reference dark dim gamma06 gamma16 blur15 blur30 noise20; do
  python src/evaluation/evaluation.py lights_video --pred $P/bosch_deg_$n/detections.csv --gt $G \
    --out $M/degradation/$n --size-dim w
done
python src/evaluation/plot_metrics.py   # also writes degradation/table.csv

# speed with the final models (add --track for the tracking run, name m3pro_mps_final_track)
python src/evaluation/speed.py --video datasets/videos/sample_drive.mp4 --device mps --name m3pro_mps_final \
  --light-w models/lights_v3.pt --sign-w models/traffic_signs_y11s_1280.pt
```

## 9. Known limitations (threats to validity)

* The main light numbers are on the split used for model selection (val). The Bosch test sequence now
  gives an independent check, but through the video pipeline (H.264 video, 0.1 px CSV), not on the PNGs.
* Different split methods: lights sequence-based, signs random per image (near-duplicate images across
  splits not checked).
* Lights and signs come from different datasets and regions (USA vs. worldwide); their numbers describe
  each model on its own data and are not a head-to-head comparison.
* Sign false positives are partly unlabeled real signs: on val, 36 of 57 FPs lie on MTSD sign types we
  did not train on, so precision is underestimated.
* Few examples for some classes (see section 2).
* `off` lights are not recognised: on the Bosch test sequence none of 442 is found with the right state
  (426 missed, 16 found with a colour); on val only 9 of 20 detected `off` lights get the right state.
* The Kraków clip has sign labels for only 3 physical signs and no light labels, so its MOTA / IDF1
  are a sanity check only.
* Bosch light labels have no track ids: light tracking is checked through colour changes, not identities.
* The first-model size tables use the owners' definitions (width vs. height) and must not be compared;
  the common `min(w, h)` tables use one definition, but the datasets and models still differ.
* Final models were chosen on val only and tested once; N=5 (smoothing) and the 3-frame window were
  fixed before any result. Person 1's smoothing sweep was run on the test sequence and is not used to
  choose N.
* Speed is measured on one laptop GPU (Apple M3 Pro); other hardware will give other numbers.
* Our ultralytics (8.4.211) is newer than the one used for training and for the teammates' runs
  (8.4.208); all metric numbers still reproduce exactly, and speed was only measured with 8.4.211.
