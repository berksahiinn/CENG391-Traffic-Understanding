# Video processing, tracking and integration

Owner: Person 3. Reads a recorded driving video, runs the traffic light and traffic sign detectors on every frame, tracks the boxes with ByteTrack, and writes an annotated video and a CSV in the common detection format.

## Architecture

![Video pipeline architecture](../../results/video_pipeline/architecture.png)

```mermaid
flowchart LR
    V["Recorded driving video (.mp4)"] --> R["Frame reader<br/>cv2.VideoCapture"]
    R -->|"frame + frame_index"| L["Traffic light model<br/>YOLO11n, imgsz 1280"]
    R -->|"frame + frame_index"| S["Traffic sign model<br/>YOLO11n, imgsz 1280"]
    L --> TL["ByteTrack (lights)"]
    S --> TS["ByteTrack (signs)"]
    TL --> M["Merge rows, keep conf ≥ 0.25<br/>common detection format"]
    TS --> M
    M --> D["Draw box, class, confidence, track id"]
    M --> C["detections.csv"]
    D --> W["annotated.mp4"]
    C --> E["Person 4: evaluation"]
```

Each frame goes through both models one after the other. Each model keeps its own ByteTrack tracker. The rows of both models are concatenated, because the two models share no classes.

## Common detection format

One row per detected box in `detections.csv`:

| Field | Type | Meaning | Example |
|---|---|---|---|
| `frame_index` | int | 0 for the first frame of the video | `24` |
| `x1, y1, x2, y2` | float | `bbox_xyxy`: top-left and bottom-right corner, in pixels of the original frame | `915.0, 291.6, 957.7, 320.3` |
| `class_name` | str | From `model.names`. Lights: red, yellow, green, off. Signs: stop, yield, speed_limit, no_entry, priority_road, no_parking. With `--smooth N` > 1 it is the smoothed class of the track (see below) | `traffic light` |
| `confidence` | float | 0 to 1 | `0.2668` |
| `track_id` | int or empty | ByteTrack id. Empty only in detect-only runs; tracking runs keep confirmed tracks only | (empty) |
| `source` | str | Which model produced the box: `light`, `sign` or `coco`. Track ids are counted per model, so `(source, track_id)` identifies one object | `coco` |
| `class_raw` | str | The detector's class for this box, before smoothing. Equal to `class_name` in detect-only runs and with `--smooth 1` | `traffic light` |

The example is a real row from `results/video_pipeline/baseline_detect/detections.csv` (COCO model, detection only).

Fixed settings: `imgsz=1280`, `conf=0.25`.

## Sample video

| | |
|---|---|
| File | `datasets/videos/sample_drive.mp4` (not in git) |
| Source | [City Driving 4K- Kraków Poland 2024](https://commons.wikimedia.org/wiki/File:City_Driving_4K-_Krak%C3%B3w_Poland_2024.webm), Wikimedia Commons, by Relaxing Roads 4K |
| Licence | CC BY 3.0 (reuse allowed with attribution) |
| Part used | 58–78 s of the 1080p transcode, scaled to 1280×720, 30 fps, H.264, no audio |
| Info | 1280×720, 30 fps, 600 frames, 20 s (`results/video_pipeline/video_info.txt`) |

To rebuild it (the first 100 MB of the transcode cover the first two minutes):

```bash
mkdir -p datasets/videos/raw
curl -r 0-99999999 -o datasets/videos/raw/krakow_1080p_head.webm "https://upload.wikimedia.org/wikipedia/commons/transcoded/9/98/City_Driving_4K-_Krak%C3%B3w_Poland_2024.webm/City_Driving_4K-_Krak%C3%B3w_Poland_2024.webm.1080p.vp9.webm"
ffmpeg -ss 58 -t 20 -i datasets/videos/raw/krakow_1080p_head.webm -an -vf "fps=30,scale=1280:-2" -c:v libx264 -crf 18 -pix_fmt yuv420p datasets/videos/sample_drive.mp4
```

## How to run

From the repo root, with Python 3.10, `pip install -r requirements.txt` and ffmpeg installed:

```bash
python src/video_pipeline/test_pipeline.py      # self-checks, no weights or video needed
python src/video_pipeline/video_info.py --video datasets/videos/sample_drive.mp4
python src/video_pipeline/video_processing.py --video datasets/videos/sample_drive.mp4 --baseline --name baseline_detect
```

Weights go in `models/` (ignored by git): `lights_v3.pt` (final light model, YOLO11s) from Person 1's [Drive link](https://drive.google.com/file/d/1nqtzSbwD9OeRZwJyv2HSttIMn2tFxxsF/view), `traffic_signs_y11s_1280.pt` (final sign model, YOLO11s) from the GitHub Release `signs-y11s-1280-v1`. The earlier runs (`finetuned_track`, `bosch_test_*`) used the first models, `traffic_signs_y11n_1280.pt` (Release `signs-y11n-1280-v1`) and `traffic_lights_y11n_1280_best.pt` ([Drive link](https://drive.google.com/file/d/1XzQtAnm4rvAYFkEH2tfSxi2aus6NLnha/view?usp=sharing)); each `run_info.txt` names its weights.

OpenCV writes `annotated.mp4` with the mp4v codec (about 50 MB for 20 s, and browsers cannot play it), so it is not in git. The committed copy is made with:

```bash
ffmpeg -i results/video_pipeline/<name>/annotated.mp4 -c:v libx264 -crf 28 -pix_fmt yuv420p results/video_pipeline/<name>/annotated_small.mp4
```

Tracking runs:

```bash
python src/video_pipeline/video_processing.py --video datasets/videos/sample_drive.mp4 --baseline --track --name baseline_track
python src/video_pipeline/video_processing.py --video datasets/videos/sample_drive.mp4 --track --name finetuned_track
```

Options:

- `--smooth N` (default 1 = off): temporal smoothing of the class. For each `(source, track_id)` the pipeline keeps the last N raw classes and writes their majority as `class_name`; on a tie the class seen most recently wins. A one-frame flicker disappears, and a real change (red to green) shows up after at most ⌈N/2⌉ frames in which the track is seen. Example with N = 5: a track seen as red, red, red, yellow, red stays red on every frame. Smoothing does not change which boxes are kept, so one `--smooth N` run gives both results: `class_raw` without smoothing and `class_name` with it. `evaluation.py` reads `class_name`, so for the unsmoothed numbers copy `class_raw` into `class_name` first (in pandas: `df.class_name = df.class_raw`). The function is `smooth_rows` in `pipeline_utils.py`.
- `--sources light` (or `sign`; default both): run only some of the fine-tuned models. Each model works on its own, so a light-only run gives exactly the light rows of a full run, in about half the time. Used for the degradation runs, which only score lights.
- `--track-buffer N` (default: the video's fps): how many frames ByteTrack keeps a lost track before it drops the id. Ultralytics counts this in frames (default 30), which is one second at 30 fps (Kraków) but two seconds at 15 fps (Bosch). The default therefore sets it to one second of video, so both videos use the same memory. Each tracking run saves the settings it used as `bytetrack.yaml` in its result folder.

## Tracking observations

From `results/video_pipeline/baseline_track/` and `finetuned_track/` on the 20 s test clip (600 frames). Frame numbers are `frame_index`.

- **Signs are tracked well.** A yield sign keeps id 20 from frame 105 to 207 (93 rows), a closer yield sign keeps id 41 from 284 to 339, and a far no_entry sign of about 10 px keeps id 51 from 362 to 584 even though it has no row at conf ≥ 0.25 in 55 of those frames (longest gap 23 frames). ByteTrack's low-score pass (conf 0.1–0.25) and its 30-frame buffer for lost tracks bridge these gaps.
- **Lost and back with a new id.** The yield track 20 ends at frame 207 and track 41 starts at 284. The gap (77 frames) is longer than ByteTrack's 30-frame buffer, so if this is the same sign it comes back with a new id. Without labels I cannot say for sure.
- **Tiny objects rarely get an id.** Speed limit signs of 10–12 px produce single-frame tracks (ids 8, 54) or a track with more gaps than hits (id 62: 5 hits over 32 frames).
- **Lights are the weak part on this clip.** Only one light becomes a confirmed track (id 56, red, frames 412–413); the other light boxes never become a track. The light model was trained on US footage (Bosch), and Polish lights look different, so this is mostly a domain gap and not a tracking problem. The Bosch test sequence below supports this.
- **No class flicker inside a track.** No track changes its class in either run, so the majority-vote smoothing that Person 1 suggested has nothing to fix on this clip yet.
- **Only confirmed tracks in tracking runs.** When a tracker has no confirmed track in a frame, Ultralytics returns that frame's raw boxes without ids; when it has one, it returns only the tracked boxes. So whether a new box showed up depended on other objects in the frame. The tracking runs therefore keep only rows with a track id (`keep_rows` in `pipeline_utils.py`). Before this rule, 54 of 381 rows in `finetuned_track` and 104 of 123 in `baseline_track` had no id. The COCO model's scores sit close to 0.25 and flicker, so only 2 of its tracks are ever confirmed (19 rows).
- **Track mode changes the boxes.** In track mode the boxes are ByteTrack's smoothed boxes, and an object's first frame can be missing, so `baseline_track` (19 rows) and `baseline_detect` (124 rows) do not match box for box. Detection metrics should come from a detect-only run.
- **False positives.** The COCO model calls a red oval shop sign a stop sign (frame 2).

## Bosch test sequence (US traffic lights)

The Kraków clip has few lights, and they look different from the US lights the light model was trained on. To check whether the weak light results come from the light type or from the pipeline, I also ran the pipeline on the official Bosch Small Traffic Lights test set (suggested by Person 1).

| | |
|---|---|
| Source | `dataset_test_rgb.zip` from [Zenodo record 12706046](https://zenodo.org/records/12706046) (Bosch Small Traffic Lights Dataset, Behrendt et al., ICRA 2017; licence: Bosch "License for NonCommercial Purposes", included in the zip) |
| Video | `datasets/videos/bosch_test.mp4` (not in git): 8334 frames, 1280×720, 15 fps, 9 min 16 s |
| Frame ↔ image | `frame_index` i is image `rgb/test/<24068 + 2·i>.png` (the images are numbered in steps of 2), so the labels in `test.yaml` can be joined directly |
| Use | demo and evaluation only; no thresholds are tuned on it. The committed CSVs and the annotated excerpt are derived from the dataset and fall under the same licence |

The video is built straight from the zip. macOS `unzip` cannot open zips over 4 GB, so `frames_to_video.py` reads the frames with Python in numeric order and pipes them to ffmpeg; nothing is extracted:

```bash
python src/video_pipeline/frames_to_video.py --zip datasets/dataset_test_rgb.zip --out datasets/videos/bosch_test.mp4
python src/video_pipeline/video_processing.py --video datasets/videos/bosch_test.mp4 --name bosch_test_detect
python src/video_pipeline/video_processing.py --video datasets/videos/bosch_test.mp4 --track --name bosch_test_track
```

Results (`results/video_pipeline/bosch_test_detect/` and `bosch_test_track/`):

- **Lights work on US footage.** The light model finds at least one light in 6496 of 8334 frames (78%). Tracking gives 147 light tracks; 68 of them have at least 15 boxes (one second of video) and the longest has 697. On the Kraków clip there was a single 2-frame light track. Together with the detection rate, this points to the light type (domain gap), not the pipeline, as the reason for the weak Kraków result. Track counts are only roughly comparable: ByteTrack keeps a lost track for 30 frames, which is 2 s at 15 fps (Bosch) but 1 s at 30 fps (Kraków).
- **No single-frame colour flicker.** No light track flips its colour for one frame and back. 19 of the 147 tracks change colour (22 changes in total). 21 of the changes follow the US light cycle (17 red → green, 2 green → yellow, 2 yellow → red), which looks like real light changes; the single red → yellow change is probably a misclassification. The labels can confirm this.
- **Speed.** 18.1 FPS with tracking and 20.2 FPS detection only, on the same MacBook (M4, MPS).
- **Annotated excerpt.** `bosch_test_track/annotated_excerpt.mp4` shows frames 7734–8183, the 30 s with the most tracked light boxes (926). The full annotated video is too large for git.
- Sign results on this sequence are not checked, because the Bosch labels only cover traffic lights.

## Final models on both videos

Final models: light v3 (YOLO11s) and sign `y11s_1280` (YOLO11s), conf 0.25, imgsz 1280, MacBook M4. All tracking runs use `--smooth 5` (N fixed before looking at any result), so each CSV holds the unsmoothed class (`class_raw`) and the smoothed one (`class_name`).

```bash
python src/video_pipeline/video_processing.py --video datasets/videos/sample_drive.mp4 --name krakow_final_detect
python src/video_pipeline/video_processing.py --video datasets/videos/sample_drive.mp4 --track --smooth 5 --name krakow_final_track
python src/video_pipeline/video_processing.py --video datasets/videos/bosch_test.mp4 --name bosch_v3_detect
python src/video_pipeline/video_processing.py --video datasets/videos/bosch_test.mp4 --track --smooth 5 --track-buffer 30 --name bosch_v3_track_buf30
python src/video_pipeline/video_processing.py --video datasets/videos/bosch_test.mp4 --track --smooth 5 --name bosch_v3_track
```

| Run | Track buffer | Rows (light / sign) | Light tracks (≥ 15 rows) | Longest light track | Light class changes, raw → smoothed | FPS M4 | FPS RTX 4070 |
|---|---|---|---|---|---|---|---|
| `krakow_final_detect` | – | 98 / 437 | – | – | – | 10.8 | 36.3 |
| `krakow_final_track` | 30 frames = 1 s | 3 / 403 | 2 (0) | 2 | 0 → 0 | 10.6 | 35.3 |
| `bosch_v3_detect` | – | 13,721 / 354 | – | – | – | 6.2 | 39.4 |
| `bosch_v3_track_buf30` | 30 frames = 2 s | 10,945 / 231 | 197 (72) | 699 | 33 → 26 | 4.9 | – |
| `bosch_v3_track` | 15 frames = 1 s | 10,935 / 229 | 205 (76) | 699 | 32 → 25 | 5.2 | 38.0 |

- **Track buffer.** With one second instead of two, Bosch gets 8 more light tracks (205 vs 197): a light that is missed for 1–2 s now comes back with a new id. Rows change by only 10 of about 11,000, so the buffer hardly changes what is detected.
- **Smoothing.** On Bosch, majority vote over 5 frames removes 7 of the 32 colour changes inside light tracks (one-second buffer run). The 32 and 25 count every colour change; one-frame flicker (A → B → A on consecutive rows of a track) goes from 4 to 0. Whether the removed changes were errors and the remaining ones are real is measured against the labels by Person 1 and Person 4.
- **Signs on Bosch.** The Bosch sequence has no sign labels and US signs differ from the six European classes, so the 354 sign rows are not scored.
- **Kraków lights.** v3 makes 2 short light tracks (3 rows), so European lights are still mostly missed (domain gap, see above).
- **Sign model and light results.** The light rows (boxes, classes, smoothed classes) are identical to the earlier runs with the `y11n_1280` sign model. Only the light track id numbers differ, because in Ultralytics the two trackers share one id counter.
- **Kraków signs.** With the YOLO11s sign model the tracking run keeps 403 sign rows in 4 tracks (longest 214 rows); the YOLO11n model gave 325 rows in 8 tracks.
- **Speed.** FPS is end to end: decoding, both models, tracking, drawing and writing the video and CSV. Two machines:
  - **RTX 4070 Laptop GPU** (Linux, CUDA, nothing else running; `speed_rtx4070/` holds the four `run_info.txt` files): 36.3 / 35.3 FPS on Kraków and 39.4 / 38.0 FPS on Bosch (detect / track). This is the speed number. The two models take about 15 ms (2 × 7.7 ms, `mean_inference_ms`) of the roughly 26 ms per frame; the rest is decoding, tracking, drawing and writing. CUDA gives slightly different boxes from MPS (0.2–1.6% more rows), so the committed CSVs stay the M4 ones and these runs are used only for speed.
  - **MacBook Air M4** (`Mac16,12`, MPS, no fan): 10.8 / 10.6 FPS on the 20-second Kraków clip. The Bosch runs (6.2 / 5.2) take 22–26 minutes; on a fanless laptop with other apps open they slow down, so they are not a controlled measurement. With the first models (YOLO11n) the same pipeline ran at 18.1–20.2 FPS; both final models are YOLO11s, about 3 times the computation.
  - Person 4's `speed.py` measures the models alone, without decoding, drawing and writing, so its numbers are higher.

Statistics per track run (rows grouped by `(source, track_id)`; a class change is a frame where the class differs from the previous row of the same track):

```python
import pandas as pd
d = pd.read_csv("results/video_pipeline/bosch_v3_track/detections.csv")
t = d[d.source == "light"].groupby("track_id")
n = t.size(); print(len(n), (n >= 15).sum(), n.max())
for col in ["class_raw", "class_name"]:
    print(col, t[col].apply(lambda s: (s != s.shift()).iloc[1:].sum()).sum())
```

## Final videos and frames for the report

The final processed videos are the tracking runs with smoothing (`--track --smooth 5`, run (c) of the plan). H.264 versions (`-crf 28`) are in the repo:

- `krakow_final_track/annotated_small.mp4`: the whole 20-second Kraków clip.
- `bosch_v3_track/annotated_excerpt.mp4`: one minute of Bosch, frames 6000–6899. It is a 60-second window with the most light colour changes after smoothing (8; 14 before smoothing) and 12 light tracks of at least 15 rows.

The full-length videos (Kraków 20 s, Bosch 9 min 16 s, `-crf 23`) are on Google Drive; the link is in the final report. Commands:

```bash
ffmpeg -i results/video_pipeline/krakow_final_track/annotated.mp4 -c:v libx264 -crf 28 -pix_fmt yuv420p -movflags +faststart results/video_pipeline/krakow_final_track/annotated_small.mp4
ffmpeg -i results/video_pipeline/bosch_v3_track/annotated.mp4 -vf "select=between(n\,6000\,6899),setpts=N/15/TB" -r 15 -c:v libx264 -crf 28 -pix_fmt yuv420p -movflags +faststart results/video_pipeline/bosch_v3_track/annotated_excerpt.mp4
```

Frames in `final_frames/` (taken from `annotated.mp4` with `ffmpeg -vf "select=eq(n\,N)" -frames:v 1`; labels show class, track id and confidence):

- `krakow_f0150_yield.png`: the yield sign, track 17, about 22 px wide.
- `krakow_f0450_no_entry.png` and `krakow_f0450_no_entry_zoom4x.png`: the 11-pixel no_entry sign, track 84, full frame and a 4× crop.
- `bosch_f6010_red_to_green.png`: two lights (tracks 2071, 2094) switch to green on this frame after smoothing; the detector saw green from frame 6008 (both lights were missed on 6007).
- `bosch_f6070_lights.png`: three lights with ids, in two states (green 2071 and 2094, red 2125).

Table 12 (final). (a) no tracking, (b) tracking, (c) tracking + `--smooth 5`. (b) and (c) are the same run: smoothing changes only `class_name`, so boxes, tracks and FPS are the same, and (b) is read from `class_raw`. Tracks count every confirmed `(source, track_id)`, lights and signs.

| Video | Run | Boxes | Tracks | Light colour changes | FPS M4 | FPS RTX 4070 |
|---|---|---|---|---|---|---|
| Kraków | (a) `krakow_final_detect` | 535 | – | – | 10.8 | 36.3 |
| Kraków | (b) `krakow_final_track`, `class_raw` | 406 | 6 | 0 | 10.6 | 35.3 |
| Kraków | (c) `krakow_final_track` | 406 | 6 | 0 | 10.6 | 35.3 |
| Bosch | (a) `bosch_v3_detect` | 14,075 | – | – | 6.2* | 39.4 |
| Bosch | (b) `bosch_v3_track`, `class_raw` | 11,164 | 228 | 32 | 5.2* | 38.0 |
| Bosch | (c) `bosch_v3_track` | 11,164 | 228 | 25 | 5.2* | 38.0 |

\* Not a controlled measurement (a 22–26-minute run on the fanless MacBook Air with other apps open); see *Speed* above. The RTX 4070 column is the speed number.

## Degradation runs (Bosch, light model only)

Person 4 made 8 copies of `bosch_test.mp4` with ffmpeg (all 8334 frames, same frame order, H.264 `-crf 18`): `reference` (only re-encoded, the baseline to compare against), `dark` (`eq=brightness=-0.25:contrast=0.8`), `dim` (`eq=brightness=-0.175:contrast=0.6`), `gamma06` / `gamma16` (`eq=gamma=0.6` / `1.6`), `blur15` / `blur30` (`gblur=sigma=1.5` / `3`) and `noise20` (`noise=alls=20:allf=t:all_seed=42`). These are simulated conditions, not real night or rain footage. Each copy was run with the final light model only and without tracking:

```bash
python src/video_pipeline/video_processing.py --video datasets/videos/degraded/bosch_test_dark.mp4 --sources light --name bosch_deg_dark
```

| Run | Light rows | Frames with a light |
|---|---|---|
| `bosch_deg_reference` | 13,596 | 6,853 |
| `bosch_deg_dark` | 13,310 | 6,529 |
| `bosch_deg_dim` | 13,543 | 6,818 |
| `bosch_deg_gamma06` | 14,824 | 6,908 |
| `bosch_deg_gamma16` | 11,985 | 6,715 |
| `bosch_deg_blur15` | 10,789 | 6,278 |
| `bosch_deg_blur30` | 7,207 | 4,607 |
| `bosch_deg_noise20` | 342 | 320 |

- `bosch_deg_reference` keeps 13,596 light rows against 13,721 in `bosch_v3_detect` on the original file, so re-encoding alone changes about 1% of the rows. That is why the degraded copies are compared with `reference`, not with the original.
- These are raw counts. Precision and recall against the labels are computed by Person 4 with `evaluation.py`.
- The FPS in these `run_info.txt` files is not a speed number: the Mac was busy with other work during these runs.

## Integration plan

How the two detection modules are called and combined (code: `video_processing.py`):

1. **Calling the models.** Both are YOLO `.pt` files loaded with `YOLO(path)`: lights from Person 1 (final v3, YOLO11s; classes red, yellow, green, off) and signs from Person 2 (stop, yield, speed_limit, no_entry, priority_road, no_parking). Each frame goes to each model with `imgsz=1280`. Class names come from `model.names`, so nothing is hard-coded.
2. **Tracking.** Each model is called with `model.track(frame, conf=0.1, persist=True, tracker=<run folder>/bytetrack.yaml)`, the Ultralytics ByteTrack settings with `track_buffer` set to one second of video. Every model keeps its own tracker, and afterwards only rows with conf ≥ 0.25 and a confirmed track id are kept.
3. **Combining the boxes.** The rows of both models for a frame are concatenated, each tagged with `source`. There is no cross-model NMS because the class sets do not overlap.
4. **Output.** One annotated video and one `detections.csv` in the common format, plus `run_info.txt` with settings and speed.

Next stage:
- Evaluate on video with labels (Person 4). The Bosch test sequences have light labels; there is no labelled video for signs yet.
- Run on the RTX 4070 machine to get speed numbers comparable with the teammates' GPU numbers.

## Implementation status

| Item | Status | Evidence |
|---|---|---|
| Architecture diagram and shared fields | done | this README, `results/video_pipeline/architecture.png` |
| Sample video, info and sample frames | done | `results/video_pipeline/video_info.txt`, `sample_frames/` |
| Detection on video, COCO baseline | done | `results/video_pipeline/baseline_detect/` |
| Tracking with ids (ByteTrack) | done | `results/video_pipeline/baseline_track/` |
| Both fine-tuned models in one pipeline | done | `results/video_pipeline/finetuned_track/` |
| Speed | measured | MacBook, Apple M4 (MPS), 1280×720 at imgsz 1280: both models + tracking 19.7 FPS end to end (light 3.7 ms, sign 3.5 ms inference per frame); COCO baseline 35.4 FPS detect only, 32.0 FPS with tracking |
| Second test video with labelled US lights (Bosch test set) | done | `results/video_pipeline/bosch_test_detect/`, `bosch_test_track/` |
| Evaluation on labelled video | next stage | Person 4 |
| Class smoothing per track | done | `--smooth N`, `smooth_rows` in `pipeline_utils.py`; final runs `bosch_v3_track*/`, `krakow_final_track/` |
