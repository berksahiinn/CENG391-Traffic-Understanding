# Kraków clip: traffic sign ground truth

Manual sign labels for the 20 s Kraków driving clip used by the video pipeline
(`datasets/videos/sample_drive.mp4`, 600 frames, 30 fps, 1280x720, not in git; see
`src/video_pipeline/README.md` for the source and how the clip was cut). Labelled by Berk Şahin
(Person 2) on 2026-12-23 in CVAT (app.cvat.ai), rectangle tracks with linear interpolation
between keyframes, exported as **MOT 1.1**.

## Files

| File | Content |
|---|---|
| `gt/gt.txt` | One box per line: `frame, track_id, x, y, w, h, not_ignored, class_id, visibility` |
| `gt/labels.txt` | Class names; `class_id` in gt.txt is the 1-based line number |

- `frame` is **1-based** (MOT convention): `frame_index` of the pipeline's `detections.csv` = `frame - 1`.
- `x, y` = top-left corner, `w, h` = width and height, in pixels of the 1280x720 frame.
- Class names are the same as the sign model (`stop, yield, speed_limit, no_entry, priority_road, no_parking`).

## Content

3 tracks, 451 boxes (0-based frame_index):

| Track | Class | Frames | Box height |
|---|---|---|---|
| 1 | yield | 95-205 | 9.6 to 85.1 px |
| 2 | yield | 246-315 | 15.1 to 54.0 px |
| 3 | no_entry | 330-599 | 6.1 to 13.9 px |

Boxes per class: yield 181, no_entry 270. By box height (the frame is 1280 px wide, so this is also
the height at model input with imgsz 1280): <10 px 233, 10-20 px 125, >=20 px 93.

## Labelling rules

- Label every sign of the 6 classes that faces the camera. Tight box around the sign plate, without the pole.
- A track starts at the first frame where the sign can be recognised as a sign of its class and
  ends (outside) when more than half of the sign has left the image.
- Not labelled: back sides of signs, signs whose class cannot be identified even when zoomed in,
  and signs outside the 6 classes. Similar-looking signs that were deliberately NOT labelled in this
  clip: end of priority road (yellow diamond with black stripes, above yield 1), end of 30 km/h zone
  (square sign, frames ~230-270), a white prohibition sign with a black symbol (left side, ~frame 475),
  parking, pedestrian crossing and blue mandatory-direction signs.
- Yield 1 is visible as a very small, blurred sign from about frame 75; the track was started at
  frame 95, where its shape is clear (annotator's decision).
- In the last frames of the two yield tracks the sign grows quickly, so keyframes were set every
  few frames there; linear interpolation in between can still be off by a few pixels.

## Checks done

Every track was drawn on the video frames and checked visually after export (box on the sign,
correct start and end). An earlier export had yield 2 on the wrong sign and an extra track;
both were fixed before this version.

## Limitations

- One annotator, one 20 s clip, only 3 physical signs (2 classes). Video results from this clip
  are a small sanity check, not a benchmark.
- Interpolated boxes between keyframes are approximate (a few pixels).
