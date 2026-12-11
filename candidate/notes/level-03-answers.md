# Level 3 engineering answers

## 1. Hybrid architecture and sampling rate

A single background worker sends JPEG keyframes and the plain-English prompt to the grounder. The frame loop polls completed jobs and independently tracks or reports loss while a request is in flight. At 640 × 480, the 300-frame synthetic CPU benchmark measured 459.23 FPS, 2.114 ms mean and 2.606 ms p95 with two OpenCV threads. The paced video and frame-directory tests measured 28.23 and 28.97 FPS including input and output.

## 2. Mask image processing

A grounded box seeds GrabCut. Tracking then matches a local template, thresholds a learned foreground colour model, applies morphological opening and closing, and scores connected components using their displacement and area. The cleaned binary mask supplies moments for centroid and principal axis, the tight rectangle, the minimum-area oriented rectangle and pixel area. A synthetic 120 × 55 rectangle centred at (318, 227) and rotated 31° yielded centroid (318, 227), orientation 30.307° and 6,761 foreground pixels within the rasterization tolerance.

## 3. Failure and reacquisition

Weak template evidence, a large jump, an area spike, or an empty component stops the published mask and reports `LOST` with zero area. A fresh grounding result is matched against the current frame, then a follow-up frame must confirm it before the pipeline resumes `TRACKING`. The 112-frame video and directory tests both reported `LOST → REACQUIRING → TRACKING` after disappearance and re-entry.

## 4. Live API readiness

Set `VISION_API_URL`, `VISION_API_KEY` and `VISION_MODEL` in the environment or in `candidate/vision/.env`, using the evaluator's vision-capable OpenAI-compatible endpoint. Run `candidate/vision/runner.py` with `--prompt` and either `--video` or `--live`, and omit `--offline` for live grounding. The adapter was verified against a local mock HTTP endpoint. Near-identical objects crossing or a target blending with the background can still challenge the tracker, and the live evaluator model has yet to be exercised.
