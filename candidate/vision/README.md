# ATLAS Level 3 — Prompt-driven video segmentation

A vision-capable model grounds the plain-English target on occasional keyframes. OpenCV initializes a binary mask with GrabCut, then tracks and refines the mask on CPU using local template correlation and a foreground colour model. The pipeline is independent of the robot simulator.

## Quick demo on Windows

From the `project-atlas` repository root in PowerShell, run:

```powershell
py -m pip install -r .\candidate\vision\requirements.txt
py .\candidate\vision\runner.py --offline --prompt "the red object beside the blue circle" --video .\candidate\vision\out\demo_input.mp4 --out .\candidate\vision\out\windows_demo
```

If your Python launcher is named `python`, use it in place of `py`. Open `candidate/vision/out/windows_demo/annotated.mp4` in a video player and `tracks.jsonl` in a text editor. Add `--preview` to display the overlay while the command runs. Press Q or Escape to stop the preview. Offline mode supports primary-colour fixtures and optional left/right qualifiers for evaluation without credentials.

## Live evaluation with an unseen target

Use Python 3.10 or newer. Copy `candidate/vision/.env.example` to `candidate/vision/.env`, or set the three variables in your terminal. Enter the evaluator's **OpenAI-compatible** vision endpoint, API key, and vision-capable model name. The URL can be a base ending in `/v1` or a full Chat Completions URL. Process environment values take precedence over the file. The model receives JPEG keyframes and the description, so use an endpoint approved for the input video. The repository ignores the local `.env` file.

```powershell
# Change the description and input to match the evaluator's test.
py .\candidate\vision\runner.py --prompt "the person holding a backpack" --video "C:\path\to\unseen.mp4" --out .\candidate\vision\out\evaluation
py .\candidate\vision\runner.py --prompt "the silver wrench" --live 0 --preview --out .\candidate\vision\out\live_demo
```

For `--live`, use a webcam index, an OpenCV-readable stream URL, or a directory of images. For a directory feed, write numbered filenames in order, preferably by moving finished images into place. `--fps` sets directory playback timing and `--idle-timeout` controls when an idle directory closes. `--max-frames` bounds the session. Video files are paced at their source timestamps so background grounding can catch up while frames continue to process. A slow or unavailable endpoint can leave the first frames ungrounded.

## Frame API and behaviour

`VisionPipeline(grounder).process_frame(frame, timestamp, description)` accepts a uint8 BGR working frame and a nondecreasing timestamp in milliseconds. It returns a JSON-ready record. The working-frame mask is available separately on `pipeline.last_mask`. Use the pipeline in a context manager to close its worker when the feed ends.

| Component | Responsibility |
|---|---|
| `grounder.py` | Send image-and-prompt requests and validate the model's box or absence response. Provide the offline fixture adapter. |
| `pipeline.py` | Schedule one asynchronous grounding job at a time. Refresh periodically and request a new anchor when lost. Check delayed results against the current frame before trusting them. |
| `segmenter_tracker.py` | Initialize a mask with GrabCut, use fresh image evidence to track it, reject large jumps or area spikes, and compute geometry from the cleaned mask. |
| `runner.py` | Feed the same API from video and live sources, write JSONL, and render the video overlay. |

During `TRACKING`, each row reports centroid in pixels and normalized coordinates, tight `[x, y, w, h]` bounding box, oriented box corners, principal-axis angle, mask area, displacement, velocity, and grounding age. Angles are degrees in image coordinates, where Y increases downward. Axis angle can be null for a nearly isotropic mask. `LOST` and unconfirmed `REACQUIRING` frames have zero mask area. A newly grounded target needs a confirming follow-up frame before the pipeline publishes a tracking mask. Motion metrics reset across lost tracks.

The colour and template tracker can struggle when the target and background have very similar appearance, during abrupt scale changes, or when several nearly identical instances cross. Prompt-level disambiguation depends on the configured vision model. Offline fixture tests and a mock HTTP check verify the local implementation, with the live evaluator model and webcam hardware to be tested at the demo.

## Reproduce verification

```powershell
py .\candidate\vision\test_and_benchmark.py --out .\candidate\vision\out\verification_run
```

The script generates a 640 × 480 clip, verifies the same disappearance and reacquisition sequence through video and frame-directory inputs, tests a mock HTTP adapter, and checks centroid, area and orientation against a synthetic rotated rectangle. It also measures sustained frame-loop throughput, mean latency and p95 latency over 300 frames. The benchmark excludes video decoding, writing and overlay rendering. The included `out/verification.json` records the run used for the Level 3 questionnaire.
