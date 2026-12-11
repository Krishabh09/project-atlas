"""Run the prompt-driven pipeline on a video, webcam, stream URL, or frame directory."""

import argparse
from itertools import islice
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

if __package__:
    from .grounder import OfflineGrounder, VisionGrounder
    from .pipeline import VisionPipeline
else:
    from grounder import OfflineGrounder, VisionGrounder
    from pipeline import VisionPipeline


HERE = Path(__file__).resolve().parent
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def capture_frames(capture, video: bool, fps: float):
    started = time.monotonic()
    previous = -1.0
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if video:
            timestamp = capture.get(cv2.CAP_PROP_POS_MSEC)
            if not math.isfinite(timestamp) or timestamp <= previous:
                timestamp = max(index * 1000 / fps, previous + 1000 / fps)
        else:
            timestamp = (time.monotonic() - started) * 1000
        previous = timestamp
        yield frame, timestamp
        index += 1


def directory_frames(directory: Path, fps: float, idle_timeout: float):
    """Follow lexicographically named images and return when the producer goes idle."""
    seen = set()
    index = 0
    last_frame = time.monotonic()
    while time.monotonic() - last_frame < idle_timeout:
        paths = sorted(path for path in directory.iterdir() if path.suffix.lower() in _IMAGE_EXTENSIONS)
        for path in paths:
            if path in seen or not path.is_file():
                continue
            frame = cv2.imread(str(path))
            if frame is None:
                continue  # The producer may still be writing this image.
            seen.add(path)
            last_frame = time.monotonic()
            yield frame, index * 1000 / fps
            index += 1
        time.sleep(0.02)


def draw_overlay(frame, mask, result):
    canvas = frame.copy()
    status = result["status"]
    colour = (60, 225, 85) if status == "TRACKING" else (0, 185, 255)
    if result["area_px"]:
        foreground = mask > 0
        canvas[foreground] = (
            0.55 * canvas[foreground] + 0.45 * np.array(colour, dtype=np.float32)
        ).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, colour, 2)
        centre = tuple(round(value) for value in result["centroid_px"])
        cv2.drawMarker(canvas, centre, (255, 255, 255), cv2.MARKER_CROSS, 18, 2)
        if result["orientation_deg"] is not None:
            angle = math.radians(result["orientation_deg"])
            length = max(15, 0.55 * max(result["bbox"][2:]))
            end = (round(centre[0] + length * math.cos(angle)), round(centre[1] + length * math.sin(angle)))
            cv2.arrowedLine(canvas, centre, end, (255, 240, 45), 2, cv2.LINE_AA, tipLength=0.22)
    cv2.rectangle(canvas, (0, 0), (min(345, frame.shape[1] - 1), 34), (23, 23, 23), -1)
    cv2.putText(canvas, f"{status}  |  {result['fps_instant']:.1f} FPS (processing)",
                (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, colour, 1, cv2.LINE_AA)
    return canvas


def run(args):
    cv2.setNumThreads(args.cv_threads)
    grounder = OfflineGrounder() if args.offline else VisionGrounder.from_env(args.env_file)
    capture = None
    writer = None
    source = args.video or args.live
    if args.live and Path(args.live).is_dir():
        fps = args.fps
        frames = directory_frames(Path(args.live), fps, args.idle_timeout)
        paced = True
    else:
        capture = cv2.VideoCapture(int(source) if args.live and source.isdecimal() else source)
        if not capture.isOpened():
            capture.release()
            raise ValueError(f"Could not open input {source!r}.")
        reported = capture.get(cv2.CAP_PROP_FPS)
        fps = reported if math.isfinite(reported) and 1 <= reported <= 240 else args.fps
        frames = capture_frames(capture, bool(args.video), fps)
        paced = bool(args.video)

    try:
        args.out.mkdir(parents=True, exist_ok=True)
        with VisionPipeline(grounder) as pipeline, (args.out / "tracks.jsonl").open("w", encoding="utf-8") as tracks:
            origin = None
            size = None
            previous_error = None
            for frame, timestamp in islice(frames, args.max_frames):
                if paced:
                    if origin is None:
                        origin = time.monotonic() - timestamp / 1000
                    delay = origin + timestamp / 1000 - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                if size is None:
                    width = min(frame.shape[1], args.width)
                    size = (width // 2 * 2, round(frame.shape[0] * width / frame.shape[1]) // 2 * 2)
                    if min(size) < 8:
                        raise ValueError("Input frame dimensions are too small.")
                if (frame.shape[1], frame.shape[0]) != size:
                    frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                result = pipeline.process_frame(frame, timestamp, args.prompt)
                tracks.write(json.dumps(result, allow_nan=False) + "\n")
                if result["grounding_error"] and result["grounding_error"] != previous_error:
                    print(result["grounding_error"], file=sys.stderr)
                previous_error = result["grounding_error"]

                canvas = draw_overlay(frame, pipeline.last_mask, result)
                if writer is None:
                    writer = cv2.VideoWriter(str(args.out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                    if not writer.isOpened():
                        raise ValueError("OpenCV could not open the MP4 writer.")
                writer.write(canvas)
                if args.preview:
                    cv2.imshow("ATLAS Level 3", canvas)
                    if cv2.waitKey(1) & 0xFF in {ord("q"), 27}:
                        break
            if pipeline.frame_index == 0:
                raise ValueError("The input produced no readable frames.")
            print(f"Processed {pipeline.frame_index} frames. Outputs: {args.out}")
    finally:
        if writer is not None:
            writer.release()
        if capture is not None:
            capture.release()
        if args.preview:
            cv2.destroyAllWindows()


def parser():
    command = argparse.ArgumentParser(description=__doc__)
    inputs = command.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--video", help="Video file path.")
    inputs.add_argument("--live", help="Webcam index, stream URL, or frame directory.")
    command.add_argument("--prompt", required=True, help="Plain-English target description.")
    command.add_argument("--offline", action="store_true", help="Use the primary-colour fixture grounder.")
    command.add_argument("--env-file", type=Path, default=HERE / ".env")
    command.add_argument("--out", type=Path, default=HERE / "out")
    command.add_argument("--width", type=int, default=640, help="Maximum processed image width.")
    command.add_argument("--fps", type=float, default=30, help="Directory rate or fallback input FPS.")
    command.add_argument("--cv-threads", type=int, default=2)
    command.add_argument("--max-frames", type=int, default=None)
    command.add_argument("--idle-timeout", type=float, default=5, help="Stop an idle frame directory after this many seconds.")
    command.add_argument("--preview", action="store_true", help="Show live overlay. Press Q or Escape to stop.")
    return command


if __name__ == "__main__":
    command = parser()
    args = command.parse_args()
    if (not args.prompt.strip() or args.width < 8 or not 1 <= args.fps <= 240
            or args.cv_threads < 1 or not math.isfinite(args.idle_timeout) or args.idle_timeout <= 0
            or (args.max_frames is not None and args.max_frames < 1)):
        command.error("Check prompt, width, FPS, thread count, idle timeout and max frames.")
    try:
        run(args)
    except (ValueError, OSError, cv2.error) as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit(130)
