"""Generate a demo and verify transport, masking, disappearance, recovery, and CPU throughput."""

import argparse
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event, Thread
import time

import cv2
import numpy as np

from grounder import Grounding, OfflineGrounder, VisionGrounder, decode_grounding
from pipeline import VisionPipeline
from segmenter_tracker import mask_geometry


HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT, FPS = 640, 480, 30
PROMPT = "the red object beside the blue circle"
BACKGROUND = np.full((HEIGHT, WIDTH, 3), (48, 51, 55), np.uint8)
cv2.circle(BACKGROUND, (425, 330), 29, (220, 72, 32), -1)
cv2.line(BACKGROUND, (10, 402), (630, 402), (70, 74, 77), 2)
cv2.putText(BACKGROUND, "ATLAS - CPU VISION FIXTURE", (14, 457),
            cv2.FONT_HERSHEY_SIMPLEX, 0.60, (127, 128, 130), 1, cv2.LINE_AA)


def make_frame(index: int, gaps: bool = True) -> np.ndarray:
    frame = BACKGROUND.copy()
    if gaps and 38 <= index < 71:
        return frame
    origin = 170 if not gaps or index < 71 else 365
    cx = origin + 42 * math.sin(index * 0.065)
    cy = 223 + 25 * math.sin(index * 0.088)
    shape = ((cx, cy), (99, 53), 25 + 10 * math.sin(index * 0.035))
    polygon = np.rint(cv2.boxPoints(shape)).astype(np.int32)
    cv2.fillConvexPoly(frame, polygon, (32, 40, 217))
    cv2.circle(frame, (round(cx), round(cy)), 9, (27, 49, 245), -1)
    return frame


def geometry_test():
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    center = (318, 227)
    dimensions = (120, 55)
    angle = 31
    points = np.rint(cv2.boxPoints((center, dimensions, angle))).astype(np.int32)
    cv2.fillConvexPoly(mask, points, 255)
    measured = mask_geometry(mask)
    assert np.linalg.norm(np.subtract(measured["centroid_px"], center)) < 0.8, measured
    assert abs(measured["area_px"] / math.prod(dimensions) - 1) < 0.04, measured
    assert abs(measured["orientation_deg"] - angle) < 1, measured
    assert measured["bbox"] == list(cv2.boundingRect(points))
    assert mask_geometry(np.zeros_like(mask))["area_px"] == 0
    return measured


def nonblocking_test():
    unblock = Event()
    entered = Event()

    class DelayedGrounder:
        def ground(self, frame, description):
            entered.set()
            unblock.wait(timeout=2)
            return Grounding(None)

    with VisionPipeline(DelayedGrounder()) as pipeline:
        started = time.perf_counter()
        results = [pipeline.process_frame(make_frame(i), i * 33.3, PROMPT) for i in range(5)]
        elapsed = time.perf_counter() - started
        was_pending = entered.wait(timeout=0.25)
        unblock.set()
    assert was_pending
    assert elapsed < 0.35, f"Frame loop waited for grounding ({elapsed:.3f} s)."
    assert all(row["area_px"] == 0 for row in results)
    return round(elapsed * 1000, 2)


def adapter_test():
    received = []

    class LocalEndpoint(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((self.path, self.headers["Authorization"], data))
            response = {"choices": [{"message": {"content": json.dumps({
                "found": True, "bbox_1000": [200, 250, 500, 600],
            })}}]}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), LocalEndpoint) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            grounder = VisionGrounder(f"http://127.0.0.1:{server.server_port}/v1", "dummy", "test-vision")
            ground = grounder.ground(make_frame(0), PROMPT)
        finally:
            server.shutdown()
            thread.join()
    assert ground.box == (128, 120, 192, 168)
    assert decode_grounding({"found": False}, (480, 640)).box is None
    try:
        decode_grounding({"found": True, "bbox_1000": [900, 25, 500, 600]}, (480, 640))
    except ValueError:
        pass
    else:
        raise AssertionError("The adapter accepted an inverted box.")
    path, auth, data = received[0]
    assert (path, auth, data["model"]) == ("/v1/chat/completions", "Bearer dummy", "test-vision")
    content = data["messages"][0]["content"]
    assert PROMPT in content[0]["text"]
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def write_fixture(path: Path, count: int):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not create the demo MP4.")
    try:
        for index in range(count):
            writer.write(make_frame(index))
    finally:
        writer.release()


def verify_output(output: Path, count: int):
    rows = [json.loads(line) for line in (output / "tracks.jsonl").read_text().splitlines()]
    assert len(rows) == count
    assert all(row["area_px"] == 0 and row["status"] == "LOST" for row in rows[45:66])
    assert sum(row["status"] == "TRACKING" for row in rows[5:38]) >= 25
    recovered = [row["status"] for row in rows[71:]]
    assert "REACQUIRING" in recovered
    assert "TRACKING" in recovered[recovered.index("REACQUIRING") + 1:]
    statuses = [row["status"] for row in rows]
    transitions = [value for i, value in enumerate(statuses) if i == 0 or statuses[i - 1] != value]
    video = cv2.VideoCapture(str(output / "annotated.mp4"))
    try:
        assert video.isOpened() and int(video.get(cv2.CAP_PROP_FRAME_COUNT)) == count
    finally:
        video.release()
    return transitions


def integration_test(output: Path):
    count = 112
    input_path = output / "demo_input.mp4"
    write_fixture(input_path, count)
    common = [sys.executable, str(HERE / "runner.py"), "--offline", "--prompt", PROMPT]
    started = time.perf_counter()
    subprocess.run([*common, "--video", str(input_path), "--out", str(output)], check=True)
    video_wall_fps = round(count / (time.perf_counter() - started), 2)
    video_statuses = verify_output(output, count)
    with tempfile.TemporaryDirectory(prefix="atlas-vision-") as tmp:
        root = Path(tmp)
        images = root / "frames"
        images.mkdir()
        for index in range(count):
            assert cv2.imwrite(str(images / f"{index:04}.png"), make_frame(index))
        live_out = root / "out"
        started = time.perf_counter()
        subprocess.run([*common, "--live", str(images), "--max-frames", str(count), "--out", str(live_out)], check=True)
        live_wall_fps = round(count / (time.perf_counter() - started), 2)
        live_statuses = verify_output(live_out, count)
    return {
        "frames_per_input": count,
        "video_transitions": video_statuses,
        "directory_transitions": live_statuses,
        "paced_video_wall_fps_including_io": video_wall_fps,
        "paced_directory_wall_fps_including_io": live_wall_fps,
    }


def benchmark(frame_count: int):
    with VisionPipeline(OfflineGrounder()) as pipeline:
        for i in range(60):
            result = pipeline.process_frame(make_frame(0, gaps=False), i * 1000 / FPS, PROMPT)
            if result["status"] == "TRACKING":
                break
            time.sleep(0.01)
        assert result["status"] == "TRACKING", "Could not warm up the CPU tracker."
        tracked = 0
        latency = []
        started = time.perf_counter()
        for index in range(frame_count):
            frame = make_frame(index, gaps=False)
            result = pipeline.process_frame(frame, (i + 1 + index) * 1000 / FPS, PROMPT)
            latency.append(result["processing_ms"])
            tracked += result["status"] == "TRACKING"
        duration = time.perf_counter() - started
    metrics = {
        "resolution": [WIDTH, HEIGHT], "frames": frame_count, "opencv_threads": cv2.getNumThreads(),
        "wall_seconds": round(duration, 4), "sustained_fps": round(frame_count / duration, 2),
        "mean_frame_ms": round(float(np.mean(latency)), 3),
        "p95_frame_ms": round(float(np.percentile(latency, 95)), 3),
        "tracked_frames": tracked, "logical_cpu_count": os.cpu_count(),
        "includes": "CPU frame generation and frame pipeline, excluding video decoding, overlay and disk I/O",
    }
    assert metrics["sustained_fps"] >= 15, metrics
    assert tracked >= frame_count * 0.95, metrics
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "out")
    parser.add_argument("--frames", type=int, default=300)
    args = parser.parse_args()
    if args.frames < 30:
        parser.error("--frames must be at least 30.")
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    geometry = geometry_test()
    nonblocking_ms = nonblocking_test()
    adapter_test()
    integration = integration_test(args.out)
    report = {
        "passed": True, "geometry": geometry,
        "five_frames_while_grounder_waited_ms": nonblocking_ms, "mock_http_adapter": "passed",
        "integration": integration, "cpu_benchmark": benchmark(args.frames),
    }
    (args.out / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
