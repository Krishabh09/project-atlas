"""Non-blocking frame API shared by file and live inputs."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import time

import cv2
import numpy as np

if __package__:
    from .segmenter_tracker import Seed, initialize_mask, mask_geometry, track_mask
else:
    from segmenter_tracker import Seed, initialize_mask, mask_geometry, track_mask


@dataclass(frozen=True)
class Keyframe:
    generation: int
    frame_index: int
    timestamp_ms: float
    seed: Seed | None
    error: str | None = None
    absent: bool = False


def _ground_frame(grounder, frame, description, generation, index, timestamp_ms):
    try:
        hint = grounder.ground(frame, description)
        seed = initialize_mask(frame, hint.box) if hint.box is not None else None
        return Keyframe(generation, index, timestamp_ms, seed, absent=hint.box is None)
    except (RuntimeError, ValueError) as error:
        return Keyframe(generation, index, timestamp_ms, None, str(error))


class VisionPipeline:
    def __init__(self, grounder, refresh_ms=2000, retry_ms=180):
        self.grounder = grounder
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vision-grounder")
        self.pending = None
        self.frame_index = 0
        self.generation = 0
        self.description = None
        self.shape = None
        self.refresh_ms = refresh_ms
        self.retry_ms = retry_ms
        self.last_request_ms = -math.inf
        self.retry_after = 0.0
        self.grounded_at = None
        self.seed = None
        self.observation = None
        self.last_mask = None
        self.previous_centroid = None
        self.previous_timestamp = None
        self.last_grounding_error = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        # This happens after the input stream ends. The frame loop never joins the worker.
        self.worker.shutdown(wait=True, cancel_futures=True)

    def _take_keyframe(self, frame, gray, timestamp_ms, observation):
        if self.pending is None or not self.pending.done():
            return observation, False
        future, self.pending = self.pending, None
        try:
            keyframe = future.result()
        except Exception as error:
            self.last_grounding_error = f"Grounding worker failed ({type(error).__name__})."
            self.retry_after = time.monotonic() + 1.0
            return observation, False
        if keyframe.generation != self.generation:
            return observation, False
        self.last_grounding_error = keyframe.error
        if keyframe.error:
            self.retry_after = time.monotonic() + 1.0
        keyframe_age_ms = timestamp_ms - keyframe.timestamp_ms
        if keyframe.absent and keyframe_age_ms <= 500:
            # A recent semantic miss can veto a locally plausible distractor.
            return None, False
        if keyframe.seed is None or keyframe_age_ms > 8000:
            return observation, False

        age = self.frame_index - keyframe.frame_index
        candidate = track_mask(frame, gray, keyframe.seed, keyframe.seed.observation, wide_search=age > 3)
        if candidate is None:
            return observation, False
        if observation is not None:
            # Refresh the appearance only when the new anchor matches the active instance.
            a = candidate.bbox
            b = observation.bbox
            overlap_width = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
            overlap_height = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
            overlap = overlap_width * overlap_height
            if overlap < 0.30 * (a[2] * a[3] + b[2] * b[3] - overlap):
                return observation, False
        self.seed = keyframe.seed
        self.grounded_at = keyframe.timestamp_ms
        return candidate, observation is None

    def process_frame(self, frame: np.ndarray, timestamp: float, description: str) -> dict:
        """Process one BGR frame. timestamp is a nondecreasing input time in milliseconds."""
        started = time.perf_counter()
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("Expected a uint8 BGR image.")
        if not math.isfinite(timestamp) or not description.strip():
            raise ValueError("Expected a finite timestamp and a nonempty description.")
        if self.previous_timestamp is not None and timestamp < self.previous_timestamp:
            raise ValueError("Frame timestamps must be nondecreasing.")
        if (description, frame.shape) != (self.description, self.shape):
            self.description, self.shape = description, frame.shape
            self.generation += 1
            self.observation = self.seed = self.grounded_at = self.previous_centroid = None
            self.last_request_ms = -math.inf
            self.retry_after = 0.0
            self.last_grounding_error = None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        observation = None
        if self.observation is not None:
            observation = track_mask(frame, gray, self.seed, self.observation)
        observation, reacquired = self._take_keyframe(frame, gray, timestamp, observation)
        self.observation = observation
        status = "LOST" if observation is None else ("REACQUIRING" if reacquired else "TRACKING")

        interval = self.refresh_ms if observation is not None else self.retry_ms
        if (self.pending is None and timestamp - self.last_request_ms >= interval
                and time.monotonic() >= self.retry_after):
            self.last_request_ms = timestamp
            self.pending = self.worker.submit(
                _ground_frame, self.grounder, frame.copy(), description, self.generation,
                self.frame_index, timestamp,
            )

        self.last_mask = observation.mask if status == "TRACKING" else np.zeros(frame.shape[:2], np.uint8)
        result = mask_geometry(self.last_mask)
        centroid = result["centroid_px"]
        displacement = velocity = None
        if self.previous_centroid is not None and centroid is not None:
            displacement = [round(now - prev, 3) for now, prev in zip(centroid, self.previous_centroid)]
            dt = (timestamp - self.previous_timestamp) / 1000
            if dt > 0:
                velocity = [round(value / dt, 3) for value in displacement]
        self.previous_centroid, self.previous_timestamp = centroid, timestamp
        latency = (time.perf_counter() - started) * 1000
        result.update(
            frame_idx=self.frame_index,
            timestamp_ms=round(timestamp, 3),
            status=status,
            displacement_px=displacement,
            velocity_px_per_s=velocity,
            fps_instant=round(1000 / max(0.001, latency), 2),
            processing_ms=round(latency, 3),
            vlm_sync_age_ms=round(max(0, timestamp - self.grounded_at), 3) if self.grounded_at is not None else None,
            grounding_error=self.last_grounding_error,
        )
        self.frame_index += 1
        return result
