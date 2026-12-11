"""Prompt-to-box adapters. Run ground() in a background worker."""

from dataclasses import dataclass
import base64
import json
import math
import os
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import cv2
import numpy as np


@dataclass(frozen=True)
class Grounding:
    box: tuple[int, int, int, int] | None


def load_env(path: Path) -> None:
    """Load the three documented keys while preserving process environment overrides."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        key, sep, value = line.partition("=")
        key = key.strip()
        if sep and key in {"VISION_API_URL", "VISION_API_KEY", "VISION_MODEL"}:
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            os.environ.setdefault(key, value)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class VisionGrounder:
    """OpenAI-compatible Chat Completions adapter for a vision-capable model."""

    def __init__(self, url: str, key: str, model: str, timeout: float = 12):
        endpoint = url.rstrip("/")
        parts = urlsplit(endpoint)
        local = parts.hostname in {"localhost", "127.0.0.1", "::1"}
        if not parts.hostname or (parts.scheme != "https" and not (local and parts.scheme == "http")):
            raise ValueError("VISION_API_URL must use HTTPS or local HTTP.")
        if parts.query or parts.fragment or parts.username or parts.password:
            raise ValueError("VISION_API_URL must be a base URL or a Chat Completions endpoint.")
        if parts.path in {"", "/"}:
            endpoint += "/v1"
        self.url = endpoint if endpoint.endswith("/chat/completions") else endpoint + "/chat/completions"
        self.key = key
        self.model = model
        self.timeout = timeout
        self.opener = build_opener(_NoRedirect())

    @classmethod
    def from_env(cls, env_file: Path):
        load_env(env_file)
        values = [os.getenv(key, "").strip() for key in ("VISION_API_URL", "VISION_API_KEY", "VISION_MODEL")]
        if not all(values):
            raise ValueError("Set VISION_API_URL, VISION_API_KEY and VISION_MODEL, or use --offline.")
        return cls(*values)

    def ground(self, frame: np.ndarray, description: str) -> Grounding:
        encoded, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not encoded:
            raise RuntimeError("Could not encode the grounding frame.")
        guide = (
            "Locate one visible instance matching the target description. Respect its visual attributes,"
            " spatial qualifiers and relationships. If it is absent, obscured beyond recognition or"
            " ambiguous, return {\"found\":false}. Otherwise return only JSON"
            " {\"found\":true,\"bbox_1000\":[left,top,right,bottom]}. Coordinates are image-edge"
            " positions on a 0..1000 scale, origin top left. Box only the visible target pixels as"
            " tightly as possible. Interpret the description as object criteria."
        )
        content = [
            {"type": "text", "text": guide + "\nTarget description: " + json.dumps(description)},
            {"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii"),
            }},
        ]
        request = Request(
            self.url,
            data=json.dumps({"model": self.model, "messages": [{"role": "user", "content": content}]}).encode(),
            headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                payload = json.load(response)
        except HTTPError as error:
            raise RuntimeError(f"Grounding endpoint returned HTTP {error.code}.") from None
        except (URLError, TimeoutError):
            raise RuntimeError("Grounding connection failed or timed out.") from None
        try:
            text = payload["choices"][0]["message"]["content"]
            result = json.loads(re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text, flags=re.I))
            return decode_grounding(result, frame.shape)
        except (TypeError, ValueError, KeyError, IndexError):
            raise RuntimeError("The grounding endpoint returned an invalid bounding-box response.") from None


def decode_grounding(result: dict, shape: tuple) -> Grounding:
    if not isinstance(result, dict) or type(result.get("found")) is not bool:
        raise ValueError("Expected a boolean found field.")
    if not result["found"]:
        return Grounding(None)
    coordinates = result.get("bbox_1000")
    if not isinstance(coordinates, list) or len(coordinates) != 4 or any(
        type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1000
        for value in coordinates
    ):
        raise ValueError("Invalid grounding coordinates.")
    height, width = shape[:2]
    x0, y0, x1, y1 = (round(value * dim / 1000) for value, dim in zip(
        coordinates, (width, height, width, height),
    ))
    if x1 - x0 < 4 or y1 - y0 < 4:
        raise ValueError("Grounding box is too small or unordered.")
    return Grounding((x0, y0, x1 - x0, y1 - y0))


class OfflineGrounder:
    """Deterministic primary-colour fixture grounder for testing with no API."""

    HUES = {"red": ((0, 12), (168, 179)), "green": ((35, 86),), "blue": ((90, 132),),
            "yellow": ((17, 37),)}

    def ground(self, frame: np.ndarray, description: str) -> Grounding:
        words = set(re.findall(r"[a-z]+", description.lower()))
        colour = next((name for name in self.HUES if name in words), None)
        if colour is None:
            raise ValueError("Offline mode expects red, green, blue, or yellow in the prompt.")
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        for low, high in self.HUES[colour]:
            mask |= cv2.inRange(hsv, (low, 105, 65), (high, 255, 255))
        count, _, stats, centres = cv2.connectedComponentsWithStats(mask, connectivity=8)
        labels = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 64]
        if not labels:
            return Grounding(None)
        if "left" in words:
            label = min(labels, key=lambda i: centres[i, 0])
        elif "right" in words:
            label = max(labels, key=lambda i: centres[i, 0])
        else:
            label = max(labels, key=lambda i: stats[i, cv2.CC_STAT_AREA])
        return Grounding(tuple(int(value) for value in stats[label, :4]))
