"""Mask initialization, frame-to-frame localization, and mask geometry on CPU."""

from dataclasses import dataclass
import math

import cv2
import numpy as np


_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_BINS = 4096


@dataclass
class Observation:
    mask: np.ndarray
    bbox: tuple[int, int, int, int]
    template: np.ndarray
    template_offset: tuple[int, int]
    area: int


@dataclass
class Seed:
    foreground: np.ndarray
    observation: Observation


def clean_mask(mask: np.ndarray) -> np.ndarray:
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _KERNEL)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, _KERNEL)


def padded_box(box, shape, padding):
    x, y, width, height = box
    frame_height, frame_width = shape[:2]
    return (
        max(0, x - padding), max(0, y - padding),
        min(frame_width, x + width + padding), min(frame_height, y + height + padding),
    )


def _palette(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.uint16) >> 4
    return lab[:, :, 0] * 256 + lab[:, :, 1] * 16 + lab[:, :, 2]


def _observation(gray, local_mask, x0, y0):
    bx, by, width, height = cv2.boundingRect(local_mask)
    box = (x0 + bx, y0 + by, width, height)
    left, top, right, bottom = padded_box(box, gray.shape, 6)
    template = gray[top:bottom, left:right].copy()
    mask = np.zeros(gray.shape, np.uint8)
    mask[y0:y0 + local_mask.shape[0], x0:x0 + local_mask.shape[1]] = local_mask
    return Observation(mask, box, template, (box[0] - left, box[1] - top), cv2.countNonZero(local_mask))


def initialize_mask(frame: np.ndarray, box) -> Seed | None:
    """Seed a pixel mask with GrabCut in a padded crop, then learn foreground colours."""
    x, y, width, height = box
    left, top, right, bottom = padded_box(box, frame.shape, max(8, round(max(width, height) * 0.22)))
    crop = frame[top:bottom, left:right]
    scale = min(1.0, 256 / max(crop.shape[:2]))
    work = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else crop
    rx = max(1, round((x - left) * scale))
    ry = max(1, round((y - top) * scale))
    rw = min(work.shape[1] - rx - 1, round(width * scale))
    rh = min(work.shape[0] - ry - 1, round(height * scale))
    if min(rw, rh) < 4:
        return None

    labels = np.zeros(work.shape[:2], dtype=np.uint8)
    bg = np.zeros((1, 65), dtype=np.float64)
    fg = np.zeros_like(bg)
    try:
        cv2.grabCut(work, labels, (rx, ry, rw, rh), bg, fg, 2, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    mask = (labels & 1).astype(np.uint8) * 255
    if scale < 1:
        mask = cv2.resize(mask, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)
    count, components, stats, _ = cv2.connectedComponentsWithStats(clean_mask(mask), connectivity=8)
    if count <= 1:
        return None
    label = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    mask = (components == label).astype(np.uint8) * 255
    area = int(stats[label, cv2.CC_STAT_AREA])
    if area < max(36, width * height * 0.07) or area > frame.shape[0] * frame.shape[1] * 0.85:
        return None

    palette = _palette(crop)
    fg_counts = np.bincount(palette[mask > 0], minlength=_BINS)
    bg_counts = np.bincount(palette[mask == 0], minlength=_BINS)
    fg_frequency = fg_counts / fg_counts.sum()
    bg_frequency = bg_counts / max(1, bg_counts.sum())
    foreground = (fg_counts >= 2) & (fg_frequency > 2.2 * bg_frequency)
    if not foreground.any():
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return Seed(foreground, _observation(gray, mask, left, top))


def track_mask(frame, gray, seed: Seed, previous: Observation, wide_search=False) -> Observation | None:
    """Use template motion as a prior and require a new colour-supported mask."""
    x, y, width, height = previous.bbox
    pad = max(14, round(max(width, height) * 0.65))
    if wide_search:
        pad = max(frame.shape[:2])
    left, top, right, bottom = padded_box(previous.bbox, frame.shape, pad)
    search = gray[top:bottom, left:right]
    template = previous.template
    if search.shape[0] < template.shape[0] or search.shape[1] < template.shape[1]:
        return None
    # Flat templates can produce a perfect normalized correlation everywhere.
    if float(template.std()) < 3:
        return None
    response = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (mx, my) = cv2.minMaxLoc(response)
    if score < (0.52 if wide_search else 0.35):
        return None
    prediction = (left + mx + previous.template_offset[0], top + my + previous.template_offset[1], width, height)

    margin = max(7, round(max(width, height) * 0.27))
    left, top, right, bottom = padded_box(prediction, frame.shape, margin)
    fresh_mask = seed.foreground[_palette(frame[top:bottom, left:right])].astype(np.uint8) * 255
    count, labels, stats, centers = cv2.connectedComponentsWithStats(clean_mask(fresh_mask), connectivity=8)
    px = prediction[0] + width / 2 - left
    py = prediction[1] + height / 2 - top
    best_score = math.inf
    best = 0
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if not (max(32, previous.area * 0.35, seed.observation.area * 0.22)
                <= area <= min(previous.area * 2.4, seed.observation.area * 3.5)):
            continue
        cx, cy = centers[label]
        distance = math.hypot((cx - px) / max(width, 8), (cy - py) / max(height, 8))
        if distance > 0.68:
            continue
        if not wide_search:
            jump = math.hypot(cx + left - x - width / 2, cy + top - y - height / 2)
            if jump > max(18, max(width, height) * 0.8):
                continue
        cost = distance + 0.18 * abs(math.log(area / previous.area))
        if cost < best_score:
            best_score = cost
            best = label
    if not best:
        return None
    component = (labels == best).astype(np.uint8) * 255
    return _observation(gray, component, left, top)


def mask_geometry(mask: np.ndarray) -> dict:
    height, width = mask.shape
    x, y, w, h = cv2.boundingRect(mask)
    if not w or not h:
        return dict(centroid_px=None, centroid_norm=None, bbox=None, oriented_bbox=None,
                    orientation_deg=None, area_px=0, area_pct=0.0)
    crop = mask[y:y + h, x:x + w]
    moments = cv2.moments(crop, binaryImage=True)
    area = moments["m00"]
    cx = x + moments["m10"] / area
    cy = y + moments["m01"] / area
    axis_delta = moments["mu20"] - moments["mu02"]
    axis_cross = 2 * moments["mu11"]
    # An axis is ambiguous for near-isotropic shapes such as a circle.
    anisotropy = math.hypot(axis_delta, axis_cross) / max(1, moments["mu20"] + moments["mu02"])
    angle = math.degrees(0.5 * math.atan2(axis_cross, axis_delta)) if anisotropy >= 0.02 else None
    points = cv2.findNonZero(crop)
    oriented = cv2.boxPoints(cv2.minAreaRect(points)) + (x, y)
    return dict(
        centroid_px=[round(cx, 3), round(cy, 3)],
        centroid_norm=[round(cx / max(1, width - 1), 6), round(cy / max(1, height - 1), 6)],
        bbox=[x, y, w, h], oriented_bbox=[[round(float(v), 3) for v in point] for point in oriented],
        orientation_deg=round(angle, 3) if angle is not None else None,
        area_px=int(area), area_pct=round(100 * area / (width * height), 5),
    )
