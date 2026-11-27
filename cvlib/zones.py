from __future__ import annotations

import numpy as np
import cv2

Point = tuple[float, float]
Shape = list[tuple[float, float]]


def point_in_shape(point: Point, polygon: Shape) -> bool:
    inside = False
    x, y = point
    for i in range(len(polygon)):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % len(polygon)]
        if (y1 > y) != (y2 > y) and x < x1 + (x2 - x1) * (y - y1) / (y2 - y1):
            inside = not inside
    return inside


def mask_overlap_fraction(mask: np.ndarray, polygon: Shape) -> float:
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return 0.0

    polygon_mask = np.zeros(mask.shape, dtype=np.uint8)
    cv2.fillPoly(polygon_mask, [np.asarray(polygon, dtype=np.int32)], 1)
    overlap = np.count_nonzero(mask & polygon_mask.astype(bool))
    return overlap / np.count_nonzero(mask)


def zones_for_point(point: Point, zones: dict[str, Shape]) -> list[str]:
    return [
        zone_name
        for zone_name, polygon in zones.items()
        if point_in_shape(point, polygon)
    ]


point_in_polygon = point_in_shape
Polygon = Shape

OUTSIDE = "outside"
HIDDEN = "hidden"
INFERRED = " (inferred)"


def label_frames(
    points: np.ndarray, zones: dict[str, Shape], fps: float, max_hidden_s: float = 60.0
) -> list[str]:
    """One zone label per frame, keeping measured and inferred labels apart.

    points: array of shape (N, 2) with (x, y) per frame. A NaN row means the animal was not visible.
    Visible frame: name of the first zone containing the point, or "outside".
    Hidden frame: if seen earlier and hidden no longer than max_hidden_s, the last measured label
    plus " (inferred)"; otherwise "hidden".
    """
    labels = []
    last_label = None
    last_seen = None
    for i, point in enumerate(points):
        if np.isnan(point).any():
            if last_label is None:
                labels.append(HIDDEN)
            elif (i - last_seen) / fps <= max_hidden_s:
                labels.append(last_label + INFERRED)
            else:
                labels.append(HIDDEN)
            continue
        names = zones_for_point((point[0], point[1]), zones)
        last_label = names[0] if names else OUTSIDE
        last_seen = i
        labels.append(last_label)
    return labels
