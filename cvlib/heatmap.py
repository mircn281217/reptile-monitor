"""Where did the animal spend time."""
from __future__ import annotations

import numpy as np


def make_heatmap(points: np.ndarray, image_shape: tuple[int, int], bins: tuple[int, int]) -> np.ndarray:
    height, width = image_shape
    rows, cols = bins
    grid = np.zeros((rows, cols), dtype=int)
    for x, y in np.asarray(points, dtype=float):
        if np.isnan(x) or np.isnan(y):
            continue
        if x < 0 or y < 0 or x > width or y > height:
            continue
        col = min(int((x / width) * cols), cols - 1)
        row = min(int((y / height) * rows), rows - 1)
        grid[row, col] += 1
    return grid
    print("counting", x, y)




