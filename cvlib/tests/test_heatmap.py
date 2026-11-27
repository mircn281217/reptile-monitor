import numpy as np
from heatmap import make_heatmap


def test_counts_land_in_right_cells():
    # image 100 wide x 50 tall, split into 2 rows x 4 columns (each cell is 25 x 25)
    pts = np.array([[10, 10], [12, 20], [90, 40], [60, 30]], dtype=float)   # (x, y)
    grid = make_heatmap(pts, image_shape=(50, 100), bins=(2, 4))
    assert grid.shape == (2, 4)
    assert grid[0, 0] == 2      # both top-left points
    assert grid[1, 3] == 1      # bottom-right point
    assert grid[1, 2] == 1      # (60, 30) -> row 1, column 2
    assert grid.sum() == 4


def test_nan_points_are_ignored():
    pts = np.array([[10, 10], [np.nan, np.nan], [90, 40]], dtype=float)
    grid = make_heatmap(pts, image_shape=(50, 100), bins=(2, 4))
    assert grid.sum() == 2


def test_points_on_the_far_edge_still_count():
    pts = np.array([[100, 50]], dtype=float)       # exactly the bottom-right corner
    grid = make_heatmap(pts, image_shape=(50, 100), bins=(2, 4))
    assert grid[1, 3] == 1
