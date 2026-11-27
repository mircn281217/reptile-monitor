"""Has the camera moved? Compare today's frame with a reference frame."""
from __future__ import annotations

import math

import cv2
import numpy as np


def estimate_shift(ref_gray: np.ndarray, frame_gray: np.ndarray) -> tuple[float, float]:
    """How far the picture content moved, as (dx, dy) in pixels.

    Positive dx means the content moved to the right, positive dy means down.
    Both inputs are grayscale images of the same size.
    Hint: cv2.phaseCorrelate finds a shift from the images' frequency content. Read its docs
    carefully for which image is "moved" relative to which, and test the sign with the tests.
    Later, as a second exercise, try ORB feature matching with cv2.estimateAffinePartial2D.
    """
    ref = np.asarray(ref_gray, dtype=np.float32)
    frame = np.asarray(frame_gray, dtype=np.float32)
    (dx, dy), _ = cv2.phaseCorrelate(ref, frame)
    return float(dx), float(dy)


def is_drifted(shift: tuple[float, float], tol_px: float = 3.0) -> bool:
    """True if the total shift distance (not one axis) is bigger than tol_px."""
    return bool(math.hypot(shift[0], shift[1]) > tol_px)
