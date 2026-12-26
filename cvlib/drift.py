"""Compare frame with a reference frame."""
from __future__ import annotations

import math

import cv2
import numpy as np


def estimate_shift(ref_gray: np.ndarray, frame_gray: np.ndarray) -> tuple[float, float]:

    ref = np.asarray(ref_gray, dtype=np.float32)
    frame = np.asarray(frame_gray, dtype=np.float32)
    (dx, dy), _ = cv2.phaseCorrelate(ref, frame)
    return float(dx), float(dy)


def is_drifted(shift: tuple[float, float], tol_px: float = 3.0) -> bool:
    return bool(math.hypot(shift[0], shift[1]) > tol_px)
