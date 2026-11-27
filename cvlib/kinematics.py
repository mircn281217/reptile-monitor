from __future__ import annotations

import numpy as np


def speeds(centroids: np.ndarray, fps: float, smooth: int = 1) -> np.ndarray:
    steps = np.diff(centroids, axis=0)
    distances = np.linalg.norm(steps, axis=1)
    speed = distances * fps
    if smooth <= 1:
        return speed

    half = smooth // 2
    smoothed = []
    for i in range(len(speed)):
        window = speed[max(0, i - half) : i + half + 1]
        if np.isnan(speed[i]):
            smoothed.append(np.nan)
        else:
            smoothed.append(np.nanmean(window))
    return np.array(smoothed)



def classify_states(
    speed: np.ndarray, walk_thresh: float, still_thresh: float, min_run: int = 1
) -> list[str]:
    """Label each speed sample "walking", "stationary" or "not_visible".

    Rules:
    - NaN speed -> "not_visible".
    - speed >= walk_thresh -> "walking".
    - speed < still_thresh -> "stationary".
    - in between: keep the previous state (start as "stationary"). This stops the label flickering
      when the speed hovers near one threshold.
    - min_run: after labelling, any run of the same state that is shorter than min_run samples is
      replaced by the state just before it. A short run at the very start has nothing before it, so
      leave it. Do not change "not_visible" runs.
    """
    # pass 1: label every sample
    states = []
    current = "stationary"
    for s in speed:
        if np.isnan(s):
            states.append("not_visible")
            continue
        if s >= walk_thresh:
            current = "walking"
        elif s < still_thresh:
            current = "stationary"
        states.append(current)

    # pass 2: short runs take the state just before them
    start = 0
    while start < len(states):
        end = start
        while end < len(states) and states[end] == states[start]:
            end += 1
        too_short = end - start < min_run
        has_before = start > 0
        if too_short and has_before and states[start] != "not_visible" and states[start - 1] != "not_visible":
            for i in range(start, end):
                states[i] = states[start - 1]
        start = end
    return states
