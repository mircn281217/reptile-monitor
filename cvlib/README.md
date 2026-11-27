# cvlib: the measurement code

Small plain-Python modules that turn tracked positions into numbers. No machine learning lives here.

| file | what it does |
|---|---|
| `zones.py` | which zone a point is in (`point_in_polygon`, `zones_for_point`), mask overlap, and `label_frames`, which keeps seen time and inferred time apart |
| `kinematics.py` | `speeds` (pixels per second, optional smoothing) and `classify_states` (walking / stationary / not_visible) |
| `heatmap.py` | `make_heatmap`: counts seen positions in a coarse grid |
| `drift.py` | `estimate_shift` and `is_drifted`: warns if the camera moved |
| `score.py` | `percent_agreement` and `cohens_kappa` against a human-coded key |

Run the tests:

```bash
cd cvlib
pip install pytest numpy opencv-python-headless
pytest -q
```

Conventions: pixel x goes right, y goes DOWN, arrays are indexed `[row, column] = [y, x]`.
