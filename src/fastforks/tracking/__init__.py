"""Point tracking: `load(model_id)` returns a callable `TrackingModel` giving a `TrackingResult`.

```python
from fastforks import tracking

model = tracking.load("tapnext")
result = model(frames, queries)  # frames: [T, H, W, 3] uint8 (or a list of images); queries: [Q, 3] (t, x, y) pixels
result.tracks  # [T, Q, 2] float32: (x, y) of every query point in every frame, in pixels
result.visibility  # [T, Q] float32 in [0, 1]: probability that the point is visible in the frame
result.visible  # [T, Q] bool: visibility > 0.5
```

A query is a point in one frame (`t`, pixel `x`, `y`); the model tracks it through the whole video. Models that run
online (TAPNext) report nothing before a query's frame: their tracks there are the model's guess with a low visibility.

Multi-object tracking by detection (ByteTrack): `fastforks.detection.track_objects` / `ByteTracker`.

Temporal filters for tracks and camera paths (plain PyTorch, any device):

```python
from fastforks.tracking import OneEuroFilter, smooth_path

smooth = smooth_path(result.tracks, sigma=3.0, mask=result.visible)  # offline: Gaussian over time, gaps filled
f = OneEuroFilter(rate=30.0, min_cutoff=1.0, beta=0.01)  # online: one call per frame, less lag on fast motion
live = [f(frame_tracks) for frame_tracks in result.tracks]
```
"""

from fastforks._core.arguments import renamed_attributes
from fastforks._core.shared_types import OLD_TASK_NAMES
from fastforks.tracking._api import TrackingModel, TrackingResult, list_models, load, model_card
from fastforks.tracking.filters import OneEuroFilter, smooth_path

__all__ = [
    "OneEuroFilter",
    "TrackingModel",
    "TrackingResult",
    "list_models",
    "load",
    "model_card",
    "smooth_path",
]

__getattr__ = renamed_attributes(__name__, OLD_TASK_NAMES)  # the shared types: `fastforks.<Name>`
