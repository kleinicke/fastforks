"""cotracker `Params`, importable without PyTorch."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Variant `params`."""

    online: bool  # sliding windows (CoTrackerThreeOnline) or the whole video (CoTrackerThreeOffline)
    window_len: int  # upstream window_len: the time embedding's length (offline: interpolated to the video)
