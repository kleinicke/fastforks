"""Measure a standalone TensorRT prediction head in the portable Track-On tracker.

Run each step separately for track-on2 or track-on-r, using only trusted local plans.

    python tools/trt_debug/track_on_head.py track-on2 build /tmp/repro
    python tools/trt_debug/track_on_head.py track-on2 check /tmp/repro
    python tools/trt_debug/track_on_head.py track-on2 portable /tmp/repro
    python tools/trt_debug/track_on_head.py track-on2 time /tmp/repro
    python tools/trt_debug/track_on_head.py track-on2 davis /tmp/repro

Timing includes the full 24-frame tracker at 480 x 854 with 256 user queries and
the default support grid. The engine refines final offsets and visibility only.
The portable decoder updates the memory and selects patches before this stage.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from unittest.mock import patch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trt_debug._staged_tracking import run as benchmark
from fastforks.tracking.models.track_on.net.track_on import Frame


class Head(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, query, value, patch):
        with torch.autocast("cuda", torch.float16):
            return self.net.head(query, Frame([], value, [], value), patch)


def example(net, call):
    original = net.head
    inputs = []

    def capture(query, frame, patch_xy):
        if not inputs:
            inputs.extend((query, frame.value, patch_xy))
        return original(query, frame, patch_xy)

    with patch.object(net, "head", capture):
        call()
    return Head(net), tuple(inputs), ("query", "value", "patch"), ("offset", "visibility")


def staged_head(original, engine):
    del original
    capacity = engine.shapes["query"][0]

    def predict(query, frame, patch_xy):
        n = len(query)
        if n > capacity:
            raise ValueError(f"{n} points exceed the engine capacity of {capacity}")
        if n < capacity:
            # Queries are independent in this head. Inactive ones must never enter memory.
            padding = (0, 0, 0, capacity - n)
            query = nn.functional.pad(query, padding)
            patch_xy = nn.functional.pad(patch_xy, padding)
        result = engine.run(query=query, value=frame.value, patch=patch_xy)
        return result["offset"][:n], result["visibility"][:n]

    return predict


if __name__ == "__main__":
    benchmark(__doc__, ("track-on2", "track-on-r"), "head", example, staged_head)
