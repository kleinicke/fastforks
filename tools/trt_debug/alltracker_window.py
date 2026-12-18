"""Measure standalone TensorRT refinement windows in a full AllTracker call.

Run each step separately for alltracker or alltracker-tiny on the same GPU.

    python tools/trt_debug/alltracker_window.py alltracker-tiny build /tmp/repro
    python tools/trt_debug/alltracker_window.py alltracker-tiny portable /tmp/repro
    python tools/trt_debug/alltracker_window.py alltracker-tiny time /tmp/repro
    python tools/trt_debug/alltracker_window.py alltracker-tiny davis /tmp/repro

Use only engines you built yourself. Timing uses 24 frames at 480 x 854 and 256
queries. DAVIS includes prompts starting later in the clip. TensorRT runs the
16-frame update with the default four refinement steps. Encoding, query groups,
two-frame flow, state handoff and point sampling stay in portable PyTorch.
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
from fastforks.tracking.models.alltracker.net.alltracker import WINDOW

INPUTS = ("anchor", "features", "flow_in", "conf_in")
OUTPUTS = ("flow", "conf", "mask")
ITERS = 4


class Window(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, anchor, features, flow, confidence):
        with torch.autocast("cuda", torch.float16):
            return self.net.window(anchor, features, flow, confidence, ITERS)


def example(net, call):
    inputs = []
    original = net.window

    def capture(anchor, features, flow, confidence, iters):
        if iters != ITERS or len(features) != WINDOW:
            raise ValueError("The benchmark requires default, full-length windows")
        if not inputs:
            # The caller overwrites the flow and confidence buffers for the next window.
            inputs.extend(t.clone() for t in (anchor, features, flow, confidence))
        return original(anchor, features, flow, confidence, iters)

    with patch.object(net, "window", capture):
        call()
    return Window(net), tuple(inputs), INPUTS, OUTPUTS


def staged_window(original, engine):
    def run(anchor, features, flow, confidence, iters):
        if len(features) != WINDOW:
            return original(anchor, features, flow, confidence, iters)
        if iters != ITERS:
            raise ValueError("The engine fixes refinement at four iterations")
        result = engine.run(anchor=anchor, features=features, flow_in=flow, conf_in=confidence)
        return tuple(result[name] for name in OUTPUTS)

    return run


if __name__ == "__main__":
    benchmark(__doc__, ("alltracker", "alltracker-tiny"), "window", example, staged_window)
