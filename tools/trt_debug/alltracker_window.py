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

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_tracking_trt as davis
import speed_check as bench

from fastforks import tracking
from fastforks._core.export import TensorRTEngine, build_tensorrt
from fastforks._core.files import sha256_of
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


def build(net, call, path):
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
    onnx = path.with_suffix(".onnx")
    start = time.monotonic()
    with torch.no_grad():
        torch.onnx.export(
            Window(net).eval(),
            tuple(inputs),
            onnx,
            dynamo=True,
            external_data=False,
            input_names=list(INPUTS),
            output_names=list(OUTPUTS),
        )
    exported = time.monotonic()
    del inputs
    gc.collect()
    torch.cuda.empty_cache()
    build_tensorrt(onnx, path, workspace_gib=3)
    return dict(onnx_export_s=exported - start, engine_build_s=time.monotonic() - exported, onnx_sha256=sha256_of(onnx))


def staged_window(original, engine):
    def run(anchor, features, flow, confidence, iters):
        if len(features) != WINDOW:
            return original(anchor, features, flow, confidence, iters)
        if iters != ITERS:
            raise ValueError("The engine fixes refinement at four iterations")
        result = engine.run(anchor=anchor, features=features, flow_in=flow, conf_in=confidence)
        return tuple(result[name] for name in OUTPUTS)

    return run


def timing(net, call, path):
    gc.collect()
    torch.cuda.empty_cache()
    before = bench._device_available()
    start = time.monotonic()
    engine = TensorRTEngine(path)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    with patch.object(net, "window", staged_window(net.window, engine)):
        row = bench.measure(call)
    bench._trt_peaks(row, before, bench._device_available())
    return dict(row, engine_load_s=elapsed)


def evaluate(model, path):
    module = model.module()
    net = model._runner.net
    run = staged_window(net.window, TensorRTEngine(path))

    def predict(video, queries):
        with patch.object(net, "window", run):
            return module(video, queries)

    davis.evaluate_pair(model.variant.ref, sha256_of(path), path.with_suffix(".jsonl"), module, predict)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ref", choices=("alltracker", "alltracker-tiny"))
    parser.add_argument("step", choices=("build", "time", "portable", "davis"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    folder = args.directory / args.ref
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = folder / "window.engine"
    torch.manual_seed(202)
    model = tracking.load(args.ref, mode="portable", device="cuda", dtype="float16")
    if args.step == "davis":
        evaluate(model, path)
        return
    inputs = bench._tracking_inputs(model, davis.HEIGHT, davis.WIDTH)

    def call():
        return model(*inputs)

    with torch.cuda.stream(torch.cuda.Stream()):
        if args.step == "portable":
            row = bench.measure(call)
        else:
            action = build if args.step == "build" else timing
            row = action(model._runner.net, call, path)
            row["engine_sha256"] = sha256_of(path)
    print(
        json.dumps(
            dict(row, ref=args.ref, step=args.step, torch=str(torch.__version__), gpu=torch.cuda.get_device_name()),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
