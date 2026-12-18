"""Measure the standalone TensorRT depth decoder in a portable adaptive LoopMap run.

Run each step separately with the official checkpoint and the same GPU.

    python tools/trt_debug/loopmap_depth.py build /tmp/repro
    python tools/trt_debug/loopmap_depth.py check /tmp/repro
    python tools/trt_debug/loopmap_depth.py dtu /tmp/repro --dtu /path/to/dtu/cache
    python tools/trt_debug/loopmap_depth.py portable /tmp/repro
    python tools/trt_debug/loopmap_depth.py time /tmp/repro

The engine decodes the four cached feature maps from the last refinement in
two batches of four images. The encoder, adaptive loop and
cameras stay in PyTorch. The timed call takes eight 512 x 640 images. Keep the engine
and ONNX file private, as they contain weights from the gated checkpoint.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import speed_check as bench

from fastforks import multiview
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks._core.export import TensorRTEngine, build_tensorrt

IMAGE_SHAPE = (1, 8, 3, 416, 512)
START = 17
CHUNK = 4


class Decoder(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, *features):
        # The decoder reads only the shape and device of images.
        images = features[0].new_empty((1, CHUNK, *IMAGE_SHAPE[2:]))
        layers = self.head.intermediate_layer_idx
        tokens = [None] * (max(layers) + 1)
        for layer, feature in zip(layers, features, strict=True):
            tokens[layer] = feature
        return self.head(tokens, images=images, patch_token_start=START)


class EngineHead(nn.Module):
    def __init__(self, path, layers):
        super().__init__()
        self.layers = layers
        self.engine = TensorRTEngine(path)

    def forward(self, outputs, *, images, patch_token_start):
        if tuple(images.shape) != IMAGE_SHAPE or patch_token_start != START:
            raise ValueError("Unexpected LoopMap grid or special token count")
        parts = [
            self.engine(**{f"layer_{i}": outputs[i][:, j : j + CHUNK] for i in self.layers})
            for j in range(0, images.shape[1], CHUNK)
        ]
        return torch.cat(parts, dim=1)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(net, call, folder):
    head = net.dense_head
    samples = {}

    def capture(_, args, kwargs):
        if tuple(kwargs["images"].shape) != IMAGE_SHAPE or kwargs["patch_token_start"] != START:
            raise ValueError("Unexpected LoopMap grid or special token count")
        for i in head.intermediate_layer_idx:
            samples[f"layer_{i}"] = args[0][i][:, :CHUNK]

    with head.register_forward_pre_hook(capture, with_kwargs=True):
        call()
    path = folder / "depth.onnx"
    start = time.monotonic()
    with torch.no_grad():
        torch.onnx.export(
            Decoder(head).eval(),
            tuple(samples.values()),
            path,
            dynamo=True,
            external_data=False,
            input_names=list(samples),
            output_names=["depth"],
        )
    exported = time.monotonic()
    del samples
    build_tensorrt(path, folder / "depth.engine", workspace_gib=3)
    return dict(
        onnx_export_s=exported - start,
        engine_build_s=time.monotonic() - exported,
        onnx_sha256=digest(path),
    )


@torch.inference_mode()
def compare(net, call, engine):
    steps = []
    head = net.dense_head

    def record(_, args, result):
        steps.append(result.stop_steps)

    with net.register_forward_hook(record):
        before = call()
        net.dense_head = engine
        try:
            after = call()
        finally:
            net.dense_head = head
    if len(steps) != 2 or steps[0] != steps[1]:
        raise ValueError(f"Unexpected adaptive stopping decisions {steps}")
    for key in ("intrinsics", "cam_to_world"):
        torch.testing.assert_close(getattr(before, key), getattr(after, key), rtol=0, atol=0)
    if before.views != after.views or not (before.depth > 0).all():
        raise ValueError("Invalid reference or mismatched view order")
    torch.testing.assert_close(after.depth, before.depth, rtol=0.01, atol=0)
    delta = (before.depth - after.depth).abs() / before.depth
    row = dict(steps=steps[0], mean_relative=float(delta.mean()), max_relative=float(delta.max()))
    return row, before, after


@torch.inference_mode()
def check(net, call, folder):
    head = net.dense_head
    engine = EngineHead(folder / "depth.engine", head.intermediate_layer_idx)
    captured = []

    def save(_, args, kwargs):
        captured.append((args, kwargs))

    with head.register_forward_pre_hook(save, with_kwargs=True):
        row, _, _ = compare(net, call, engine)
    ((args, kwargs),) = captured
    row["decoder_ms"] = {
        label: bench.measure(lambda: layer(*args, **kwargs))["ms"]
        for label, layer in (("portable", head), ("tensorrt", engine))
    }
    return row


def scores(output, gt):
    # The uncalibrated protocol in tools/eval_multiview.py uses per-image median scaling.
    valid = gt > 0
    g = gt[valid].astype(np.float64)
    depth = output.depth[output.views.index(0)].float().cpu().numpy()[valid].astype(np.float64)
    depth = depth * np.median(g) / np.median(depth)
    return dict(
        absrel=float(np.mean(np.abs(depth - g) / g)), d125=float(np.mean(np.maximum(depth / g, g / depth) < 1.25) * 100)
    )


@torch.inference_mode()
def evaluate(model, directory, folder):
    net = model._runner.net
    engine = EngineHead(folder / "depth.engine", net.dense_head.intermediate_layer_idx)
    rows = []
    for scan in (1, 9, 24, 33, 75):
        with np.load(directory / f"scan{scan}" / "cache_640x512.npz") as data:
            ids = [24, *data["pairs"][24][:7].tolist()]
            images, gt = data["images"][ids], data["depth_gt"][24]
        row, a, b = compare(net, lambda: model(images), engine)
        rows.append(dict(row, scan=scan, portable=scores(a, gt), tensorrt=scores(b, gt)))
    return dict(per_scan=rows)


@torch.inference_mode()
def timing(net, call, folder):
    layers = net.dense_head.intermediate_layer_idx
    del net.dense_head
    gc.collect()
    torch.cuda.empty_cache()
    before = bench._device_available()
    start = time.monotonic()
    net.dense_head = EngineHead(folder / "depth.engine", layers)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    row = bench.measure(call)
    bench._trt_peaks(row, before, bench._device_available())
    return dict(row, engine_load_s=elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("build", "check", "time", "dtu", "portable"))
    parser.add_argument("--dtu", type=Path, help="DTU cache for the optional dtu step")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.step == "dtu" and args.dtu is None:
        parser.error("dtu requires --dtu DIR")
    folder = args.directory / "loopmap"
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    torch.manual_seed(173)
    model = multiview.load("loopmap", device="cuda", mode="portable", dtype="bfloat16")
    images, kwargs = bench_inputs(model, BenchSize(512, 640, 8))

    def call():
        return model(*images, **kwargs)

    with torch.cuda.stream(torch.cuda.Stream()):
        if args.step == "dtu":
            row = evaluate(model, args.dtu, folder)
        elif args.step == "portable":
            row = bench.measure(call)
        else:
            action = {"build": build, "time": timing, "check": check}[args.step]
            row = action(model._runner.net, call, folder)
    if args.step != "portable":
        row["engine_sha256"] = digest(folder / "depth.engine")
    print(
        json.dumps(
            dict(row, ref="loopmap", step=args.step, torch=str(torch.__version__), gpu=torch.cuda.get_device_name()),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
