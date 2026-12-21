"""Measure standalone TensorRT Gaussian heads in an otherwise portable ReSplat run.

Run each step separately, with the same GPU and installed fastforks version.

    python tools/trt_debug/resplat_heads.py resplat-small-dl3dv build /tmp/repro
    python tools/trt_debug/resplat_heads.py resplat-small-dl3dv check /tmp/repro
    python tools/trt_debug/resplat_heads.py resplat-small-dl3dv dtu /tmp/repro --dtu /path/to/dtu/cache
    python tools/trt_debug/resplat_heads.py resplat-small-dl3dv time /tmp/repro

The heads accept fixed-size point arrays. The input-dependent kNN and Gaussian renderer
stay in PyTorch. Timings cover the complete call with eight 512 x 640 images.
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
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _dtu
import speed_check as bench

from fastforks import multiview
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks._core.export import TensorRTEngine, build_tensorrt

HEADS = ("gaussian_head", "update_head")


class HalfHead(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, points):
        with torch.autocast("cuda", dtype=torch.float16):
            return self.layer(points)


class EngineHead(nn.Module):
    def __init__(self, path):
        super().__init__()
        self.engine = TensorRTEngine(path)

    def forward(self, points):
        return self.engine(points.contiguous())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(net, call, folder):
    samples = {}

    def capture(name, args):
        (points,) = args
        sample = samples.setdefault(name, points)
        if points.shape != sample.shape or points.dtype != sample.dtype:
            raise ValueError(f"{name} changed input shape or dtype during refinement")

    handles = [
        getattr(net, name).register_forward_pre_hook(lambda _, args, name=name: capture(name, args)) for name in HEADS
    ]
    try:
        call()
    finally:
        for handle in handles:
            handle.remove()
    paths = {}
    start = time.monotonic()
    for name in HEADS:
        head = HalfHead(getattr(net, name)).eval()
        path = folder / f"{name}.onnx"
        with torch.no_grad():
            torch.onnx.export(
                head,
                (samples[name].contiguous(),),
                path,
                dynamo=True,
                external_data=False,
                input_names=["points"],
                output_names=["activations"],
            )
        paths[name] = path
    exported = time.monotonic()
    del samples
    for name, path in paths.items():
        build_tensorrt(path, folder / f"{name}.engine", workspace_gib=1)
    return dict(
        onnx_export_s=exported - start,
        engine_build_s=time.monotonic() - exported,
        onnx_sha256s={name: digest(path) for name, path in paths.items()},
    )


def install(net, folder):
    for name in HEADS:
        setattr(net, name, EngineHead(folder / f"{name}.engine"))


@torch.inference_mode()
def check(net, call, folder):
    before = call()
    install(net, folder)
    after = call()
    for key in ("depth", "confidence"):
        torch.testing.assert_close(getattr(before, key), getattr(after, key), rtol=0, atol=0)
    errors = {}
    for key in ("means", "rotations", "scales", "harmonics", "opacities"):
        a = getattr(before.gaussians, key)
        b = getattr(after.gaussians, key)
        if a.shape != b.shape or not torch.isfinite(b).all():
            raise ValueError(f"Invalid {key} output")
        delta = (a - b).abs()
        if key == "rotations":
            delta = torch.minimum(delta.norm(dim=-1), (a + b).norm(dim=-1))
        errors[key] = dict(mean=float(delta.mean()), maximum=float(delta.max()))
    return dict(gaussian_errors=errors)


@torch.inference_mode()
def timing(net, call, folder):
    for name in HEADS:
        setattr(net, name, nn.Identity())
    gc.collect()
    torch.cuda.empty_cache()
    before = bench._device_available()
    start = time.monotonic()
    install(net, folder)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    row = bench.measure(call)
    bench._trt_peaks(row, before, bench._device_available())
    return dict(row, engine_load_s=elapsed)


@torch.inference_mode()
def evaluate(model, directory, folder):
    net = model._runner.net
    eager = {name: getattr(net, name) for name in HEADS}
    engines = {name: EngineHead(folder / f"{name}.engine") for name in HEADS}
    rows = []
    for scan in _dtu.SCANS:
        images, cameras, gt = _dtu.sample(directory, scan)
        before = model(images, **cameras)
        for name, engine in engines.items():
            setattr(net, name, engine)
        try:
            after = model(images, **cameras)
        finally:
            for name, head in eager.items():
                setattr(net, name, head)
        for key in ("depth", "confidence"):
            torch.testing.assert_close(getattr(before, key), getattr(after, key), rtol=0, atol=0)
        pred = after.depth[after.views.index(0)].float().cpu().numpy()
        rows.append(dict(scan=scan, **_dtu.metrics(pred, gt, calibrated=True)))
    return dict(per_scan=rows, depth_exact=True, confidence_exact=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ref", choices=("resplat-small-dl3dv", "resplat-base-re10k"))
    parser.add_argument("step", choices=("build", "check", "time", "dtu"))
    parser.add_argument("--dtu", type=Path, help="DTU cache for the optional dtu step")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.step == "dtu" and args.dtu is None:
        parser.error("dtu requires --dtu DIR")
    folder = args.directory / args.ref
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(173)
    model = multiview.load(args.ref, device="cuda", mode="portable", dtype="float16")
    images, kwargs = bench_inputs(model, BenchSize(512, 640, 8))
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.step == "dtu":
            row = evaluate(model, args.dtu, folder)
        else:
            action = {"build": build, "time": timing, "check": check}[args.step]
            row = action(model._runner.net, lambda: model(*images, **kwargs), folder)
    plans = {n: digest(folder / f"{n}.engine") for n in HEADS}
    print(
        json.dumps(
            dict(
                row, ref=args.ref, engine_sha256s=plans, torch=str(torch.__version__), gpu=torch.cuda.get_device_name()
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
