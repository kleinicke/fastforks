"""Reproduce the standalone M-LSD TensorRT benchmark with a single CNN output.

    NVIDIA_TF32_OVERRIDE=0 python tools/trt_debug/mlsd.py build /tmp/mlsd
    NVIDIA_TF32_OVERRIDE=0 python tools/trt_debug/mlsd.py check /tmp/mlsd --york /path/to/york_processed.zip
    NVIDIA_TF32_OVERRIDE=0 python tools/trt_debug/mlsd.py time /tmp/mlsd

Run each step separately to keep the TensorRT builder and the validation model out of the measured peak.
The fixed input is one 1080p image. PyTorch handles the usual resize to 512 x 896, decoding and drawing.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import speed_check as bench

from fastforks import edges
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks._core.export import TensorRTEngine, build_tensorrt
from fastforks.edges._runner import detect_size

SIZE = (1080, 1920)
YORK_SHA = "ebe1be5c6dcf22e0a2a2d2a206602d55006a7336e558ebb77fed7616ce90d286"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class ReLU6(nn.Module):
    """Avoid the inaccurate TensorRT 11.4 Conv + Clip fusion without materializing intermediate CNN outputs."""

    def forward(self, x):
        return torch.minimum(torch.relu(x), x.new_tensor(6.0))


def build(plan):
    runner = edges.load("mlsd", mode="portable", dtype="float32", device="cpu")._runner
    net = runner.net
    for name, layer in list(net.backbone.named_modules()):
        if isinstance(layer, nn.ReLU6):
            net.backbone.set_submodule(name, ReLU6())
    shape = (1, 4, *detect_size(*SIZE, runner.ctx.params.short_side))
    graph = plan.with_suffix(".onnx")
    start = time.monotonic()
    with torch.no_grad():
        torch.onnx.export(
            net.eval(),
            (torch.zeros(shape),),
            graph,
            dynamo=True,
            external_data=False,
            input_names=["image"],
            output_names=["maps"],
        )
    exported = time.monotonic()
    build_tensorrt(graph, plan, workspace_gib=2)
    return dict(
        network_input=shape,
        onnx_export_s=exported - start,
        engine_build_s=time.monotonic() - exported,
        onnx_sha256=digest(graph),
    )


def model():
    return edges.load("mlsd", mode="portable", dtype="float32", device="cuda")


def attach(runner, plan):
    engine = TensorRTEngine(plan)
    runner._net = lambda x: engine.run(x.contiguous())["maps"]


@torch.inference_mode()
def check(plan, york):
    from scipy.optimize import linear_sum_assignment

    if digest(york) != YORK_SHA:
        raise ValueError("Unexpected YorkUrban archive")
    m = model()
    runner = m._runner
    reference = runner._net
    attach(runner, plan)
    infer = runner._net
    errors = []
    counts = []
    with ZipFile(york) as archive:
        images = json.loads(archive.read("york_processed/annotations/lines_val2017.json"))["images"]
        for row in images:
            with Image.open(io.BytesIO(archive.read("york_processed/val2017/" + row["file_name"]))) as im:
                image = np.array(im.convert("RGB").resize(SIZE[::-1], Image.Resampling.BILINEAR))
            x = torch.from_numpy(image).permute(2, 0, 1)[None].cuda().float() / 255
            runner._net = reference
            a = runner(x)["lines"][0].cpu().numpy()
            runner._net = infer
            b = runner(x)["lines"][0].cpu().numpy()
            if not len(a) or a.shape != b.shape:
                raise ValueError(f"{row['file_name']} line count changed from {len(a)} to {len(b)}")
            # Ties in confidence can change the order of returned segments. Require a one-to-one match.
            delta = np.abs(a[:, None] - b[None]).max(axis=-1)
            i, j = linear_sum_assignment(delta)
            errors.append(float(delta[i, j].max()))
            counts.append(len(a))
    if len(errors) != 102 or max(errors) >= 0.1:
        raise ValueError(f"Check failed for {len(errors)} images, max coordinate error {max(errors)} px")
    return dict(images=len(errors), segments=sum(counts), max_endpoint_error_px=max(errors), archive_sha256=YORK_SHA)


@torch.inference_mode()
def timing(plan):
    m = model()
    args, kwargs = bench_inputs(m, BenchSize(*SIZE))
    m._runner.net = nn.Identity()
    gc.collect()
    torch.cuda.empty_cache()
    before = bench._device_available()
    attach(m._runner, plan)
    row = bench.measure(lambda: m(*args, **kwargs))
    bench._trt_peaks(row, before, bench._device_available())
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("build", "check", "time"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--york", type=Path)
    args = parser.parse_args()
    if args.step == "check" and not args.york:
        parser.error("check requires --york")
    if os.environ.get("NVIDIA_TF32_OVERRIDE") != "0":
        parser.error("Set NVIDIA_TF32_OVERRIDE=0 before starting Python")
    args.folder.mkdir(parents=True, exist_ok=True)
    plan = args.folder / "mlsd.engine"
    torch.manual_seed(0)
    if args.step == "build":
        result = build(plan)
    else:
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        with torch.cuda.stream(torch.cuda.Stream()):
            result = check(plan, args.york) if args.step == "check" else timing(plan)
    result.update(engine_sha256=digest(plan), gpu=torch.cuda.get_device_name(), torch=str(torch.__version__))
    print(json.dumps(result, allow_nan=False))
