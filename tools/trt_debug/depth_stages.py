"""Measure standalone FP32 depth encoders inside their full 994 x 1482 pipelines.

Use a separate process per step and a trusted local directory. Set FASTFORKS_DATA
to the data root. The check compares both outputs on resized real images at the
benchmark size, with metric scores calculated at the ground-truth resolution.

    for step in build check portable time; do
        NVIDIA_TF32_OVERRIDE=0 python tools/trt_debug/depth_stages.py omni-dc "$step" DIR
    done

Run the same steps with moge-3-vitl for the DINOv2 encoder.
MoGe retains sparse refinement in PyTorch. Omni-DC retains the depth prompt,
gradient prediction and conjugate-gradient solve in PyTorch.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import speed_check as bench
from eval_prompt_depth import make_prompt, metrics
from eval_stereo_depth import depth_items
from fastforks import depth
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks._core.export import TensorRTEngine, build_tensorrt
from fastforks._core.files import sha256_of
from fastforks.depth.models.moge.params import grid
from fastforks.depth.models.moge.net import PATCH
from fastforks.depth.models.omni_dc.model import prepare
from fastforks.depth.models.omni_dc.net import mono_size

HEIGHT, WIDTH = 994, 1482
OMNI = "omni-dc"


def normalize(image, rows, cols, mean, std):
    resized = F.interpolate(image, (rows * PATCH, cols * PATCH), mode="bilinear", align_corners=False, antialias=True)
    return ((resized - mean) / std).contiguous()


class DenseEncoder(nn.Module):
    """The dense MoGe encoder after its antialiased resize and normalization."""

    def __init__(self, encoder, rows, cols):
        super().__init__()
        self.backbone = encoder.backbone
        self.layers = encoder.layers
        self.projections = encoder.output_projections
        self.rows, self.cols = rows, cols

    def forward(self, normalized):
        features = self.backbone.get_intermediate_layers(normalized, n=self.layers, return_class_token=True)
        projected = [
            layer(tokens.permute(0, 2, 1).unflatten(2, (self.rows, self.cols)).contiguous())
            for layer, (tokens, _) in zip(self.projections, features, strict=True)
        ]
        return sum(projected), features[-1][1]


class Stage(nn.Module):
    def __init__(self, path, original, omni):
        super().__init__()
        self.engine = TensorRTEngine(path)
        if omni:
            self.pretrained = SimpleNamespace(cls_token=SimpleNamespace(dtype=torch.float32))
        else:
            self.register_buffer("mean", original.image_mean)
            self.register_buffer("std", original.image_std)

    def forward(self, image, rows=None, cols=None):
        if rows is None:
            return self.engine(image.contiguous())
        result = self.engine.run(normalize(image, rows, cols, self.mean, self.std))
        return result["features"], result["class_token"]


def build(model, image, kwargs, path, omni):
    runner = model._runner
    if omni:
        padded, _ = prepare(image, kwargs["prompt_depth"][None, None])
        sample = F.interpolate(padded, mono_size(*padded.shape[-2:]), mode="bicubic", align_corners=True)
        network = runner.net.depth_module
        names = ["disparity"]
    else:
        enc = runner.net.encoder
        rows, cols = grid(HEIGHT, WIDTH, runner.ctx.params.resolution_level)
        sample = normalize(image, rows, cols, enc.image_mean, enc.image_std)
        network = DenseEncoder(enc, rows, cols).eval()
        torch.testing.assert_close(network(sample), enc(image, rows, cols), atol=1e-5, rtol=1e-5)
        names = ["features", "class_token"]
    onnx = path.with_suffix(".onnx")
    start = time.monotonic()
    program = torch.onnx.export(
        network, (sample,), dynamo=True, input_names=["normalized_image"], output_names=names, verbose=False
    )
    program.save(str(onnx), external_data=True)
    exported = time.monotonic()
    del program
    gc.collect()
    torch.cuda.empty_cache()
    build_tensorrt(onnx, path, workspace_gib=2)
    return dict(
        onnx_export_s=exported - start,
        engine_build_s=time.monotonic() - exported,
        network_input=list(sample.shape),
        engine_mb=path.stat().st_size / 2**20,
    )


def compare(model, attr, stage, image, kwargs, gt):
    expected = model(image, **kwargs)
    with patch.object(model._runner.net, attr, stage):
        actual = model(image, **kwargs)
    a, b = expected.depth.float(), actual.depth.float()
    shape = (1, HEIGHT, WIDTH) if image.ndim == 4 else (HEIGHT, WIDTH)
    if a.shape != shape or b.shape != shape:
        raise ValueError(f"Expected {shape}, got {tuple(a.shape)} and {tuple(b.shape)}")
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Nonfinite depth")
    diff = (a - b).abs()
    rel = diff / a.abs().clamp(min=1e-3)
    result = dict(mean_rel=rel.mean().item(), p99_rel=torch.quantile(rel, 0.99).item(), max_abs=diff.max().item())
    if expected.mask is not None:
        result["mask_change"] = (expected.mask != actual.mask).float().mean().item()
    if gt is not None:
        # Keep the native depth evaluation grid. Interpolate each prediction before
        # comparing them, just as in the paired metrics below.
        pair = F.interpolate(torch.stack((a, b))[:, None], size=gt.shape, mode="bilinear", align_corners=False)[:, 0]
        truth = torch.from_numpy(gt).cuda()
        valid = torch.isfinite(truth) & (truth > 0)
        delta = (pair[0] - pair[1]).abs()
        valid_diff = delta[valid]
        result["valid_delta"] = dict(
            pixels=valid_diff.numel(),
            mean_m=valid_diff.mean().item(),
            max_m=valid_diff.max().item(),
            over_10cm=(valid_diff > 0.1).sum().item(),
            over_1pct=(delta > 0.01 * pair[0].abs())[valid].sum().item(),
        )
        i = diff.argmax()
        result["peak"] = dict(
            y=i.item() // WIDTH,
            x=i.item() % WIDTH,
            portable_m=a.flatten()[i].item(),
            staged_m=b.flatten()[i].item(),
            relative=rel.flatten()[i].item(),
        )
        result["portable"] = metrics(a, gt)
        result["staged"] = metrics(b, gt)
    return result


def check(model, attr, path, omni, image, kwargs):
    stage = Stage(path, getattr(model._runner.net, attr), omni)
    synthetic = compare(model, attr, stage, image, kwargs, None)
    cases = depth_items("nyu")[::4] if omni else depth_items("ibims")
    rows = {}
    if len(cases) != (164 if omni else 100):
        raise ValueError("Incomplete depth benchmark data")
    for key, load in cases:
        rgb, gt = load()
        resized = Image.fromarray(rgb).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
        x = torch.from_numpy(np.array(resized)).cuda().permute(2, 0, 1).contiguous()
        prompts = {"prompt_depth": torch.from_numpy(make_prompt(gt)).cuda()} if omni else {}
        rows[key] = compare(model, attr, stage, x, prompts, gt)
        r = rows[key]
        if max(abs(x - y) for x, y in zip(r["portable"][:2], r["staged"][:2], strict=True)) > 0.001:
            raise ValueError(f"{key} depth metrics diverged")
        if r["mean_rel"] > 0.001 or r["p99_rel"] > 0.01 or r.get("mask_change", 0) > 0.001:
            raise ValueError(f"{key} output diverged")
        if len(rows) % 10 == 0:
            print("Checked", len(rows), flush=True)
    return dict(synthetic=synthetic, cases=rows)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ref", choices=(OMNI, "moge-3-vitl"))
    parser.add_argument("step", choices=("build", "check", "time", "portable"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    path = args.directory / f"{args.ref}.engine"
    model = depth.load(args.ref, mode="portable", device="cuda", dtype="float32")
    (image,), kwargs = bench_inputs(model, BenchSize(HEIGHT, WIDTH))
    omni = args.ref == OMNI
    attr = "depth_module" if omni else "encoder"
    net = model._runner.net
    if args.step == "build":
        row = build(model, image, kwargs, path, omni)
    elif args.step == "check":
        row = check(model, attr, path, omni, image, kwargs)
    elif args.step == "portable":
        row = bench.measure(lambda: model(image, **kwargs))
    else:
        original = getattr(net, attr)
        before = bench._device_available()
        start = time.monotonic()
        setattr(net, attr, Stage(path, original, omni))
        torch.cuda.synchronize()
        loaded = time.monotonic() - start
        del original
        gc.collect()
        torch.cuda.empty_cache()
        row = bench.measure(lambda: model(image, **kwargs))
        bench._trt_peaks(row, before, bench._device_available())
        row["engine_load_s"] = loaded
    if args.step != "portable":
        row["engine_sha256"] = sha256_of(path)
    row.update(ref=args.ref, step=args.step, torch=str(torch.__version__), gpu=torch.cuda.get_device_name())
    print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
