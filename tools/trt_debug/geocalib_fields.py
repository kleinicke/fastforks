"""Measure GeoCalib with only the field predictor in TensorRT.

Run each step separately from the project root using a trusted local directory.
Set FASTFORKS_DATA to the parent of calibration/lamar2k and davis2017.

    NVIDIA_TF32_OVERRIDE=0 python tools/trt_debug/geocalib_fields.py build /tmp/repro
    NVIDIA_TF32_OVERRIDE=0 python tools/trt_debug/geocalib_fields.py check /tmp/repro
    NVIDIA_TF32_OVERRIDE=0 python tools/trt_debug/geocalib_fields.py portable /tmp/repro
    NVIDIA_TF32_OVERRIDE=0 python tools/trt_debug/geocalib_fields.py time /tmp/repro

Each timed call includes preprocessing, field estimation, the iterative camera
fit and output conversion. The 16:9 crops are paired comparisons to portable
FP32. The original ground truth belongs to the uncropped images.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import speed_check as bench

from fastforks import calibration
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks._core.export import TensorRTEngine
from fastforks._core.files import sha256_of
from fastforks.calibration.models.geocalib.model import preprocess

REF = "geocalib-pinhole"
HEIGHT, WIDTH = 1080, 1920


class Fields(torch.nn.Module):
    def __init__(self, runner, names):
        super().__init__()
        self.net = runner.net
        self.runner = runner
        self.names = names

    def forward(self, image):
        fields = self.runner._fields(image)
        return tuple(fields[name] for name in self.names)


def build(runner, image, plan):
    params = runner.ctx.params
    x, _, _ = preprocess(image, params.resize, params.edge)
    names = tuple(runner._fields(x))
    onnx = plan.with_suffix(".onnx")
    start = time.monotonic()
    torch.onnx.export(
        Fields(runner, names).eval(),
        (x.contiguous(),),
        onnx,
        dynamo=True,
        input_names=["rgb"],
        output_names=list(names),
    )
    exported = time.monotonic()
    import tensorrt as trt

    # Timing-based tactic selection changed the final field of view across rebuilds.
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx)):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 * 2**30)
    config.builder_optimization_level = 0
    config.max_aux_streams = 0
    config.clear_flag(trt.BuilderFlag.TF32)
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("TensorRT field predictor build failed")
    plan.write_bytes(bytes(engine))
    return dict(
        onnx_export_s=exported - start,
        engine_build_s=time.monotonic() - exported,
        network_input=list(x.shape),
        engine_mb=plan.stat().st_size / 2**20,
    )


def photos():
    data = Path(os.environ["FASTFORKS_DATA"])
    root = data / "calibration/lamar2k"
    with (root / "images.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if float(row["width"]) > float(row["height"]):
                yield root / "images" / row["fname"]
    root = data / "davis2017/DAVIS/JPEGImages/480p"
    for clip in sorted(root.iterdir()):
        if clip.is_dir():
            yield clip / "00000.jpg"


def check(model, image, engine):
    def fields(x):
        return engine.run(x.contiguous())

    def difference(x):
        expected = model(x)
        with patch.object(model._runner, "_fields", fields):
            actual = model(x)
        diffs = {}
        for name in ("intrinsics", "gravity", "roll", "pitch", "vfov"):
            a, b = getattr(expected, name), getattr(actual, name)
            if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise ValueError(f"invalid {name} output")
            diff = (a - b).abs().max()
            if name in ("roll", "pitch", "vfov"):
                diff = torch.rad2deg(diff)
            diffs[name] = diff.item()
        return diffs

    synthetic = difference(image)
    rows = {}
    for path in photos():
        with Image.open(path) as im:
            rgb = ImageOps.fit(im.convert("RGB"), (WIDTH, HEIGHT), method=Image.Resampling.BILINEAR)
        x = torch.from_numpy(np.array(rgb)).cuda().permute(2, 0, 1)[None].float() / 255
        rows[str(path.relative_to(os.environ["FASTFORKS_DATA"]))] = difference(x)
    landscapes = sum(k.startswith("calibration/") for k in rows)
    if landscapes != 67 or len(rows) - landscapes != 90:
        raise ValueError("Expected 67 LaMAR landscapes and one frame from each of 90 DAVIS clips")
    worst = {k: max(r[k] for r in rows.values()) for k in synthetic}
    for result in (synthetic, worst):
        if max(result[k] for k in ("roll", "pitch", "vfov")) >= 0.001 or result["intrinsics"] >= 0.1:
            raise ValueError(f"Camera predictions diverged {result}")
    return dict(synthetic=synthetic, max_delta=worst, photos=rows)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("build", "check", "time", "portable"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    plan = args.directory / "geocalib-fields.engine"
    model = calibration.load(REF, mode="portable", dtype="float32", device="cuda")
    runner = model._runner
    (image,), _ = bench_inputs(model, BenchSize(HEIGHT, WIDTH))
    if args.step == "build":
        row = build(runner, image, plan)
    elif args.step == "check":
        row = check(model, image, TensorRTEngine(plan))
    elif args.step == "portable":
        row = bench.measure(lambda: model(image))
    else:
        del runner.net.backbone, runner.net.ll_enc, runner.net.perspective_decoder
        torch.cuda.empty_cache()
        before = bench._device_available()
        start = time.monotonic()
        engine = TensorRTEngine(plan)
        torch.cuda.synchronize()
        loaded = time.monotonic() - start
        with patch.object(runner, "_fields", lambda x: engine.run(x.contiguous())):
            row = bench.measure(lambda: model(image))
        bench._trt_peaks(row, before, bench._device_available())
        row["engine_load_s"] = loaded
    if args.step != "portable":
        row["engine_sha256"] = sha256_of(plan)
    row.update(ref=REF, step=args.step, torch=str(torch.__version__), gpu=torch.cuda.get_device_name())
    print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
