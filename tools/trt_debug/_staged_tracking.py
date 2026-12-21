"""Build a fixed tracker stage and measure the full call with that stage installed."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch

import eval_tracking_trt as davis
import speed_check as bench

from fastforks import tracking
from fastforks._core.export import TensorRTEngine, _fix_folded_weight_casts, build_tensorrt
from fastforks._core.files import sha256_of


def build(net, call, path, example):
    module, samples, inputs, outputs = example(net, call)
    onnx = path.with_suffix(".onnx")
    start = time.monotonic()
    with torch.no_grad():
        program = torch.onnx.export(
            module.eval(),
            samples,
            dynamo=True,
            external_data=False,
            input_names=list(inputs),
            output_names=list(outputs),
        )
        _fix_folded_weight_casts(program.model)
        program.save(str(onnx), external_data=False)
    exported = time.monotonic()
    del samples, program
    gc.collect()
    torch.cuda.empty_cache()
    build_tensorrt(onnx, path, workspace_gib=3)
    return dict(onnx_export_s=exported - start, engine_build_s=time.monotonic() - exported, onnx_sha256=sha256_of(onnx))


def timing(net, call, path, method, adapter):
    gc.collect()
    torch.cuda.empty_cache()
    before = bench._device_available()
    start = time.monotonic()
    engine = TensorRTEngine(path)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    with patch.object(net, method, adapter(getattr(net, method), engine)):
        row = bench.measure(call)
    bench._trt_peaks(row, before, bench._device_available())
    return dict(row, engine_load_s=elapsed)


def evaluate(model, path, method, adapter):
    module = model.module()
    net = model._runner.net
    run = adapter(getattr(net, method), TensorRTEngine(path))

    def predict(video, queries):
        with patch.object(net, method, run):
            return module(video, queries)

    davis.evaluate_pair(model.variant.ref, sha256_of(path), path.with_suffix(".jsonl"), module, predict)


def run(description, refs, method, example, adapter):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("ref", choices=refs)
    parser.add_argument("step", choices=("build", "time", "portable", "davis", "check"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    folder = args.directory / args.ref
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = folder / f"{method}.engine"
    torch.manual_seed(202)
    model = tracking.load(args.ref, mode="portable", device="cuda", dtype="float16")
    if args.step == "davis":
        evaluate(model, path, method, adapter)
        return
    inputs = bench._tracking_inputs(model, davis.HEIGHT, davis.WIDTH)

    def call():
        return model(*inputs)

    with torch.cuda.stream(torch.cuda.Stream()):
        if args.step == "portable":
            row = bench.measure(call)
        else:
            net = model._runner.net
            if args.step == "build":
                row = build(net, call, path, example)
            elif args.step == "check":
                expected = bench._trt_reference(model, inputs)
                staged = adapter(getattr(net, method), TensorRTEngine(path))
                with patch.object(net, method, staged):
                    actual = bench._trt_reference(model, inputs)
                row = {"numeric_check": bench._trt_compare(expected, actual)}
            else:
                row = timing(net, call, path, method, adapter)
            row["engine_sha256"] = sha256_of(path)
    print(
        json.dumps(
            dict(row, ref=args.ref, step=args.step, torch=str(torch.__version__), gpu=torch.cuda.get_device_name()),
            allow_nan=False,
        )
    )
