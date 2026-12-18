"""Measure Florence-2 captions using native Transformers on the same input as fastforks bench."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import tempfile
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoProcessor, Florence2ForConditionalGeneration

import speed_check
from fastforks._core import registry
from fastforks._core.bench import synthetic_image


@torch.inference_mode()
def main() -> None:
    """Time one precision in a fresh CUDA process. Emit a single JSON record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=("float16", "float32"), required=True)
    args = parser.parse_args()
    card, variant = registry.resolve_any("florence-2-base")
    dtype = getattr(torch, args.dtype)
    inp = synthetic_image(480, 640, torch.device("cuda"))[0]
    with tempfile.TemporaryDirectory() as tmp:
        for spec, path in zip(variant.weights, registry.weights(card, variant), strict=True):
            target = Path(tmp) / spec.name.removeprefix(variant.id + ".")
            try:
                target.symlink_to(path.resolve())
            except OSError:
                shutil.copyfile(path, target)
        torch.cuda.synchronize()
        start = time.perf_counter()
        m = Florence2ForConditionalGeneration.from_pretrained(tmp, dtype=dtype, local_files_only=True).to("cuda").eval()
        p = AutoProcessor.from_pretrained(tmp, local_files_only=True)
        torch.cuda.synchronize()
        load_s = round(time.perf_counter() - start, 3)

        def caption() -> list[int]:
            levels = inp.mul(255).round_().to(torch.uint8)
            inputs = p(text="<CAPTION>", images=levels, return_tensors="pt").to("cuda", dtype)
            out = m.generate(**inputs, num_beams=3, max_new_tokens=1024)
            ids = out[0].tolist()
            text = p.tokenizer.decode(ids, skip_special_tokens=False)
            p.post_process_generation(text, task="<CAPTION>", image_size=(640, 480))
            return ids

        torch.cuda.empty_cache()
        row = speed_check.measure(caption)
        half = args.dtype == "float16"
        row.update(
            ref=variant.id,
            task=card.task,
            mode="upstream" if half else "upstream-default",
            tier="upstream16" if half else "upstream",
            dtype=args.dtype,
            how="model.half()" if half else "fp32",
            note=f"Transformers {transformers.__version__}, three-beam caption, preprocessing through decoding",
            input="480x640",
            scene="synthetic",
            load_s=load_s,
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            date=dt.datetime.now(dt.timezone.utc).date().isoformat(),
            protocol="first call, 3 warm-ups, peak reset, median of 3 rounds of 5 calls, float RGB CUDA input",
            command=f"python tools/bench_florence2.py --dtype {args.dtype}",
            commit=card.upstream_commit,
            generated_tokens=len(caption()) - 1,
        )
        print(json.dumps(row))


if __name__ == "__main__":
    main()
