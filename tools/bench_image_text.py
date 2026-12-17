"""Speed and peak memory of CLIP, BioCLIP and SigLIP 2 against transformers or OpenCLIP.

    python tools/bench_image_text.py REF DEVICE [--runs N] > row.json     # one JSON line per (tower, dtype)

Image tower: one 480 x 640 synthetic RGB image (uint8) per call; original = the model's `AutoImageProcessor` +
`get_image_features`, ours = `model(uint8 tensor)` (resize / crop / normalise on the device). Text tower: 16 prompts per
call; original = `AutoTokenizer` + `get_text_features`, ours = `model.encode_text`. Median of `--runs` calls after 3
warm-ups (CUDA-synchronised); peak memory = max allocated / reserved after a reset, weights included. `fp16` = the
original with `.half()` and ours `dtype="float16"` (CUDA only). BioCLIP uses open-clip-torch 4.3.0 with its own
PIL transform and tokenizer. The text test rotates prompts so the warm runs exercise the text tower. A separate
cached row measures repeated identical prompts in FastForks. Pass --bench-input for the textured image used in
the speed table, rounded to the nearest byte for the reference image processor.
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent / "golden"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
PROMPTS = [f"a photo of {x}" for x in ("a dog", "a cat", "a red car", "an astronaut", "a mountain lake", "a plate of food", "a city street at night", "a person riding a bike", "a wooden chair", "a snowy forest", "a small boat", "a bowl of fruit", "a bridge", "a tall building", "a flower", "a train")]  # fmt: skip # noqa: E501


def measure(fn, runs: int, device: str) -> dict:  # noqa: ANN001
    cuda = device == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    fn()
    sync()
    first = time.perf_counter() - t0
    for _ in range(2):
        fn()
    times = []
    for _ in range(runs):
        sync()
        t = time.perf_counter()
        fn()
        sync()
        times.append((time.perf_counter() - t) * 1e3)
    out = {
        "ms": round(statistics.median(times), 2),
        "ms_min": round(min(times), 2),
        "runs": runs,
        "first_call_s": round(first, 2),
    }
    if cuda:
        out |= {
            "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20),
            "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20),
        }
    return out


def _prompts() -> itertools.cycle[list[str]]:
    """Rotate the same prompt set so each group misses the bounded text embedding cache."""
    return itertools.cycle([PROMPTS[i:] + PROMPTS[:i] for i in range(len(PROMPTS))])


def _bio(a: argparse.Namespace, wdir: Path, img: np.ndarray, dtype: str) -> tuple[float, dict]:
    from bioclip_text import reference  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    t0 = time.perf_counter()
    net, preprocess, tokenize = reference(wdir, a.ref)
    dt = torch.float16 if dtype == "float16" else torch.float32
    net.to(a.device, dt)
    load = round(time.perf_counter() - t0, 2)
    texts = _prompts()

    with torch.inference_mode():
        image = measure(
            lambda: net.encode_image(preprocess(Image.fromarray(img))[None].to(a.device, dt), normalize=True),
            a.runs,
            a.device,
        )
        text = measure(lambda: net.encode_text(tokenize(next(texts)).to(a.device), normalize=True), a.runs, a.device)
    return load, {"image": image, "text": text}


def original(a: argparse.Namespace, wdir: Path, img: np.ndarray, dtype: str) -> tuple[float, dict]:
    """Load time and image / text rows of the transformers model in `dtype`."""
    from image_text import REFS, reference  # noqa: PLC0415

    if a.ref in {"bioclip-text", "bioclip-2-text"}:
        return _bio(a, wdir, img, dtype)
    repo, revision, kind = REFS[a.ref]
    n = 64 if kind == "siglip" else 77
    texts = [t.lower() for t in PROMPTS] if kind == "siglip" else PROMPTS
    t0 = time.perf_counter()
    net, proc, tok = reference(repo, revision, wdir)
    net = net.to(a.device, torch.float16 if dtype == "float16" else torch.float32)
    load = round(time.perf_counter() - t0, 2)

    def orig_img() -> torch.Tensor:
        with torch.inference_mode():
            x = proc(images=img, return_tensors="pt")["pixel_values"].to(a.device, net.dtype)
            return net.get_image_features(pixel_values=x)

    def orig_txt() -> torch.Tensor:
        b = tok(texts, padding="max_length", max_length=n, truncation=True, return_tensors="pt").to(a.device)
        kw = {"input_ids": b["input_ids"]} if kind == "siglip" else dict(b)
        with torch.inference_mode():
            return net.get_text_features(**kw)

    return load, {"image": measure(orig_img, a.runs, a.device), "text": measure(orig_txt, a.runs, a.device)}


def one(a: argparse.Namespace, wdir: Path, img: np.ndarray, dtype: str) -> dict:
    """Original and fastforks, image and text tower, in `dtype`."""
    from fastforks import retrieval  # noqa: PLC0415

    load, orig = original(a, wdir, img, dtype)
    row = {"original_load_s": load}
    res = {"original": orig}
    if a.device == "cuda":
        torch.cuda.empty_cache()
    t0 = time.perf_counter()
    m = retrieval.load(a.ref, device=a.device, dtype=dtype)
    row["load_s"] = round(time.perf_counter() - t0, 2)
    x = torch.from_numpy(img).permute(2, 0, 1).to(a.device)
    prompts = _prompts()
    res["fastforks"] = {
        "image": measure(lambda: m(x), a.runs, a.device),
        "text": measure(lambda: m.encode_text(next(prompts)), a.runs, a.device),
        "text_cached": measure(lambda: m.encode_text(PROMPTS), a.runs, a.device),
    }
    return {
        "ref": a.ref,
        "device": a.device,
        "dtype": dtype,
        "mode": m.backend.mode,
        "input": "480x640 uint8 synthetic RGB, 16 prompts",
        "scene": "synthetic (fastforks bench)" if a.bench_input else "synthetic (uniform noise)",
        **row,
        "results": res,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("ref")
    p.add_argument("device", choices=["cpu", "cuda"])
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--bench-input", action="store_true", help="use the speed table image instead of random noise")
    a = p.parse_args()
    from fastforks._core import registry  # noqa: PLC0415

    card, variant = registry.resolve("retrieval", a.ref)
    paths = registry.weights(card, variant)
    with tempfile.TemporaryDirectory(prefix="ff-w-") as directory:
        wdir = Path(directory)
        for w, f in zip(variant.weights, paths, strict=True):
            if variant.params.get("open_clip"):
                (wdir / w.name).symlink_to(Path(f).resolve())
                continue
            name = w.name.split(".", 1)[1]
            if name not in ("config.json", "vocab.json", "merges.txt", "tokenizer.json"):
                (wdir / name).symlink_to(Path(f).resolve())
        if a.bench_input:
            from fastforks._core.bench import synthetic_image  # noqa: PLC0415

            image = synthetic_image(480, 640, torch.device("cpu"))[0]
            img = (image * 255).round().byte().permute(1, 2, 0).contiguous().numpy()
        else:
            img = (np.random.RandomState(0).rand(480, 640, 3) * 255).astype(np.uint8)
        gpu = torch.cuda.get_device_name() if a.device == "cuda" else "CPU"
        for dtype in ("float32", "float16") if a.device == "cuda" else ("float32",):
            print(json.dumps({**one(a, wdir, img, dtype), "gpu": gpu, "torch": torch.__version__}), flush=True)


if __name__ == "__main__":
    main()
