"""Speed + peak GPU memory of the originals of PP-LCNet doc orientation (Paddle) and UVDoc (PyTorch).

    ref-venvs/paddleocr/bin/python tools/bench_docnets_original.py pplcnet OUT.jsonl [--half]
    fastforks/.venv/bin/python tools/bench_docnets_original.py uvdoc OUT.jsonl [--half]

Same inputs as the portable / kernels rows (`tools/speed_check.py`): 224x224 / 512x512 synthetic uint8 images. Median of
15 calls after 3 warm-ups, CUDA-synchronized, peak GPU memory of the process allocator (reset after the warm-ups).
pplcnet: PaddleX's `inference.json` program on `paddle.inference` (GPU, fp32; `--half` = Paddle's fp16 GPU precision),
the PaddleX transform (resize short side 256, centre crop 224, ImageNet norm) on the host with OpenCV.
uvdoc: the vendored unchanged `model.py` of tanguymagne/UVDoc 4c9b82b, demo.py `unwarp_img` (cv2 resize to 488 x 712,
model, `bilinear_unwarping` at the input size); `--half` = torch.autocast(float16) around the model.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS, WARM = 15, 3


def image(side: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    return cv2.GaussianBlur(rng.integers(0, 256, (side, side, 3), dtype=np.uint8), (0, 0), 3)


def timed(fn, sync):  # noqa: ANN001, ANN201
    t0 = time.perf_counter()
    fn()
    sync()
    first = time.perf_counter() - t0
    for _ in range(WARM):
        fn()
    sync()
    return first


def median_ms(fn, sync, reset):  # noqa: ANN001, ANN201
    reset()
    ts = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts), min(ts)


def _gpu_mb() -> float:
    """This process' GPU memory (MiB) as NVML reports it (context + every allocator pool)."""
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    return next((float(m) for p, m in (ln.split(",") for ln in out.splitlines()) if int(p) == os.getpid()), 0.0)


def pplcnet(half: bool) -> dict:  # noqa: FBT001
    import paddle  # noqa: PLC0415  # ty: ignore[unresolved-import]
    from paddle import inference  # noqa: PLC0415  # ty: ignore[unresolved-import]

    paddle.zeros([1]).numpy()  # CUDA context before the predictor
    base = _gpu_mb()
    t0 = time.perf_counter()
    d = Path.home() / ".cache/fastforks/pplcnet/PP-LCNet_x1_0_doc_ori"
    cfg = inference.Config(str(d / "inference.json"), str(d / "inference.pdiparams"))
    cfg.enable_use_gpu(256, 0, inference.PrecisionType.Half if half else inference.PrecisionType.Float32)
    cfg.disable_mkldnn()
    pred = inference.create_predictor(cfg)
    load = time.perf_counter() - t0
    img = image(224)
    mean, std = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)

    def run() -> None:
        h, w = img.shape[:2]
        s = 256 / min(h, w)
        r = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_LINEAR)
        y, x = (r.shape[0] - 224) // 2, (r.shape[1] - 224) // 2
        c = r[y : y + 224, x : x + 224].astype(np.float32) / 255
        t = ((c - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)
        hdl = pred.get_input_handle(pred.get_input_names()[0])
        hdl.reshape(list(t.shape))
        hdl.copy_from_cpu(t)
        pred.run()
        pred.get_output_handle(pred.get_output_names()[0]).copy_to_cpu()

    sync = paddle.device.synchronize
    first = timed(run, sync)
    ms, mn = median_ms(run, sync, lambda: None)
    used = _gpu_mb() - base  # the predictor's pools: paddle's own allocator counters do not see them
    return {
        "input": "224x224", "ms": ms, "ms_min": mn, "load_s": load, "first_call_s": first,
        "peak_alloc_mb": used, "peak_reserved_mb": used,
        "lib": f"paddlepaddle {paddle.__version__} paddle.inference GPU",
        "commit": "PaddlePaddle/PaddleOCR dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf (PaddleX 3.3.13 doc_img_orientation_classification)",  # noqa: E501
    }  # fmt: skip


def uvdoc(half: bool) -> dict:  # noqa: FBT001
    import torch  # noqa: PLC0415

    sys.path.insert(0, str(ROOT / "src/fastforks/restoration/models/uvdoc/net"))
    import model as uvmodel  # noqa: PLC0415  # ty: ignore[unresolved-import]

    t0 = time.perf_counter()
    net = uvmodel.UVDocnet(num_filter=32, kernel_size=5)
    ckpt = torch.load(Path.home() / ".cache/fastforks/uvdoc/uvdoc.pkl", map_location="cpu", weights_only=True)
    net.load_state_dict(ckpt["model_state"])
    net = net.cuda().eval()
    load = time.perf_counter() - t0
    img = image(512)

    @torch.no_grad()
    def run() -> None:
        h, w = img.shape[:2]
        inp = cv2.resize(img.astype(np.float32) / 255, (488, 712), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(inp).permute(2, 0, 1)[None].cuda()
        warped = torch.from_numpy(img.astype(np.float32) / 255).permute(2, 0, 1)[None].cuda()
        with torch.autocast("cuda", torch.float16, enabled=half):
            points, _ = net(x)
        up = torch.nn.functional.interpolate(points.float(), size=(h, w), mode="bilinear", align_corners=True)
        torch.nn.functional.grid_sample(warped, up.transpose(1, 2).transpose(2, 3), align_corners=True).clamp(0, 1)

    sync = torch.cuda.synchronize
    first = timed(run, sync)
    torch.cuda.reset_peak_memory_stats()
    ms, mn = median_ms(run, sync, lambda: None)
    mb = 1 << 20
    return {
        "input": "512x512", "ms": ms, "ms_min": mn, "load_s": load, "first_call_s": first,
        "peak_alloc_mb": torch.cuda.max_memory_allocated() / mb,
        "peak_reserved_mb": torch.cuda.max_memory_reserved() / mb,
        "lib": f"torch {torch.__version__}",
        "commit": "tanguymagne/UVDoc 4c9b82b537057aff2526e6dd118a847cdd072e82",
    }  # fmt: skip


def main() -> None:
    which, out, half = sys.argv[1], Path(sys.argv[2]), "--half" in sys.argv
    r = {"pplcnet": pplcnet, "uvdoc": uvdoc}[which](half)
    lib, commit = r.pop("lib"), r.pop("commit")
    row = {
        "ref": {"pplcnet": "pplcnet-doc-ori", "uvdoc": "uvdoc"}[which],
        "task": {"pplcnet": "classification", "uvdoc": "restoration"}[which],
        "mode": "upstream" if half else "upstream-default",
        "tier": "upstream16" if half else "upstream",
        "dtype": "float16" if half else "float32",
        "how": ("paddle fp16 GPU precision" if which == "pplcnet" else "autocast") if half else "fp32",
        "note": f"{lib}; original code, authors' host-side pre/post-processing"
        + ("; memory = this process' NVML GPU memory above the idle CUDA context (the predictor's own pools)" if which == "pplcnet" else ""),  # noqa: E501
        **{k: (round(v, 3) if k.startswith("ms") else round(v, 2) if k.endswith("_s") else round(v)) if isinstance(v, float) else v for k, v in r.items()},  # noqa: E501
        "scene": "synthetic", "runs": RUNS,
        "protocol": f"median of {RUNS} after {WARM} warm-up, host uint8 image, CUDA-synchronized, peak reset after warm-up; uvdoc: torch.no_grad",  # noqa: E501
        "gpu": "NVIDIA GeForce RTX 5060 Ti", "date": time.strftime("%Y-%m-%d"), "commit": commit,
        "ff_commit": "", "source": f"dev-repo results 2026-11-30_speed_upstream_{which}.md",
        "command": f"tools/bench_docnets_original.py {which} OUT.jsonl" + (" --half" if half else ""),
    }  # fmt: skip
    with out.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row))


if __name__ == "__main__":
    main()
