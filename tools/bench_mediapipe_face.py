"""Speed + memory of the MediaPipe Face Landmarker: Google's `mediapipe` Tasks runtime vs the fastforks port.

    ours:      fastforks/.venv/bin/python tools/bench_mediapipe_face.py ours IMAGE.jpg OUT.jsonl [--dtype float16]
    original:  ref-venvs/mediapipe/bin/python tools/bench_mediapipe_face.py original IMAGE.jpg OUT.jsonl TASK

Real face image (the detector must find a face, so the mesh network runs): `native` = 256x256 crop of the face (the
mesh network's own input size), `1080x1920` = the image scaled to 1080 high on a 1920 wide mid-grey canvas. Median of
10 calls after 3 warm-ups. Ours: CUDA, peak = torch.cuda max allocated / reserved. Original: the pip package has no CUDA
build (XNNPACK on the CPU, all cores); its memory is the process peak RSS above the idle process (`peak_rss_mb`).
"""

from __future__ import annotations

import json
import pathlib
import resource
import statistics
import sys
import time

import cv2
import numpy as np


def inputs(path: str) -> dict[str, np.ndarray]:
    """RGB uint8 images: the face crop at the mesh network's 256 px and the 1080p canvas."""
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    s = 1080 / h
    big = cv2.resize(img, (round(w * s), 1080), interpolation=cv2.INTER_AREA)
    canvas = np.full((1080, 1920, 3), 127, np.uint8)
    x0 = (1920 - big.shape[1]) // 2
    canvas[:, x0 : x0 + big.shape[1]] = big
    return {"256x256": cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA), "1080x1920": canvas}


def timed(fn, sync, runs: int = 10, warm: int = 3) -> tuple[float, float, float]:  # noqa: ANN001
    t0 = time.perf_counter()
    fn()
    sync()
    first = time.perf_counter() - t0
    for _ in range(warm):
        fn()
    sync()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts), min(ts), first


def main() -> None:
    side, image, out = sys.argv[1:4]
    rows = []
    base = {
        "ref": "mediapipe-face-landmarker",
        "task": "pose",
        "scene": "portrait.jpg (face, mediapipe-assets), see docstring",
    }
    if side == "ours":
        import torch  # noqa: PLC0415

        from fastforks import pose  # noqa: PLC0415

        dtype = sys.argv[sys.argv.index("--dtype") + 1] if "--dtype" in sys.argv else "float16"
        t0 = time.perf_counter()
        m = pose.load("mediapipe-face-landmarker", device="cuda", dtype=getattr(torch, dtype))
        torch.cuda.synchronize()
        load_s = time.perf_counter() - t0
        for name, arr in inputs(image).items():
            x = torch.from_numpy(arr).cuda().permute(2, 0, 1).contiguous()
            torch.cuda.reset_peak_memory_stats()
            ms, mn, first = timed(lambda: m(x), torch.cuda.synchronize)  # noqa: B023
            n = int(m(x).keypoints.shape[0])
            rows.append(
                {
                    **base,
                    "mode": "portable",
                    "dtype": dtype,
                    "input": name,
                    "ms": round(ms, 2),
                    "ms_min": round(mn, 2),
                    "first_call_s": round(first, 3),
                    "load_s": round(load_s, 2),
                    "faces": n,
                    "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20),
                    "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20),
                    "torch": torch.__version__,
                    "gpu": torch.cuda.get_device_name(),
                }
            )
    else:
        import mediapipe as mp  # noqa: PLC0415  # ty: ignore[unresolved-import]
        from mediapipe.tasks import python as mpt  # noqa: PLC0415  # ty: ignore[unresolved-import]
        from mediapipe.tasks.python import vision  # noqa: PLC0415  # ty: ignore[unresolved-import]

        rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        t0 = time.perf_counter()
        lm = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mpt.BaseOptions(model_asset_path=sys.argv[4]),
                num_faces=10,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
            )
        )
        load_s = time.perf_counter() - t0
        for name, arr in inputs(image).items():
            mpi = mp.Image(image_format=mp.ImageFormat.SRGB, data=arr)
            res = {}
            ms, mn, first = timed(lambda: res.update(r=lm.detect(mpi)), lambda: None)  # noqa: B023
            rows.append(
                {
                    **base,
                    "mode": "upstream",
                    "tier": "upstream",
                    "dtype": "float16 weights, CPU XNNPACK",
                    "input": name,
                    "ms": round(ms, 2),
                    "ms_min": round(mn, 2),
                    "first_call_s": round(first, 3),
                    "load_s": round(load_s, 2),
                    "faces": len(res["r"].face_landmarks),
                    "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
                    "idle_rss_mb": round(rss0),
                    "mediapipe": mp.__version__,
                    "note": "Google mediapipe Tasks FaceLandmarker (pip, CPU only); memory = process peak RSS",
                }
            )
    with pathlib.Path(out).open("a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
            print(r)


if __name__ == "__main__":
    main()
