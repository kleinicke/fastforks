# ruff: noqa: E501, PLC0415, PLR2004, D105, D107, PYI034, C901, PLR0912
"""Benchmark the `fastforks.compat` drop-ins against the libraries they replace: speed, peak GPU memory, agreement.

    # reference (rembg 2.0.88 + onnxruntime-gpu in ref-venvs/rembg; controlnet_aux 0.0.10 as a PYTHONPATH site dir)
    ../ref-venvs/rembg/.venv/bin/python tools/bench_dropins.py rembg --impl ref --out DIR
    PYTHONPATH=../ref-venvs/controlnet_aux/site ../wt-dev/.venv/bin/python tools/bench_dropins.py controlnet_aux --impl ref --out DIR
    # ours (the same calls on fastforks.compat)
    PYTHONPATH=src ../wt-dev/.venv/bin/python tools/bench_dropins.py rembg --impl ours --out DIR
    PYTHONPATH=src ../wt-dev/.venv/bin/python tools/bench_dropins.py controlnet_aux --impl ours --out DIR
    python tools/bench_dropins.py report --out DIR

Both sides run the same script and the same calls on three photos from `data/mediapipe` (960 x 640, 640 x 960, ...).
Time: median wall clock of one call (preprocessing and postprocessing included, GPU synchronised by the readback) over
`--runs` calls after two warm-ups, per model over all images. Memory: peak GPU memory of the process as `nvidia-smi`
reports it, sampled every 20 ms during extra calls (includes the CUDA context, about 0.4 GB, and the loaded weights).
Agreement: mean absolute difference in `[0, 1]` and Pearson correlation of the two output images (mask IoU at 0.5 for
alpha masks and line maps); the maps are not expected to be identical (different runner, fp16, different checkpoint).
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

IMAGES = ["woman_hands.jpg", "portrait.jpg", "thumb_up.jpg"]
DATA = Path("/home/florian/projects/data/mediapipe")
REMBG = ["u2netp", "u2net", "u2net_human_seg", "isnet-general-use", "birefnet-general-lite", "birefnet-general"]
# (class, ref constructor arguments, call kwargs)
CN = [
    ("HEDdetector", ("lllyasviel/Annotators",), {}),
    ("MLSDdetector", ("lllyasviel/Annotators",), {}),
    ("TEEDdetector", ("fal-ai/teed", "5_model.pth"), {}),
    ("AnylineDetector", ("TheMistoAI/MistoLine", "MTEED.pth", "Anyline"), {}),
    ("MidasDetector", ("lllyasviel/Annotators",), {}),
    ("ZoeDetector", ("lllyasviel/Annotators",), {}),
    ("LineartDetector", ("lllyasviel/Annotators",), {}),
    ("LineartAnimeDetector", ("lllyasviel/Annotators",), {}),
    ("PidiNetDetector", ("lllyasviel/Annotators",), {}),
    ("OpenposeDetector", ("lllyasviel/Annotators",), {"include_hand": True, "include_face": True}),
    ("DWposeDetector", (), {}),
]


class MemSampler:
    """Peak `nvidia-smi` used memory (MiB) of this process while active."""

    def __init__(self) -> None:
        import os

        self.pid, self.peak, self._stop = os.getpid(), 0, threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            out = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, check=False,
            ).stdout  # fmt: skip
            for line in out.splitlines():
                pid, mem = (v.strip() for v in line.split(","))
                if int(pid) == self.pid:
                    self.peak = max(self.peak, int(mem))
            time.sleep(0.02)

    def __enter__(self) -> MemSampler:
        self._t.start()
        return self

    def __exit__(self, *a: object) -> None:
        self._stop.set()
        self._t.join()


def measure(fn, images, runs: int):  # noqa: ANN001, ANN201
    """Warm up, time `fn(img)` per call, then sample the memory over three extra passes; returns (ms, MiB, outputs)."""
    outs = [fn(im) for im in images]
    for im in images:
        fn(im)
    times = []
    for _ in range(runs):
        for im in images:
            t = time.perf_counter()
            fn(im)
            times.append((time.perf_counter() - t) * 1e3)
    with MemSampler() as ms:
        for _ in range(3):
            for im in images:
                fn(im)
    return statistics.median(times), ms.peak, outs


def run(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    images = [Image.open(DATA / n).convert("RGB") for n in IMAGES]
    res: dict[str, dict] = {}
    arrays: dict[str, np.ndarray] = {}
    if args.lib == "rembg":
        if args.impl == "ours":
            from fastforks.compat.rembg import new_session, remove
        else:
            from rembg import new_session, remove  # ty: ignore[unresolved-import]
        for name in args.models or REMBG:
            try:
                s = new_session(name)
                ms, mib, outs = measure(lambda im, s=s: remove(im, session=s, only_mask=True), images, args.runs)
            except Exception as e:  # noqa: BLE001 - one model failing must not stop the table
                res[name] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
                continue
            res[name] = {"ms": round(ms, 1), "peak_mib": mib}
            for i, o in enumerate(outs):
                arrays[f"{name}|{i}"] = np.asarray(o)
            del s
    else:
        import importlib

        mod = importlib.import_module("fastforks.compat.controlnet_aux" if args.impl == "ours" else "controlnet_aux")
        for cls, ctor, kw in CN:
            if args.models and cls not in args.models:
                continue
            try:
                if args.impl == "ours":
                    d = getattr(mod, cls).from_pretrained(*ctor[:1])
                else:
                    c = getattr(mod, cls)
                    d = (
                        c()
                        if cls == "DWposeDetector"
                        else c.from_pretrained(*ctor[:2], **({"subfolder": ctor[2]} if len(ctor) > 2 else {}))
                    )
                    d = d.to("cuda")
                ms, mib, outs = measure(lambda im, d=d, kw=kw: d(im, **kw), images, args.runs)
            except Exception as e:  # noqa: BLE001
                res[cls] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
                continue
            res[cls] = {"ms": round(ms, 1), "peak_mib": mib}
            for i, o in enumerate(outs):
                arrays[f"{cls}|{i}"] = np.asarray(o)
            del d
    jf, nf = out / f"{args.lib}_{args.impl}.json", out / f"{args.lib}_{args.impl}.npz"
    if jf.exists():  # several invocations (model subsets) add to one result
        res = {**json.loads(jf.read_text()), **res}
        arrays = {**np.load(nf), **arrays}
    jf.write_text(json.dumps(res, indent=1))
    np.savez_compressed(nf, **arrays)
    print(json.dumps(res, indent=1))


def _f(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32) / 255
    if a.ndim == 3:
        a = a[..., :3].mean(-1)
    return a


def report(args: argparse.Namespace) -> None:
    out = Path(args.out)
    lines = [
        "| lib | model | ref ms | ours ms | ref peak MiB | ours peak MiB | size | MAE | corr | IoU@0.5 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for lib in ("rembg", "controlnet_aux"):
        try:
            ref, our = (json.loads((out / f"{lib}_{i}.json").read_text()) for i in ("ref", "ours"))
            zr, zo = (np.load(out / f"{lib}_{i}.npz") for i in ("ref", "ours"))
        except FileNotFoundError:
            continue
        for k in our:
            r, o = ref.get(k, {}), our[k]
            if "error" in r or "error" in o or not r:
                lines.append(f"| {lib} | {k} | {r.get('error', '-')} | {o.get('error', o.get('ms'))} | | | | | | |")
                continue
            mae, cor, iou, same = [], [], [], True
            for i in range(len(IMAGES)):
                a, b = _f(zr[f"{k}|{i}"]), _f(zo[f"{k}|{i}"])
                if a.shape != b.shape:
                    same = False
                    continue
                mae.append(np.abs(a - b).mean())
                cor.append(np.corrcoef(a.ravel(), b.ravel())[0, 1] if a.std() > 0 and b.std() > 0 else float("nan"))
                ia, ib = a > 0.5, b > 0.5
                iou.append((ia & ib).sum() / max((ia | ib).sum(), 1))
            m = lambda v: f"{np.nanmean(v):.3f}" if v else "-"  # noqa: E731
            lines.append(
                f"| {lib} | {k} | {r['ms']} | {o['ms']} | {r['peak_mib']} | {o['peak_mib']} | {'same' if same else 'differs'} | {m(mae)} | {m(cor)} | {m(iou)} |"
            )
    text = "\n".join(lines)
    (out / "report.md").write_text(text + "\n")
    print(text)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("lib", choices=["rembg", "controlnet_aux", "report"])
    p.add_argument("--impl", choices=["ours", "ref"])
    p.add_argument("--out", required=True)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--models", nargs="*")
    args = p.parse_args()
    report(args) if args.lib == "report" else run(args)


if __name__ == "__main__":
    main()
