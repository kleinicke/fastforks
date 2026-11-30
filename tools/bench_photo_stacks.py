"""Benchmark the photo stacks and mosaics against OpenCV on rendered data with ground truth.

    uv run python tools/bench_photo_stacks.py exposure --device cuda --out exposure.jsonl
    uv run python tools/bench_photo_stacks.py focus --device cuda --out focus.jsonl
    uv run python tools/bench_photo_stacks.py mosaic --device cuda --out mosaic.jsonl
    uv run python tools/bench_photo_stacks.py stitch --device cuda --out stitch.jsonl

Every part renders its scenes from real photos (DIV2K validation, Middlebury 2014), runs fastforks on `--device` and
OpenCV (`opencv-python`, Apache-2.0) on the CPU with all threads, and writes one JSON row per scene and method with
the quality metric, the median time of `--runs` runs after one warm-up and the peak memory (RSS high-water mark above
the start of the call, reset with `/proc/self/clear_refs`; on CUDA also `max_memory_allocated` / `reserved`).

- exposure: 5 DIV2K photos (2040 px), linear radiance = the photo's linear RGB x a smooth illumination field of
  +-3 stops; brackets at -2, 0, +2 EV (shot + read noise, sRGB, 8 bit); `tripod` (aligned) and `hand` (each bracket
  shaken by a random homography: shift <= 1.5 %, rotation <= 1 degree, zoom <= 1 %, slight perspective).
  fusion: `merge_exposures(method="fusion")` vs `cv2.createMergeMertens` (hand: after `cv2.createAlignMTB`, OpenCV's
  aligner; translation only). Metric MEF-SSIM (Ma et al. 2015, own implementation: Gaussian 11 x 11 window, 3 scales,
  p = 4) against the brackets rendered without shake, plus PSNR between the two fusions on the tripod scenes.
  hdr: `merge_exposures(method="hdr")` with the true exposures and with measured ones vs `cv2.createMergeDebevec` with
  the true response (the sRGB curve) and with `cv2.createCalibrateDebevec`'s estimate. Metric: radiance error in
  stops |log2(est / gt)| (after the best global scale) on the pixels some bracket exposes well.
- focus: 4 Middlebury 2014 scenes (half size, about 1450 x 990), 8 slices focused at evenly spaced disparities, blur
  sigma proportional to the disparity offset (up to 7 px; per-pixel blend of a Gaussian stack, no occlusion model),
  noise 1 %, 8 bit; `rail` (aligned) and `breathing` (zoom 0.4 % per slice + up to 2 px shift). fastforks
  `focus_stack` vs the OpenCV recipe (Laplacian energy, 5 x 5 Gaussian, per-pixel argmax; `breathing`: aligned with
  `cv2.findTransformECC` (affine) first; OpenCV has no focus stacker). Metrics: PSNR / SSIM against the sharp photo,
  depth-from-focus error (slices) against the disparity.
- mosaic: 4 DIV2K photos as posters (2x upsampled), 6 photos of 1200 x 900 from a moving camera, all inside the
  poster (2 x 3 grid, ~25 % overlap, rotation <= 6 degrees, perspective tilt, scale 0.85-0.95, gains 0.85-1.15,
  noise 1 %). fastforks `mosaic` vs the OpenCV planar recipe (SIFT, MAGSAC++ homographies chained over a maximum
  spanning tree, `cv2.detail_MultiBandBlender`) and `cv2.Stitcher` SCANS (affine) / PANORAMA (rotation; it has no
  homography model). Metric: the mosaic registered to the poster (SIFT + MAGSAC++ homography, 3 px, gains
  fitted), PSNR on its pixels (one homography: only a projectively consistent mosaic scores high); coverage = the
  share of the photographed poster that the mosaic shows; for fastforks also the corner error of the homographies.
- stitch: 3 DIV2K photos wrapped onto a sphere (180 x 70 degrees), 6 pinhole photos 1000 x 750 (f = 800 px) turning
  from -50 to 50 degrees with small pitch / roll. fastforks `stitch` vs `cv2.Stitcher` PANORAMA. Metrics: relative
  rotation error of all photo pairs (degrees) and focal error (%) against the truth.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
import torch.nn.functional as tf

if TYPE_CHECKING:
    from collections.abc import Callable

# ruff: noqa: B023, C901, E501, FBT001, PLC0415, PLR2004  # benchmark driver: closures timed in their loop, long rows
DIV2K = Path("/home/florian/projects/data/restoration/div2k/DIV2K_valid_HR")
MIDDLEBURY = Path("/home/florian/projects/data/stereo/Middlebury/2014")


# --- measuring


def _status(key: str) -> float:
    for line in Path("/proc/self/status").read_text(encoding="ascii").splitlines():
        if line.startswith(key):
            return int(line.split()[1]) / 1024
    return float("nan")


def measure(fn: Callable[[], object], device: str, runs: int) -> tuple[object, dict]:
    """Result of the last run, median seconds of `runs` runs after one warm-up, peak memory of one run (MB)."""
    out = fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        out = fn()
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    Path("/proc/self/clear_refs").write_text("5", encoding="ascii")  # reset VmHWM
    base = _status("VmRSS")
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    out = fn()
    if device == "cuda":
        torch.cuda.synchronize()
    row = {"median_s": statistics.median(times), "peak_rss_mb": _status("VmHWM") - base}
    if device == "cuda":
        row["gpu_alloc_mb"] = torch.cuda.max_memory_allocated() / 2**20
        row["gpu_reserved_mb"] = torch.cuda.max_memory_reserved() / 2**20
    return out, row


# --- images and metrics


def div2k(index: int, long: int | None = None) -> np.ndarray:
    """DIV2K validation photo `0801 + index` as RGB float32 `[H, W, 3]` in [0, 1], optionally resized."""
    img = cv2.imread(str(DIV2K / f"{801 + index:04d}.png"), cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32) / 255
    if long is not None and long != max(img.shape[:2]):
        s = long / max(img.shape[:2])
        img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_CUBIC)
    return np.clip(img, 0, 1)


def to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * 255), 0, 255).astype(np.uint8)


def luma(x: np.ndarray) -> np.ndarray:
    return x @ np.array([0.2126, 0.7152, 0.0722], np.float32) if x.ndim == 3 else x


def _gwin(x: torch.Tensor) -> torch.Tensor:
    t = torch.arange(-5, 6, dtype=torch.float64)
    k = torch.exp(-0.5 * (t / 1.5) ** 2)
    k = (k / k.sum()).to(x.dtype)
    x = tf.conv2d(x, k.view(1, 1, 1, -1).expand(x.shape[1], 1, 1, -1), groups=x.shape[1])
    return tf.conv2d(x, k.view(1, 1, -1, 1).expand(x.shape[1], 1, -1, 1), groups=x.shape[1])


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM of the luma (Gaussian 11 x 11, sigma 1.5; values in [0, 1])."""
    x = torch.from_numpy(np.stack([luma(a), luma(b)])[None].astype(np.float64))
    mu = _gwin(x)
    sxx = _gwin(x * x) - mu**2
    sxy = _gwin(x[:, :1] * x[:, 1:]) - mu[:, :1] * mu[:, 1:]
    c1, c2 = 0.01**2, 0.03**2
    m = ((2 * mu[:, 0] * mu[:, 1] + c1) * (2 * sxy[:, 0] + c2)) / (
        (mu[:, 0] ** 2 + mu[:, 1] ** 2 + c1) * (sxx[:, 0] + sxx[:, 1] + c2)
    )
    return float(m.mean())


def psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    d = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    mse = d.mean() if mask is None else d[mask].mean()
    return float(10 * math.log10(1 / max(mse, 1e-12)))


def mef_ssim(inputs: list[np.ndarray], fused: np.ndarray, p: float = 4.0) -> float:
    """MEF-SSIM (Ma, Zeng and Wang 2015) of a fused photo against its aligned exposures, luma in [0, 1].

    Per window the desired patch has the largest contrast of the inputs and their structures weighted by
    contrast^p; the score is the structure / contrast term of SSIM against it, the product over 3 scales.
    Computed from local (co)variances: no patches are extracted.
    """
    xs = torch.from_numpy(np.stack([luma(x) for x in inputs])[None].astype(np.float64))
    y = torch.from_numpy(luma(fused)[None, None].astype(np.float64))
    weights = np.array([0.0448, 0.2856, 0.3001])
    weights = weights / weights.sum()
    c = 0.03**2 / 2
    score = 1.0
    for level, wl in enumerate(weights):
        if level:
            xs, y = tf.avg_pool2d(xs, 2), tf.avg_pool2d(y, 2)
        k = xs.shape[1]
        mu, my = _gwin(xs), _gwin(y)
        cov = torch.stack([_gwin(xs[:, j : j + 1] * xs) - mu[:, j : j + 1] * mu for j in range(k)], 1)[0]  # [K, K]
        var = torch.stack([cov[j, j] for j in range(k)])
        cxy = (_gwin(xs * y) - mu * my)[0]
        vy = (_gwin(y * y) - my**2)[0, 0]
        ck = var.clamp_min(0).sqrt()
        chat = ck.max(0).values
        a = ck ** (p - 1)  # w_k / c_k with w_k = c_k^p
        norm2 = torch.einsum("jhw,khw,jkhw->hw", a, a, cov).clamp_min(1e-20)
        sxy = chat / norm2.sqrt() * (a * cxy).sum(0)
        q = (2 * sxy + c) / (chat**2 + vy + c)
        score *= float(q.mean()) ** wl
    return score


def warp_persp(img: np.ndarray, hom: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """`img` resampled at `hom^-1 x` (`hom` maps img pixels to output pixels), output `size = (h, w)`."""
    return cv2.warpPerspective(img, hom, (size[1], size[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _hom(rng: np.random.Generator, size: tuple[int, int], shift: float, rot: float, zoom: float) -> np.ndarray:
    h, w = size
    a = math.radians(rng.uniform(-rot, rot))
    s = 1 + rng.uniform(-zoom, zoom)
    c = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1]])
    m = np.array([[s * math.cos(a), -s * math.sin(a), 0], [s * math.sin(a), s * math.cos(a), 0], [0, 0, 1]])
    m[2, :2] = rng.uniform(-1, 1, 2) * 2e-6 * 1000 / max(w, h)
    t = np.array(
        [[1, 0, w / 2 + rng.uniform(-shift, shift) * w], [0, 1, h / 2 + rng.uniform(-shift, shift) * h], [0, 0, 1]]
    )
    return t @ m @ c


# --- exposure


EVS = (-2.0, 0.0, 2.0)


def exposure_scene(index: int, hand: bool, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    img = div2k(index)
    h, w = img.shape[:2]
    field = cv2.resize(rng.uniform(-1, 1, (4, 6)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    field = field / max(np.abs(field).max(), 1e-6)
    radiance = (to_linear(img) * np.exp2(3 * field)[..., None] * 0.6).astype(np.float32)
    homs = [np.eye(3) if (not hand or ev == 0) else _hom(rng, (h, w), 0.015, 1.0, 0.01) for ev in EVS]
    shots, ideal = [], []
    for ev, hm in zip(EVS, homs, strict=True):
        for target, mov in ((shots, hm), (ideal, np.eye(3))):
            lin = warp_persp(radiance, mov, (h, w)) * 2**ev
            noisy = lin + rng.normal(0, 1, lin.shape).astype(np.float32) * np.sqrt(1e-6 + 2e-4 * np.clip(lin, 0, 1))
            target.append(u8(to_srgb(noisy)))
    return {"shots": shots, "ideal": ideal, "radiance": radiance, "times": [2**e for e in EVS]}


def cv_fusion(shots: list[np.ndarray], hand: bool) -> np.ndarray:
    bgr = [s[..., ::-1].copy() for s in shots]
    if hand:
        cv2.createAlignMTB().process(bgr, bgr)
    return np.clip(cv2.createMergeMertens().process(bgr)[..., ::-1], 0, 1)


def _srgb_response() -> np.ndarray:
    lut = to_linear(np.arange(256, dtype=np.float64) / 255).astype(np.float32)
    lut[0] = lut[1] / 2  # MergeDebevec takes its log
    return np.repeat(lut[:, None, None], 3, 2)


def cv_hdr(shots: list[np.ndarray], times: list[float], calibrate: bool) -> np.ndarray:
    bgr = [s[..., ::-1].copy() for s in shots]
    t = np.asarray(times, np.float32)
    resp = cv2.createCalibrateDebevec().process(bgr, t) if calibrate else _srgb_response()
    return cv2.createMergeDebevec().process(bgr, t, resp)[..., ::-1]


def stop_error(est: np.ndarray, gt: np.ndarray, times: list[float]) -> dict:
    """|log2(est / gt)| after the best global scale, on the pixels some bracket exposes well (all channels)."""
    ok = np.zeros(gt.shape[:2], bool)
    for t in times:
        v = gt * t
        ok |= (v.max(-1) < 0.85) & (v.min(-1) > 0.004)
    le, lg = np.log2(np.clip(luma(est), 1e-8, None)), np.log2(np.clip(luma(gt), 1e-8, None))
    d = (le - lg)[ok & np.isfinite(le)]
    d = np.abs(d - np.median(d))
    return {"stops_mean": float(d.mean()), "stops_p95": float(np.quantile(d, 0.95)), "pixels": int(d.size)}


def part_exposure(device: str, runs: int, scenes: int) -> list[dict]:
    from fastforks import matching
    from fastforks.restoration import merge_exposures

    matcher = matching.load("aliked-lightglue", device=device)
    rows = []
    for index in range(scenes):
        for hand in (False, True):
            sc = exposure_scene(index, hand, 100 + index)
            setting = "hand" if hand else "tripod"
            align = "homography" if hand else "none"
            base = {"part": "exposure", "scene": f"{801 + index:04d}", "setting": setting,
                    "size": f"{sc['shots'][0].shape[1]}x{sc['shots'][0].shape[0]}"}  # fmt: skip
            batch = np.stack(sc["shots"])

            def ours_fusion() -> np.ndarray:
                out = merge_exposures(batch, method="fusion", align=align, matcher=matcher, device=device)
                return out.image.permute(1, 2, 0).cpu().numpy()

            ff, m1 = measure(ours_fusion, device, runs)
            cvf, m2 = measure(lambda: cv_fusion(sc["shots"], hand), "cpu", runs)
            ideal = [s.astype(np.float32) / 255 for s in sc["ideal"]]
            rows.append({**base, "method": "fastforks-fusion", "device": device, "mef_ssim": mef_ssim(ideal, ff),
                         "psnr_vs_cv2": psnr(ff, cvf), **m1})  # fmt: skip
            rows.append({**base, "method": "cv2-mertens" + ("+mtb" if hand else ""), "device": "cpu",
                         "mef_ssim": mef_ssim(ideal, cvf), **m2})  # fmt: skip
            for given in (True, False):

                def ours_hdr(given: bool = given) -> np.ndarray:
                    out = merge_exposures(batch, method="hdr", align=align, matcher=matcher, device=device,
                                          exposures=sc["times"] if given else None)  # fmt: skip
                    return out.radiance.permute(1, 2, 0).cpu().numpy()

                rad, m = measure(ours_hdr, device, runs)
                rows.append({**base, "method": "fastforks-hdr" + ("" if given else "-measured"), "device": device,
                             **stop_error(rad, sc["radiance"], sc["times"]), **m})  # fmt: skip
            for calibrate in (False, True):
                rad, m = measure(lambda calibrate=calibrate: cv_hdr(sc["shots"], sc["times"], calibrate), "cpu", runs)
                rows.append({**base, "method": "cv2-debevec" + ("-calibrated" if calibrate else "-srgb"),
                             "device": "cpu", **stop_error(rad, sc["radiance"], sc["times"]), **m})  # fmt: skip
            print(json.dumps(rows[-6:]), file=sys.stderr, flush=True)
    return rows


# --- focus


FOCUS_SCENES = ("Adirondack", "Motorcycle", "Piano", "Jadeplant")
SLICES = 8


def _pfm(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        f.readline()
        w, h = (int(v) for v in f.readline().split())
        scale = float(f.readline())
        data = np.fromfile(f, "<f4" if scale < 0 else ">f4").reshape(h, w)
    return np.flipud(data).astype(np.float32)


def focus_scene(name: str, breathing: bool, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    root = MIDDLEBURY / f"{name}-perfect"
    img = cv2.imread(str(root / "im0.png"))[..., ::-1].astype(np.float32) / 255
    disp = _pfm(root / "disp0.pfm")
    disp[~np.isfinite(disp)] = np.nan
    fill = cv2.inpaint(
        np.nan_to_num(disp, nan=0).astype(np.float32), np.isnan(disp).astype(np.uint8), 5, cv2.INPAINT_NS
    )
    h, w = img.shape[0] // 2, img.shape[1] // 2
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    disp = cv2.resize(fill, (w, h), interpolation=cv2.INTER_AREA) / 2
    lo, hi = np.quantile(disp, [0.02, 0.98])
    focus = np.linspace(lo, hi, SLICES)
    sig_per_disp = 7.0 / (hi - lo)
    levels = np.linspace(0, 7.5, 16)
    blurred = np.stack([img if s == 0 else cv2.GaussianBlur(img, (0, 0), s) for s in levels])
    slices, ideal_idx = [], np.clip((disp - lo) / (hi - lo) * (SLICES - 1), 0, SLICES - 1)
    for k, d in enumerate(focus):
        sig = np.clip(np.abs(disp - d) * sig_per_disp, 0, levels[-1])
        pos = sig / levels[1]
        i0 = np.floor(pos).astype(int).clip(0, len(levels) - 2)
        f = (pos - i0)[..., None]
        yy, xx = np.mgrid[:h, :w]
        frame = blurred[i0, yy, xx] * (1 - f) + blurred[i0 + 1, yy, xx] * f
        if breathing and k != (SLICES - 1) // 2:  # the reference slice (the middle one) keeps the sharp photo's frame
            z = 1 + 0.004 * (k - (SLICES - 1) // 2)
            m = np.array(
                [[z, 0, (1 - z) * w / 2 + rng.uniform(-2, 2)], [0, z, (1 - z) * h / 2 + rng.uniform(-2, 2)], [0, 0, 1]]
            )
            frame = warp_persp(frame, m, (h, w))
        frame = frame + rng.normal(0, 0.01, frame.shape).astype(np.float32)
        slices.append(u8(frame))
    return {"slices": slices, "sharp": img, "index": ideal_idx}


def cv_focus(slices: list[np.ndarray], breathing: bool) -> tuple[np.ndarray, np.ndarray]:
    ref = (len(slices) - 1) // 2
    aligned = [s.astype(np.float32) / 255 for s in slices]
    if breathing:
        g_ref = cv2.cvtColor(slices[ref], cv2.COLOR_RGB2GRAY)
        h, w = g_ref.shape
        for k, s in enumerate(slices):
            if k == ref:
                continue
            warp = np.eye(2, 3, dtype=np.float32)
            g = cv2.cvtColor(s, cv2.COLOR_RGB2GRAY)
            crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5)
            _, warp = cv2.findTransformECC(g_ref, g, warp, cv2.MOTION_AFFINE, crit, None, 5)
            aligned[k] = cv2.warpAffine(aligned[k], warp, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                        borderMode=cv2.BORDER_REFLECT)  # fmt: skip
    energy = np.stack([cv2.GaussianBlur(np.abs(cv2.Laplacian(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.CV_32F, ksize=3)),
                                        (5, 5), 0) for a in aligned])  # fmt: skip
    best = energy.argmax(0)
    stack = np.stack(aligned)
    yy, xx = np.mgrid[: best.shape[0], : best.shape[1]]
    return stack[best, yy, xx], best.astype(np.float32)


def part_focus(device: str, runs: int, scenes: int) -> list[dict]:
    from fastforks import matching
    from fastforks.restoration import focus_stack

    matcher = matching.load("aliked-lightglue", device=device)
    rows = []
    for k, name in enumerate(FOCUS_SCENES[:scenes]):
        for breathing in (False, True):
            sc = focus_scene(name, breathing, 200 + k)
            h, w = sc["sharp"].shape[:2]
            b = round(0.04 * min(h, w))
            crop = (slice(b, h - b), slice(b, w - b))
            base = {"part": "focus", "scene": name, "setting": "breathing" if breathing else "rail", "size": f"{w}x{h}",
                    "slices": SLICES}  # fmt: skip
            batch = np.stack(sc["slices"])

            def ours(breathing: bool = breathing) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                out = focus_stack(batch, align="similarity" if breathing else "none", matcher=matcher, device=device)
                return out.image.permute(1, 2, 0).cpu().numpy(), out.index.cpu().numpy(), out.confidence.cpu().numpy()

            (img, idx, conf), m1 = measure(ours, device, runs)  # ty: ignore[not-iterable]
            (cvi, cvidx), m2 = measure(lambda breathing=breathing: cv_focus(sc["slices"], breathing), "cpu", runs)  # ty: ignore[not-iterable]
            sharp, gidx = sc["sharp"][crop], sc["index"][crop]
            sure = conf[crop] > 0.2
            for method, dev, out, oidx, m in (
                ("fastforks", device, img, idx, m1),
                ("cv2-laplacian-argmax", "cpu", cvi, cvidx, m2),
            ):
                rows.append({**base, "method": method, "device": dev, "psnr": psnr(out[crop], sharp),
                             "ssim": ssim(out[crop], sharp),
                             "index_mae_confident": float(np.abs(oidx[crop] - gidx)[sure].mean()),
                             "index_mae_all": float(np.abs(oidx[crop] - gidx).mean()), **m})  # fmt: skip
            print(json.dumps(rows[-2:]), file=sys.stderr, flush=True)
    return rows


# --- mosaic (planar, moving camera)


def mosaic_scene(index: int, seed: int) -> dict:
    """6 photos of a poster (the DIV2K photo 2x upsampled), all inside it, and their poster -> photo homographies."""
    rng = np.random.default_rng(seed)
    tex = div2k(index)
    tex = cv2.resize(tex, (tex.shape[1] * 2, tex.shape[0] * 2), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    th, tw = tex.shape[:2]
    ph, pw = 900, 1200
    photos, homs = [], []
    for r in range(2):
        for c in range(3):
            s = rng.uniform(0.85, 0.95)  # photo pixels per poster pixel at the centre
            a = math.radians(rng.uniform(-6, 6))
            cx, cy = tw / 2 + (c - 1) * 950 + rng.uniform(-30, 30), th / 2 + (r - 0.5) * 700 + rng.uniform(-30, 30)
            to_c = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]])
            sim = np.array([[s * math.cos(a), -s * math.sin(a), 0], [s * math.sin(a), s * math.cos(a), 0], [0, 0, 1]])
            persp = np.eye(3)
            persp[2, :2] = rng.uniform(-1, 1, 2) * 1.2e-4
            to_p = np.array([[1, 0, pw / 2], [0, 1, ph / 2], [0, 0, 1]])
            hm = to_p @ persp @ sim @ to_c  # poster -> photo
            hm = hm / hm[2, 2]
            corners = np.linalg.inv(hm) @ np.array([[0, pw, pw, 0], [0, 0, ph, ph], [1, 1, 1, 1]], np.float64)
            corners = corners[:2] / corners[2]
            inside = corners.min() > 8 and (corners[0] < tw - 8).all() and (corners[1] < th - 8).all()
            assert inside, corners  # noqa: S101 - a scene generator check
            photo = warp_persp(tex, hm, (ph, pw)) * rng.uniform(0.85, 1.15)
            photo = photo + rng.normal(0, 0.01, photo.shape).astype(np.float32)
            photos.append(u8(photo))
            homs.append(hm)
    union = np.zeros((th, tw), np.uint8)
    for hm in homs:
        union |= cv2.warpPerspective(np.ones((ph, pw), np.uint8), np.linalg.inv(hm), (tw, th), flags=cv2.INTER_NEAREST)
    return {"photos": photos, "homs": homs, "texture": tex, "union": union}


def register_to_texture(out: np.ndarray, mask: np.ndarray, tex: np.ndarray, union: np.ndarray) -> dict:
    """The mosaic against the poster: SIFT + MAGSAC++ homography (3 px), per-channel gains, PSNR on its pixels.

    coverage: the share of the poster area the photos show that the mosaic shows (both in mosaic pixels).
    psnr_global: one homography for the whole mosaic (a projectively consistent mosaic scores high);
    """
    sift = cv2.SIFT_create(10000)
    g1, g2 = (cv2.cvtColor(u8(x), cv2.COLOR_RGB2GRAY) for x in (out, tex))
    k1, d1 = sift.detectAndCompute(g1, u8(mask.astype(np.float32)))
    k2, d2 = sift.detectAndCompute(g2, None)
    bad = {"psnr": float("nan"), "coverage": 0.0}
    if d1 is None or len(k1) < 20:
        return bad
    m = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    good = [a for a, b in m if a.distance < 0.75 * b.distance]
    p1 = np.float32([k1[g.queryIdx].pt for g in good])
    p2 = np.float32([k2[g.trainIdx].pt for g in good])
    hm, _ = cv2.findHomography(p2, p1, cv2.USAC_MAGSAC, 3.0, maxIters=20000)
    if hm is None:
        return bad
    size = (out.shape[1], out.shape[0])
    gt = warp_persp(tex, hm, out.shape[:2])
    shown = cv2.warpPerspective(union, hm, size, flags=cv2.INTER_NEAREST) > 0
    ok = cv2.erode((mask & shown).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    est = out.copy()
    for ch in range(3):
        a, b = est[..., ch][ok], gt[..., ch][ok]
        est[..., ch] *= float((a * b).sum() / max((a * a).sum(), 1e-12))
    return {"psnr": psnr(np.clip(est, 0, 1), gt, ok), "coverage": float((mask & shown).sum() / max(shown.sum(), 1))}


def cv_planar(photos: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray] | None:
    """OpenCV planar mosaic: SIFT, MAGSAC++ homographies, `cv2.detail_MultiBandBlender`.

    The homographies of matched pairs are chained to the middle photo over the pairs with most inliers (a maximum
    spanning tree). (`cv2.Stitcher` has no homography model: SCANS is affine, PANORAMA a rotating camera.)
    """
    n = len(photos)
    sift = cv2.SIFT_create(4000)
    feats = [sift.detectAndCompute(cv2.cvtColor(p, cv2.COLOR_RGB2GRAY), None) for p in photos]
    bf = cv2.BFMatcher()
    pair = {}
    for i in range(n):
        for j in range(i + 1, n):
            m = bf.knnMatch(feats[i][1], feats[j][1], k=2)
            good = [a for a, b in m if a.distance < 0.75 * b.distance]
            if len(good) < 20:
                continue
            pi = np.float32([feats[i][0][g.queryIdx].pt for g in good])
            pj = np.float32([feats[j][0][g.trainIdx].pt for g in good])
            hm, inl = cv2.findHomography(pi, pj, cv2.USAC_MAGSAC, 3.0, maxIters=10000)
            if hm is not None and int(inl.sum()) >= 15:
                pair[(i, j)] = (int(inl.sum()), hm)  # i -> j
    ref = n // 2
    to_ref: dict[int, np.ndarray] = {ref: np.eye(3)}
    while len(to_ref) < n:  # Prim: attach the best-matched photo to the tree
        best = None
        for (i, j), (c, hm) in pair.items():
            for a, b, h in ((i, j, hm), (j, i, np.linalg.inv(hm))):  # a -> b
                if a not in to_ref and b in to_ref and (best is None or c > best[0]):
                    best = (c, a, to_ref[b] @ h)
        if best is None:
            break
        to_ref[best[1]] = best[2]
    if len(to_ref) < n:
        return None
    ph, pw = photos[0].shape[:2]
    corners = np.array([[0, pw, pw, 0], [0, 0, ph, ph], [1, 1, 1, 1]], np.float64)
    warped = [to_ref[i] @ corners for i in range(n)]
    pts = np.concatenate([c[:2] / c[2] for c in warped], 1)
    x0, y0 = np.floor(pts.min(1)).astype(int)
    x1, y1 = np.ceil(pts.max(1)).astype(int)
    shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
    w, h = int(x1 - x0), int(y1 - y0)
    blender = cv2.detail_MultiBandBlender(0, 5)
    blender.prepare((0, 0, w, h))
    for i in range(n):
        hm = shift @ to_ref[i]
        img = cv2.warpPerspective(photos[i][..., ::-1], hm, (w, h), flags=cv2.INTER_LINEAR)
        msk = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), hm, (w, h), flags=cv2.INTER_NEAREST)
        blender.feed(img.astype(np.int16), msk, (0, 0))
    res, res_mask = blender.blend(None, None)
    return np.clip(res[..., ::-1].astype(np.float32) / 255, 0, 1), res_mask > 0


def cv_stitch(photos: list[np.ndarray], mode: int) -> tuple[np.ndarray, np.ndarray] | None:
    st = cv2.Stitcher_create(mode)
    status, pano = st.stitch([p[..., ::-1].copy() for p in photos])
    if status != cv2.Stitcher_OK:
        return None
    pano = pano[..., ::-1].astype(np.float32) / 255
    return pano, pano.max(-1) > 0


def corner_error(est: np.ndarray, gt: list[np.ndarray], ref: int, size: tuple[int, int]) -> float:
    """Mean corner error (photo pixels) of photo -> reference photo maps against the truth."""
    h, w = size
    corners = np.array([[0, 0, 1], [w - 1, 0, 1], [w - 1, h - 1, 1], [0, h - 1, 1]], np.float64).T
    errs = []
    for i, g in enumerate(gt):
        if i == ref or not np.isfinite(est[i]).all():
            continue
        t = gt[ref] @ np.linalg.inv(g)  # photo i -> reference photo, truth
        e = np.linalg.inv(est[ref]) @ est[i]
        a, b = t @ corners, e @ corners
        errs.append(np.linalg.norm(a[:2] / a[2] - b[:2] / b[2], axis=0).mean())
    return float(np.mean(errs))


def part_mosaic(device: str, runs: int, scenes: int) -> list[dict]:
    from fastforks import matching

    matcher = matching.load("aliked-lightglue", device=device)
    rows = []
    for index in range(scenes):
        sc = mosaic_scene(index, 300 + index)
        base = {"part": "mosaic", "scene": f"{801 + index:04d}", "photos": 6, "size": "1200x900"}

        def ours() -> object:
            return matching.mosaic(sc["photos"], matcher=matcher, device=device)

        out, m = measure(ours, device, runs)
        img, mask = out.image.permute(1, 2, 0).cpu().numpy(), out.mask.cpu().numpy()
        rows.append({**base, "method": "fastforks-mosaic", "device": device, "used": int(out.used.sum()),
                     **register_to_texture(img, mask, sc["texture"], sc["union"]),
                     "corner_error_px": corner_error(out.homographies.numpy(), sc["homs"], out.reference, (900, 1200)),
                     "error_px": out.error, **m})  # fmt: skip
        refs = {"cv2-sift-magsac-multiband": lambda: cv_planar(sc["photos"]),
                "cv2-stitcher-scans": lambda: cv_stitch(sc["photos"], cv2.Stitcher_SCANS),
                "cv2-stitcher-panorama": lambda: cv_stitch(sc["photos"], cv2.Stitcher_PANORAMA)}  # fmt: skip
        for name, fn in refs.items():
            got, m = measure(fn, "cpu", runs)
            res = (
                {"psnr": float("nan"), "coverage": 0.0}
                if got is None
                else register_to_texture(*got, sc["texture"], sc["union"])  # ty: ignore[not-iterable]
            )
            rows.append({**base, "method": name, "device": "cpu", "ok": got is not None, **res, **m})
        print(json.dumps(rows[-4:]), file=sys.stderr, flush=True)
    return rows


# --- stitch (rotating camera)


def _rot(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """World -> camera rotation of a camera turned by yaw (about y), pitch (about x), roll (about z), degrees."""
    y, p, r = (math.radians(v) for v in (yaw, pitch, roll))
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    return (ry @ rx @ rz).T


def stitch_scene(index: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    tex = div2k(index)
    th, tw = tex.shape[:2]
    lon_span, lat_span = math.radians(180), math.radians(70)
    ph, pw, f = 750, 1000, 800.0
    yy, xx = np.mgrid[:ph, :pw].astype(np.float64)
    rays = np.stack(((xx - (pw - 1) / 2) / f, (yy - (ph - 1) / 2) / f, np.ones_like(xx)), -1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    photos, rots = [], []
    for yaw in np.linspace(-50, 50, 6):
        r = _rot(yaw + rng.uniform(-2, 2), rng.uniform(-4, 4), rng.uniform(-2, 2))
        d = rays @ r  # world directions (r maps world -> camera: d_world = R^T d_cam)
        lon, lat = np.arctan2(d[..., 0], d[..., 2]), np.arcsin(np.clip(d[..., 1], -1, 1))
        mx = ((lon / lon_span + 0.5) * tw - 0.5).astype(np.float32)
        my = ((lat / lat_span + 0.5) * th - 0.5).astype(np.float32)
        photo = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        photo = photo + rng.normal(0, 0.01, photo.shape).astype(np.float32)
        photos.append(u8(photo))
        rots.append(r)
    return {"photos": photos, "rots": rots, "focal": f}


def rotation_error(est: list[np.ndarray], gt: list[np.ndarray]) -> float:
    """Mean angle (degrees) between estimated and true relative rotations of all pairs; both conventions tried."""
    best = float("inf")
    for conv in (lambda r: r, lambda r: r.T):
        errs = []
        for i in range(len(gt)):
            for j in range(i + 1, len(gt)):
                e = conv(est[i]) @ conv(est[j]).T
                t = gt[i] @ gt[j].T
                c = (np.trace(e.T @ t) - 1) / 2
                errs.append(math.degrees(math.acos(np.clip(c, -1, 1))))
        best = min(best, float(np.mean(errs)))
    return best


def part_stitch(device: str, runs: int, scenes: int) -> list[dict]:
    from fastforks import matching

    matcher = matching.load("aliked-lightglue", device=device)
    rows = []
    for index in range(scenes):
        sc = stitch_scene(index, 400 + index)
        base = {"part": "stitch", "scene": f"{801 + index:04d}", "photos": 6, "size": "1000x750"}
        out, m = measure(lambda: matching.stitch(sc["photos"], matcher=matcher, device=device), device, runs)
        ok = out.used.numpy()
        rows.append({**base, "method": "fastforks-stitch", "device": device, "used": int(ok.sum()),
                     "rot_error_deg": rotation_error(list(out.rotations.numpy()), sc["rots"]) if ok.all() else float("nan"),
                     "focal_error_pct": float(np.abs(out.focals.numpy()[ok] / sc["focal"] - 1).mean() * 100), **m})  # fmt: skip

        def cv() -> tuple[int, list]:
            st = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
            status, _ = st.stitch([p[..., ::-1].copy() for p in sc["photos"]])
            return (
                status,
                (list(st.cameras()) if status == cv2.Stitcher_OK else []),
                list(st.component()) if status == cv2.Stitcher_OK else [],
            )

        (status, cams, comp), m = measure(cv, "cpu", runs)  # ty: ignore[not-iterable]
        row = {
            **base,
            "method": "cv2-stitcher-panorama",
            "device": "cpu",
            "ok": status == cv2.Stitcher_OK,
            "used": len(comp),
            **m,
        }
        if cams and len(comp) == len(sc["photos"]):
            row["rot_error_deg"] = rotation_error([np.asarray(c.R, np.float64) for c in cams], sc["rots"])
            # cameras() focals are in pixels of the registration resolution
            work = cv2.Stitcher_create(cv2.Stitcher_PANORAMA).registrationResol()
            s = min(1.0, math.sqrt(work * 1e6 / (1000 * 750)))
            row["focal_error_pct"] = float(np.mean([abs(c.focal / s / sc["focal"] - 1) for c in cams]) * 100)
        rows.append(row)
        print(json.dumps(rows[-2:]), file=sys.stderr, flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("part", choices=("exposure", "focus", "mosaic", "stitch"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--scenes", type=int, default=99)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=16, help="CPU threads of torch and OpenCV (the same for both)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cv2.setNumThreads(a.threads)
    fn = {"exposure": part_exposure, "focus": part_focus, "mosaic": part_mosaic, "stitch": part_stitch}[a.part]
    rows = fn(
        a.device, a.runs, {"exposure": 5, "focus": 4, "mosaic": 4, "stitch": 3}[a.part] if a.scenes == 99 else a.scenes
    )
    meta = {"torch": torch.__version__, "cv2": cv2.__version__, "threads": a.threads}
    if a.device == "cuda":
        meta["gpu"] = torch.cuda.get_device_name()
    text = "".join(json.dumps({**r, **meta}) + "\n" for r in rows)
    print(text)
    if a.out:
        a.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
