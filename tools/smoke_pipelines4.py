"""Real-model smoke runs of the depth effects and video object removal (one case per call, JSON lines on stdout).

    python tools/smoke_pipelines4.py effects SHEETS   # Mip-NeRF 360 garden: refocus, relight, parallax (+ real views)
    python tools/smoke_pipelines4.py remove SHEETS B  # DAVIS: the `dog` object pasted onto clip B, removed again
    python tools/smoke_pipelines4.py text SHEETS P    # DAVIS hike: text=P (Grounding DINO + SAM 2 + removal, from ids)

Speed: the first call (incl. warm-up) and the median of the warm calls (models loaded once); peak = GPU MB allocated /
reserved of the run. Parallax vs a real view: the photo rendered into a neighbouring Mip-NeRF 360 camera (MoGe-2 depth,
the dataset's intrinsics and relative pose, translation scale by grid search: COLMAP has no metric scale); PSNR on the
rendered pixels against the real photo, next to the unwarped photo. Removal: the pasted object's (dilated) region
against the clip without it: PSNR, and flicker = mean |(o_t - o_t-1) - (r_t - r_t-1)| (0-255) over pixels in both
frames' regions, so real motion of the background does not count. Contact sheets (JPEG) go to SHEETS.
"""

from __future__ import annotations

import dataclasses
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as tf
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _data import DATA
from fastforks import depth, flow, matting, restoration

DAVIS = DATA / "davis2017" / "DAVIS"
MIP = DATA / "mipnerf360"
T = 40
MIN_RENDERED = 0.5  # share of rendered pixels a real-view scale needs (a far-off camera renders only a few)


def _timed(fn: Any, reps: int = 2) -> tuple[Any, dict[str, float]]:  # noqa: ANN401
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    first = time.perf_counter() - t
    warm = []
    for _ in range(reps):
        t = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        warm.append(time.perf_counter() - t)
    return out, {
        "first_s": round(first, 3),
        "warm_s": round(statistics.median(warm), 3),
        "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20),
    }


def _u8(x: torch.Tensor) -> torch.Tensor:
    return x if x.dtype == torch.uint8 else (x.clamp(0, 1) * 255).round().byte()


def _sheet(rows: list[list[torch.Tensor]], path: Path, width: int = 320) -> None:
    """Rows of `[3, H, W]` images, each scaled to `width`."""
    tiles = []
    for row in rows:
        ims = [_u8(x.cpu()).float()[None] for x in row]
        ims = [tf.interpolate(x, size=(round(x.shape[-2] * width / x.shape[-1]), width), mode="area") for x in ims]
        tiles.append(torch.cat(ims, -1)[0])
    grid = torch.cat(tiles, -2).round().byte().permute(1, 2, 0).numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(path, quality=85)


def _psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = ((a.float() - b.float()) ** 2).mean().item()
    return round(10 * math.log10(255**2 / max(mse, 1e-9)), 2)


# --- effects ---


def _llff(scene: Path, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Camera-to-world `[N, 4, 4]` (OpenCV axes) and intrinsics `[3, 3]` at `size` (w, h) from `poses_bounds.npy`."""
    p = np.load(scene / "poses_bounds.npy")[:, :15].reshape(-1, 3, 5)
    h, w, f = p[0, :, 4]
    rot = np.stack((p[:, :, 1], p[:, :, 0], -p[:, :, 2]), -1)  # [down, right, back] -> [right, down, forward]
    c2w = np.tile(np.eye(4), (len(p), 1, 1))
    c2w[:, :3, :3], c2w[:, :3, 3] = rot, p[:, :, 3]
    s = size[0] / w
    assert abs(size[1] / h - s) < 0.01  # noqa: S101, PLR2004
    k = np.array([[f * s, 0, size[0] / 2 - 0.5], [0, f * s, size[1] / 2 - 0.5], [0, 0, 1]])
    return c2w, k


def effects(sheets: Path) -> None:
    files = sorted((MIP / "garden" / "images_4").glob("*.JPG"))
    image = torch.from_numpy(np.array(Image.open(files[0]).convert("RGB"))).permute(2, 0, 1).float() / 255
    dev = torch.device("cuda")
    da = depth.load("depth-anything-v2-s", device=dev)
    moge = depth.load("moge-2-vitb-normal", device=dev)
    moge_n = depth.load("moge-2-vitb-normal", device=dev, normals=True)  # what `relight` loads from the id
    mat = matting.load("birefnet-lite", device=dev)
    lama = restoration.load("big-lama", device=dev)
    meta = {"image": f"garden/images_4/{files[0].name}", "size": list(image.shape[1:])}
    x, y = 648, 520  # the table in front of the centre
    ref, st = _timed(lambda: depth.refocus(image, focus=(x, y), aperture=0.02, depth=da))
    print(json.dumps({"case": "refocus", **meta, "focus": [x, y], "aperture": 0.02, **st}))
    ref_s, st = _timed(lambda: depth.refocus(image, subject=mat, aperture=0.02, highlights=3, depth=da))
    print(json.dumps({"case": "refocus_subject", **meta, "model": "birefnet-lite", **st}))
    light = (1.0, -1.0, -0.5)
    rel, st = _timed(lambda: depth.relight(image, light, normals=moge_n))
    res = moge_n(image)
    assert res.normals is not None  # noqa: S101
    from_points = depth.relight(image, light, normals=dataclasses.replace(res, normals=None))
    m = res.mask.cuda() if res.mask is not None else torch.ones(image.shape[1:], dtype=torch.bool, device=dev)
    cos = (rel.normals.cuda() * from_points.normals.cuda()).sum(-1)[m]
    print(
        json.dumps(
            {
                "case": "relight",
                **meta,
                "light": light,
                "normal_cos_moge_vs_points_mean": round(cos.mean().item(), 3),
                "normal_cos_median": round(cos.median().item(), 3),
                "share_cos_below_0": round((cos < 0).float().mean().item(), 4),
                **st,
            }
        )
    )
    par, st = _timed(lambda: depth.parallax(image, "orbit", frames=24, amount=0.05, depth=moge))
    print(json.dumps({"case": "parallax_stretch", **meta, "frames": 24, "hole_share": _share(par.holes), **st}))
    par_i, st = _timed(
        lambda: depth.parallax(image, "orbit", frames=24, amount=0.05, fill="inpaint", inpaint=lama, depth=moge)
    )
    print(json.dumps({"case": "parallax_inpaint", **meta, "frames": 24, **st}))
    k6 = 6  # a quarter of the orbit: the largest offset
    _sheet(
        [
            [image, ref.image, ref_s.image],
            [rel.image, par.frames[k6], par_i.frames[k6]],
        ],
        sheets / "effects_garden.jpg",
        width=400,
    )
    for scene in ("garden", "room"):
        _real_views(scene, moge, sheets)


def _share(m: torch.Tensor) -> float:
    return round(m.float().mean().item(), 4)


def _real_views(scene: str, moge: Any, sheets: Path) -> None:  # noqa: ANN401
    files = sorted((MIP / scene / "images_4").glob("*.JPG"))
    ims = [torch.from_numpy(np.array(Image.open(f).convert("RGB"))).permute(2, 0, 1) for f in files[:8]]
    c2w, k = _llff(MIP / scene, (ims[0].shape[2], ims[0].shape[1]))
    for i, j in ((0, 1), (0, 3), (4, 7)):
        res = moge(ims[i].float() / 255)
        res = dataclasses.replace(res, points=None, intrinsics=torch.from_numpy(k).float())
        rel = np.linalg.inv(c2w[j]) @ c2w[i]
        best = None
        for s in np.geomspace(0.05, 20, 49):
            pose = rel.copy()
            pose[:3, 3] *= s
            clip = depth.parallax(ims[i], torch.from_numpy(pose).float()[None], depth=res)
            ok = ~clip.holes[0]
            if ok.float().mean() < MIN_RENDERED:
                continue
            p = _psnr(clip.frames[0][:, ok], ims[j][:, ok])
            if best is None or p > best[0]:
                best = (p, s, clip.frames[0], _share(clip.holes[0]))
        assert best is not None  # noqa: S101
        print(
            json.dumps(
                {
                    "case": "parallax_real_view",
                    "scene": scene,
                    "views": [files[i].name, files[j].name],
                    "baseline_m": round(float(np.linalg.norm(rel[:3, 3])), 4),
                    "best_scale": round(float(best[1]), 3),
                    "psnr_rendered": best[0],
                    "hole_share": best[3],
                    "psnr_unwarped": _psnr(ims[i], ims[j]),
                }
            )
        )
        if (i, j) == (0, 3):
            _sheet([[ims[i], best[2], ims[j]]], sheets / f"parallax_real_{scene}.jpg", width=400)


# --- removal ---


def _davis(name: str, n: int = T) -> tuple[torch.Tensor, torch.Tensor]:
    """Frames `[T, 3, H, W]` uint8 and object masks `[T, H, W]` (any object)."""
    jpg = sorted((DAVIS / "JPEGImages" / "480p" / name).glob("*.jpg"))[:n]
    png = sorted((DAVIS / "Annotations" / "480p" / name).glob("*.png"))[:n]
    frames = torch.stack([torch.from_numpy(np.array(Image.open(f).convert("RGB"))).permute(2, 0, 1) for f in jpg])
    masks = torch.stack([torch.from_numpy(np.array(Image.open(f)) > 0) for f in png])
    return frames, masks


def _flicker(out: torch.Tensor, ref: torch.Tensor, region: torch.Tensor) -> float:
    d = (out[1:].float() - out[:-1].float()) - (ref[1:].float() - ref[:-1].float())
    both = region[1:] & region[:-1]
    return round(d.abs().permute(1, 0, 2, 3)[:, both].mean().item(), 2)


def _per_frame_lama(lama: Any, frames: torch.Tensor, region: torch.Tensor) -> torch.Tensor:  # noqa: ANN401
    out = []
    for a in range(0, len(frames), 8):
        x = frames[a : a + 8].cuda().float() / 255
        m = region[a : a + 8, None].cuda().float()
        y = lama(x, mask=m).image.clamp(0, 1)
        out.append(_u8(torch.where(m > 0, y, x)).cpu())
    return torch.cat(out)


def remove(sheets: Path, name: str) -> None:
    dev = torch.device("cuda")
    obj, om = _davis("dog")
    bg, _ = _davis(name)
    comp = torch.where(om[:, None], obj, bg)
    lama = restoration.load("big-lama", device=dev)
    rows = []
    shown = [0, 13, 26, 39]
    rows.append([comp[t] for t in shown])
    for fid in ("sea-raft-s", "neuflow-v2"):
        fm = flow.load(fid, device=dev)
        out, st = _timed(lambda fm=fm: restoration.remove_objects(comp, om, flow=fm, inpaint=lama))
        region = out.mask
        copied, made = region & ~out.inpainted, out.inpainted
        o, r = out.frames.permute(1, 0, 2, 3), bg.permute(1, 0, 2, 3)
        print(
            json.dumps(
                {
                    "case": "remove",
                    "clip": f"dog pasted on {name}",
                    "frames": [T, *comp.shape[-2:]],
                    "flow": fid,
                    "region_share": _share(region),
                    "copied_share_of_region": round(copied.sum().item() / region.sum().item(), 4),
                    "keyframes": list(out.keyframes),
                    "psnr_region": _psnr(o[:, region], r[:, region]),
                    "psnr_copied": _psnr(o[:, copied], r[:, copied]) if copied.any() else None,
                    "psnr_inpainted": _psnr(o[:, made], r[:, made]) if made.any() else None,
                    "flicker": _flicker(out.frames, bg, region),
                    "outside_unchanged": bool(torch.equal(o[:, ~region], comp.permute(1, 0, 2, 3)[:, ~region])),
                    "ms_per_frame": round(st["warm_s"] / T * 1000, 1),
                    **st,
                }
            )
        )
        rows.append([out.frames[t] for t in shown])
        del fm
    base, st = _timed(lambda: _per_frame_lama(lama, comp, region))
    o = base.permute(1, 0, 2, 3)
    print(
        json.dumps(
            {
                "case": "remove_baseline_per_frame_lama",
                "clip": f"dog pasted on {name}",
                "psnr_region": _psnr(o[:, region], r[:, region]),
                "flicker": _flicker(base, bg, region),
                "ms_per_frame": round(st["warm_s"] / T * 1000, 1),
                **st,
            }
        )
    )
    rows.append([base[t] for t in shown])
    rows.append([bg[t] for t in shown])
    _sheet(rows, sheets / f"remove_dog_on_{name}.jpg", width=240)


def text(sheets: Path, prompt: str) -> None:
    frames, gt = _davis("hike")
    dev = torch.device("cuda")
    out, st = _timed(lambda: restoration.remove_objects(frames, text=prompt, device=dev), reps=1)
    print(
        json.dumps(
            {
                "case": "remove_text",
                "clip": "hike",
                "text": prompt,
                "frames": [T, *frames.shape[-2:]],
                "gt_covered": round((out.mask & gt).sum().item() / gt.sum().item(), 4),
                "region_share": _share(out.mask),
                "copied_share_of_region": round((out.mask & ~out.inpainted).sum().item() / out.mask.sum().item(), 4),
                "keyframes": list(out.keyframes),
                "ms_per_frame": round(st["warm_s"] / T * 1000, 1),
                **st,
            }
        )
    )
    shown = [0, 13, 26, 39]
    _sheet(
        [[frames[t] for t in shown], [out.frames[t] for t in shown]],
        sheets / f"remove_text_hike_{prompt.replace(', ', '_')}.jpg",
        width=240,
    )


if __name__ == "__main__":
    case, out_dir = sys.argv[1], Path(sys.argv[2])
    with torch.inference_mode():
        if case == "effects":
            effects(out_dir)
        elif case == "remove":
            remove(out_dir, sys.argv[3])
        else:
            text(out_dir, sys.argv[3])
