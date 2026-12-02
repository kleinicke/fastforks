"""Keypoint / match agreement of XFeat GPU variants with the CPU float32 reference on MegaDepth-1500 pairs.

    python results/xfeat_kspeed/agree.py --out rows.jsonl [--every 47]

Variants (CUDA): `kernels` (this tree's kernels mode), `ieee` (portable with every conv at IEEE FP32 = the kernels
convolutions before this change), `tf32` (portable with cuDNN TF32 = PyTorch's default). Reference: portable on the CPU.
Per pair: recall of the reference keypoints (same pixel position to 1e-3 px) and of its matches (same keypoint pair),
and the same between `kernels` and `ieee`. Options of tools/eval_matching.py (long side 1600, 2048 keypoints).
Capped unit, GPU lock.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import eval_matching as em  # noqa: E402

import fastforks.matching as task  # noqa: E402
from fastforks._core.patch import override  # noqa: E402


def precise_conv(layer: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """The kernels convolution before this change: cuDNN at IEEE FP32, heuristic algorithm."""
    return torch.ops.aten._convolution.default(  # noqa: SLF001
        x, layer.weight, layer.bias, layer.stride, layer.padding, layer.dilation, transposed=False,
        output_padding=[0, 0], groups=layer.groups, benchmark=False, deterministic=False, cudnn_enabled=True,
        allow_tf32=False,
    )


def keyset(k: np.ndarray) -> set:
    return {tuple(p) for p in np.round(k * 1000).astype(np.int64)}


def matchset(r) -> set:
    k1, k2 = np.round(r.keypoints1.cpu().numpy() * 1000).astype(np.int64), np.round(r.keypoints2.cpu().numpy() * 1000)
    p = r.pairs.cpu().numpy()
    return {(*k1[i], *k2.astype(np.int64)[j]) for i, j in p}


def recall(ref: set, x: set) -> float:
    return len(ref & x) / max(len(ref), 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=47)
    a = ap.parse_args()
    root = Path("/home/florian/projects/data/matching") / em.DATASET
    pairs = [(i, p[0], p[1]) for i, p in enumerate(em.load_pairs(root)) if i % a.every == 0]
    for ref in ("xfeat", "xfeat-lighterglue"):
        opts = em.sparse_options(ref)
        models = {
            "cpu": task.load(ref, mode="portable", device="cpu", **opts),
            "kernels": task.load(ref, mode="kernels", device="cuda", **opts),
            "ieee": task.load(ref, mode="portable", device="cuda", **opts),
            "tf32": task.load(ref, mode="portable", device="cuda", **opts),
        }
        for layer in models["ieee"]._runner.net.xfeat.net.modules():  # noqa: SLF001
            if isinstance(layer, nn.Conv2d):
                override(layer, precise_conv)
        stats: dict[str, list[float]] = {}
        for _, img1, img2 in em.pair_images(root / "images", pairs):
            out = {}
            for name, m in models.items():
                tf32 = name == "tf32"
                with torch.backends.cudnn.flags(enabled=True, allow_tf32=tf32, benchmark=False, deterministic=False):
                    dev = "cpu" if name == "cpu" else "cuda"
                    r = m(img1.to(dev), img2.to(dev))
                out[name] = (keyset(r.keypoints1.cpu().numpy()) | {(-1, *k) for k in keyset(r.keypoints2.cpu().numpy())},
                             matchset(r))
            for name in ("kernels", "ieee", "tf32"):
                stats.setdefault(f"{name}_kpt", []).append(recall(out["cpu"][0], out[name][0]))
                stats.setdefault(f"{name}_match", []).append(recall(out["cpu"][1], out[name][1]))
            stats.setdefault("kernels_vs_ieee_kpt", []).append(recall(out["ieee"][0], out["kernels"][0]))
            stats.setdefault("kernels_vs_ieee_match", []).append(recall(out["ieee"][1], out["kernels"][1]))
        row = {"ref": ref, "pairs": len(pairs), "every": a.every, "options": opts,
               "gpu": torch.cuda.get_device_name(), "torch": torch.__version__}
        row |= {k: {"mean": round(float(np.mean(v)), 5), "min": round(float(np.min(v)), 5)} for k, v in stats.items()}
        print(json.dumps(row), flush=True)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        del models
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
