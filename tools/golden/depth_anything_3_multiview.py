"""Depth Anything 3 multi-view goldens from the reference implementation.

Reference: upstream ByteDance-Seed/Depth-Anything-3 (`REF_COMMIT`), CPU float32: upstream `InputProcessor`
(process_res of `VARIANTS`, upper_bound_resize, OpenCV) on the 4 views of the `tests/synth.py` scene, then the network
built from upstream's config without poses (camera decoder, reference view `saddle_balanced`). The maps are upsampled to
the input size as the runner does (bilinear), intrinsics are at the input size and poses in the frame of view 0. Run
this with a Python that has OpenCV, omegaconf, addict and safetensors.

    FASTFORKS_GOLDEN_PATH=... python tools/golden/depth_anything_3_multiview.py DA3_CHECKOUT WEIGHTS_DIR [ref ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from _common import reference_tree, write

from synth import scene

UPSTREAM = "https://github.com/ByteDance-Seed/Depth-Anything-3"
REF_COMMIT = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
VARIANTS = {  # ref: (upstream config, weights directory, process_res)
    # at 252 two views tie as the reference view of Small (balance 0.950 and 0.963): float16 would take the other one
    "da3-small-multiview": ("da3-small", "DA3-SMALL", 280),
    "da3-base-multiview": ("da3-base", "DA3-BASE", 252),
    "da3-large-1.1-multiview": ("da3-large", "DA3-LARGE-1.1", 252),
    "da3-giant-1.1-multiview": ("da3-giant", "DA3-GIANT-1.1", 252),
}


def network(repo: Path, weights: Path, ref: str) -> torch.nn.Module:
    """Upstream's network of `ref` with the released weights."""
    sys.path.insert(0, str(reference_tree(repo, REF_COMMIT) / "src"))
    here = str(Path(__file__).resolve().parent)  # `depth_anything_3.py` in this directory would shadow the package
    sys.path[:] = [p for p in sys.path if p != here]
    sys.modules.pop("depth_anything_3", None)
    from depth_anything_3.cfg import create_object, load_config  # noqa: PLC0415
    from safetensors.torch import load_file  # noqa: PLC0415

    name, sub, _ = VARIANTS[ref]
    cfg = load_config(str(Path(sys.path[0]) / "depth_anything_3" / "configs" / f"{name}.yaml"))
    net = create_object(cfg)
    state = {k.removeprefix("model."): v for k, v in load_file(str(weights / sub / "model.safetensors")).items()}
    missing, unexpected = net.load_state_dict(state, strict=False)
    missing = [k for k in missing if "_aux." not in k]  # unused ray branch: some LayerNorms are not saved
    if missing or unexpected:
        raise RuntimeError((missing[:5], unexpected[:5]))
    return net.eval()


def predict(net: torch.nn.Module, x: torch.Tensor, size: tuple[int, int]) -> dict[str, torch.Tensor]:
    """Normalised views `[V, 3, h, w]` -> the runner's maps at `size`."""
    (h, w), (hh, ww) = size, x.shape[-2:]
    with torch.no_grad():
        out = net(x[None])

    def up(m: torch.Tensor) -> torch.Tensor:
        return F.interpolate(m[0][:, None].float(), size, mode="bilinear", align_corners=False)[:, 0]

    w2c = torch.eye(4).repeat(len(x), 1, 1)
    w2c[:, :3] = out.extrinsics[0][:, :3].float().cpu()
    k = out.intrinsics[0].float().cpu().clone()
    k[:, 0] *= w / ww
    k[:, 1] *= h / hh
    k[:, :2, 2] -= 0.5  # upstream: principal point at (W / 2, H / 2) in corner-origin pixels
    return {
        "depth": up(out.depth),
        "confidence": up(out.depth_conf),
        "intrinsics": k,
        "cam_to_world": w2c[0] @ torch.linalg.inv(w2c),
    }


def main() -> None:
    repo, weights = Path(sys.argv[1]), Path(sys.argv[2])
    images = scene()["images"]
    h, w = images.shape[1:3]
    for ref in sys.argv[3:] or VARIANTS:
        net = network(repo, weights, ref)
        from depth_anything_3.utils.io.input_processor import InputProcessor  # noqa: PLC0415

        x, _, _ = InputProcessor()(
            list(images), process_res=VARIANTS[ref][2], process_res_method="upper_bound_resize", sequential=True
        )
        x = x.reshape(-1, *x.shape[-3:])
        write(
            f"{ref}@1",
            {name: m.numpy() for name, m in predict(net, x, (h, w)).items()},
            family="depth_anything_3_multiview",
            upstream=f"{UPSTREAM}@{REF_COMMIT}",
            patch=None,
            settings=f"CPU float32, synth scene ({len(x)} views) at {h}x{w} -> network {x.shape[-2]}x{x.shape[-1]}, "
            f"torch {torch.__version__}",
            task="multiview",
        )


if __name__ == "__main__":
    main()
