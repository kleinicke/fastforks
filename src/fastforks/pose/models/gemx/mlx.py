"""GEM-X Body Pose on Apple MLX: NumPy in and out, no torch on a warm conversion cache.

The networks are the DINOv3 ViT-H+ of `features.models.dinov3.mlx_net` and `mlx_net`'s head, the body model
`mlx_soma`. `arrays` converts a loaded checkpoint (needs torch).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.mlx import convert_cached, converted, mx
from fastforks.features.models.dinov3 import mlx_net as dinov3
from fastforks.features.models.dinov3.config import CONFIGS, PATCH, REGISTERS, rope_table_host
from fastforks.pose._runner import MeshRunner
from fastforks.shared.mlx_vit import rope_tables

from . import host, mlx_net, mlx_soma, soma_fit, soma_rig
from .soma_fit import Fitter

if TYPE_CHECKING:
    from collections.abc import Mapping

    import torch

    from fastforks.pose._runner import Context

ARCH = "vith16plus"
STREAM_SCALE = 8.0  # fixed: the fp16 residual stream of ViT-H+ runs past 65504 without it (as `features` DINOv3)
VIT = "vit."  # the backbone's arrays (run dtype); everything else is stored float32
PERIODS = "rope_periods"  # the checkpoint's RoPE periods (float32)
LAYOUT = "gemx-v1"
CORRECTIVES_LAYOUT = "soma-correctives-v1"
REGRESSOR_LAYOUT = "soma-regressor-v1"
RIG_LAYOUT = "soma-rig-v1"
_HEAD = "soma_head."


def arrays(sd: Mapping[str, torch.Tensor], dtype: str) -> dict[str, mx.array]:
    """The checkpoint's `state_dict` entry -> the backbone (`vit.`, `dtype`) and the head and periods (float32)."""
    from fastforks.features.models.dinov3.native import backbone_periods, backbone_state  # noqa: PLC0415 - torch

    from . import net  # noqa: PLC0415 - converting imports torch

    scale = STREAM_SCALE if dtype == "float16" else 1.0
    vit = dinov3.divide_stream(dinov3.prepare(backbone_state(sd)), scale)
    out = {VIT + k: v.astype(getattr(mx, dtype)) for k, v in vit.items()}
    out[PERIODS] = mx.array(backbone_periods(sd).numpy())
    head = {k.removeprefix(_HEAD): v for k, v in sd.items() if k.startswith(_HEAD)}
    out.update(mlx_net.prepare({k: v.float().numpy() for k, v in net.head_state(head).items()}))
    return out


def frame(image: np.ndarray) -> mx.array:
    """`host.frame` on the GPU: the uint8 RGB image `[H, W, 3]` of an input `[1, 3, H, W]` float32 in [0, 1]."""
    x = mx.array(np.ascontiguousarray(image[0], np.float32))
    return mx.clip(mx.round(x * 255), 0, 255).astype(mx.uint8).transpose(1, 2, 0)


def prepare(image: mx.array, squares: np.ndarray) -> mx.array:
    """`host.prepare` on the GPU, bit-exact: the same integer taps, the normalisation as a table made in NumPy."""
    height, width = image.shape[:2]
    axes = [host._axes(b) for b in squares]  # noqa: SLF001 - the same fixed-point grid as the NumPy crop
    x, y = (mx.array(np.stack(a).astype(np.int32)) for a in zip(*axes, strict=True))  # [B, SIZE] in 1/32 pixel
    tab = host._TAB  # noqa: SLF001
    x0, fx, y0, fy = x // tab, x % tab, y // tab, y % tab
    out = mx.zeros((len(squares), host.SIZE, host.SIZE, 3), mx.int32)
    for dy, ty in ((0, tab - fy), (1, fy)):
        yy = y0 + dy
        wy = ty * ((yy >= 0) & (yy < height))
        rows = mx.clip(yy, 0, height - 1)
        for dx, tx in ((0, tab - fx), (1, fx)):
            xx = x0 + dx
            wx = tx * ((xx >= 0) & (xx < width))
            tap = image[rows[:, :, None], mx.clip(xx, 0, width - 1)[:, None, :]].astype(mx.int32)
            out = out + tap * (wy[:, :, None] * wx[:, None, :])[..., None]
    crops = (out + tab * tab // 2) // (tab * tab)
    table = (np.arange(256, dtype=np.float32)[:, None] / np.float32(255) - host.MEAN) / host.STD
    return mx.array(np.ascontiguousarray(table, np.float32))[crops, mx.arange(3)].transpose(0, 3, 1, 2)


class BodyPose:
    """`model.BodyPose` on MLX arrays."""

    def __init__(self, converted: Mapping[str, mx.array], dtype: str) -> None:
        """`converted`: `arrays` for the same `dtype`."""
        self.cfg = CONFIGS[ARCH]
        self.vit = {k[len(VIT) :]: v for k, v in converted.items() if k.startswith(VIT)}
        self.head = {k: v for k, v in converted.items() if not k.startswith(VIT) and k != PERIODS}
        self.scale = STREAM_SCALE if dtype == "float16" else 1.0
        self.dtype = getattr(mx, dtype)
        cells = host.SIZE // PATCH
        head_dim = self.cfg.hidden_size // self.cfg.num_heads
        cos, sin = rope_table_host(cells, cells, head_dim, self.cfg.rope_theta, np.array(converted[PERIODS]))
        self.rope = tuple(a.astype(self.dtype) for a in rope_tables(mx.array(cos), mx.array(sin), 1 + REGISTERS))

    def __call__(self, image: mx.array, squares: np.ndarray, intrinsics: np.ndarray) -> dict[str, mx.array]:
        """`net.GemBody`'s fields for the people in `squares` of a uint8 RGB image (`frame`), one forward."""
        crops = prepare(image, squares).astype(self.dtype)
        tokens = dinov3.forward(self.vit, self.cfg, (), self.scale, crops, *self.rope)[0]
        context = tokens[:, 1 + REGISTERS :].astype(mx.float32)
        mx.eval(context)
        out = mlx_net.forward(self.head, context, mx.array(host.cliff_features(squares, intrinsics)))
        mx.eval(out)
        return out


def load_rig(ctx: Context) -> soma_rig.Rig:
    """`soma_rig.load` of SOMA's three files from the conversion cache (parsing the USD text took 0.2 s of a load)."""
    files = ctx.weights()[2:5]

    def build() -> tuple[dict[str, mx.array], dict[str, str]]:
        made = soma_rig.load(*files)
        twist = {f"twist.{k}": v for k, v in made.twist._asdict().items()}
        fields = {k: v for k, v in made._asdict().items() if k != "twist"} | twist
        return {k: mx.array(v) for k, v in fields.items()}, {}

    others = "-".join(f.sha256[:8] for f in ctx.variant.weights[3:5])
    stored = convert_cached(ctx, f"{RIG_LAYOUT}-{others}", build, weights=2, sources=(Path(soma_rig.__file__),)).arrays
    fields = {k: np.array(v) for k, v in stored.items()}
    twist = {k.removeprefix("twist."): fields.pop(k) for k in [k for k in fields if k.startswith("twist.")]}
    return soma_rig.Rig(**fields, twist=soma_rig.Twist(**twist))


def regressor(ctx: Context, rig: soma_rig.Rig) -> np.ndarray:
    """`soma_fit.Fitter`'s joint regressor from the conversion cache: its solves take about 1 s of every load."""
    others = "-".join(f.sha256[:8] for f in ctx.variant.weights[3:5])  # the rig's other two files
    stored = convert_cached(
        ctx,
        f"{REGRESSOR_LAYOUT}-{others}",
        lambda: ({"regressor": mx.array(Fitter(rig).regressor)}, {}),
        weights=2,
        sources=(Path(soma_fit.__file__), Path(soma_rig.__file__)),
    )
    return np.array(stored.arrays["regressor"])


class MlxPortable(MeshRunner):
    """Apple MLX. float16: the backbone's weights and activations; the head and the body model stay float32."""

    takes_intrinsics = True

    dtypes = ("float32", "float16")
    arrays = "numpy"

    def __init__(self, ctx: Context) -> None:
        """The networks and the body model's correctives from the conversion cache, the rig from SOMA's files."""
        super().__init__(ctx)

        def build() -> tuple[dict[str, mx.array], dict[str, str]]:
            return arrays(ctx.state_dict(0, key="state_dict", strip=""), ctx.dtype), {}

        layout = f"{LAYOUT}-s{STREAM_SCALE:g}" if ctx.dtype == "float16" else LAYOUT
        net = convert_cached(ctx, layout, build, dtype=ctx.dtype, fp32=lambda name: not name.startswith(VIT)).arrays
        self.pose = BodyPose(net, ctx.dtype)
        rig = load_rig(ctx)

        def correctives() -> dict[str, mx.array]:
            return mlx_soma.correctives_arrays(ctx.state_dict(1, strip=""))  # converting imports torch

        self.body = mlx_soma.Body(rig, converted(ctx, CORRECTIVES_LAYOUT, correctives, weights=1), regressor(ctx, rig))
        self.faces = rig.faces.astype(np.int64)  # ty: ignore[invalid-assignment] - an array runner: NumPy
        self.extra_shapes = host.mesh_shapes(len(rig.shape))

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self, image: np.ndarray, boxes: np.ndarray | None, intrinsics: np.ndarray | None = None
    ) -> dict[str, np.ndarray]:
        """Meshes and keypoints of the people in `boxes`; every score is 1 (the network predicts no confidence)."""
        assert boxes is not None  # noqa: S101 - the task API checks top-down calls
        pixels = frame(image)
        squares = host.square_boxes(boxes)
        parts: list[dict[str, np.ndarray]] = []
        for s in range(0, len(squares), host.CHUNK):
            chunk = squares[s : s + host.CHUNK]
            k = host.cameras(pixels.shape[1], pixels.shape[0], len(chunk), intrinsics)
            got = {name: np.array(a) for name, a in self.pose(pixels, chunk, k).items() if name != "token"}
            body = self.body(got["identity"], got["scales"], got["rotations"], np.zeros((len(chunk), 3), np.float32))
            joints = np.array(body["joints"])
            out = host.people(joints, host.translation(got["camera"], chunk, k), k)
            out["keypoints_3d"], out["vertices"] = joints, np.array(body["vertices"])
            out["local_rotations"] = got["rotations"]
            out["shape_params"], out["scale_params"] = got["identity"], got["scales"]
            parts.append(out)
        return {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}


RUNNERS = {"portable_mlx": MlxPortable}
