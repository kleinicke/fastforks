"""SAM 3D Body runner: body mesh recovery per person box (`pipeline.Estimator`).

The image backbone is DINOv3 ViT-H+ (`features.models.dinov3.net`) with the weights of this checkpoint; the mesh
comes from the MHR body model (`mhr`).
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING

import torch

from fastforks._core.checkpoint import load_strict
from fastforks._core.runner import host
from fastforks._optimize.conv_ops import half_linears
from fastforks.features.models.dinov3.model import _FP16_SCORES, epilogue_rows
from fastforks.features.models.dinov3.model import Kernels as DinoKernels
from fastforks.features.models.dinov3.native import backbone_periods, backbone_state
from fastforks.features.models.dinov3.net import CONFIGS, DINOv3ViT, rope_table
from fastforks.kernels import flash_hacc, vit_gemm
from fastforks.kernels.dpt_fused import DptFused
from fastforks.kernels.flash_hacc import Flash64
from fastforks.pose._runner import Forward, MeshRunner
from fastforks.shared.arena import upload
from fastforks.shared.cuda_graphs import GraphCache

from . import net
from .mhr import MHR
from .params import CHUNK, KEYPOINTS, mesh_shapes
from .pipeline import Estimator
from .rig_kernels import FastMHR

if TYPE_CHECKING:
    from fastforks.pose._runner import Context

ARCH = "vith16plus"
_STREAM_SCALE = 8.0  # fixed: the fp16 residual stream of ViT-H+ runs past 65504 without it (as `features` DINOv3)
_BACKBONE = "backbone."


def _backbone(
    sd: dict[str, torch.Tensor], what: str, device: torch.device, dtype: torch.dtype, *, epilogues: bool = False
) -> DINOv3ViT:
    with torch.device("meta"):
        vit = DINOv3ViT(CONFIGS[ARCH])
    scale = _STREAM_SCALE if dtype == torch.float16 else 1.0
    state = backbone_state(sd)
    # Orin Nano (host and GPU share 7.6 GB): the checkpoint's tensors (memory-mapped) tensor by tensor to the GPU, cast
    # and packed there; the float32 cast and the merged copies on the host ran it out at load
    integrated = device.type == "cuda" and torch.cuda.get_device_properties(device).is_integrated
    stored = next(v.dtype for v in state.values() if v.is_floating_point()) if integrated else dtype
    vit = vit.load(state, scale, what, stored).eval()
    vit = vit.to(device, dtype).pack() if integrated else vit.pack()
    if epilogues:
        vit = epilogue_rows(vit)
    vit.periods = backbone_periods(sd)
    if device.type == "cuda" and not integrated:
        upload(vit, device)
        return vit
    return vit.to(device)


class Portable(MeshRunner):
    """Plain PyTorch. float16: the backbone's weights and activations; the decoders and the body model stay float32."""

    batch = None
    group = CHUNK
    takes_intrinsics = True

    dtypes = ("float32", "float16")
    compiled_methods = ("_encode",)  # the backbone; the decoders' read-outs pose MHR (float64, CPU) per layer

    def __init__(self, ctx: Context) -> None:
        """Build the backbone, the decoders and the body model."""
        super().__init__(ctx)
        what = f"{ctx.variant.ref} checkpoint"
        sd = ctx.state_dict(0, strip="")
        with torch.device("meta"):
            heads = net.SAM3DBody()
        load_strict(heads, {k: v for k, v in sd.items() if not k.startswith(_BACKBONE)}, what, assign=True)
        heads.eval().to(ctx.device, torch.float32)
        backbone = self._make_backbone(sd, what, ctx)
        del sd
        mhr = self._make_mhr(ctx.state_dict(1, strip=""), ctx.device)
        self.backbone = backbone
        self.nets = (heads, backbone if isinstance(backbone, torch.nn.Module) else backbone.net)
        me = weakref.proxy(self)  # no reference cycle; late bound: compile() swaps in a compiled `_encode`
        self.estimator = Estimator(heads, lambda x: me._encode(x), mhr, ctx.device, ctx.torch_dtype)  # noqa: PLW0108, SLF001
        self.faces = mhr.faces
        self.extra_shapes = mesh_shapes(mhr.base_shape.shape[0], mhr.offsets.shape[0])

    def _make_backbone(self, sd: dict[str, torch.Tensor], what: str, ctx: Context) -> torch.nn.Module | _FastBackbone:
        return _backbone(sd, what, ctx.device, ctx.torch_dtype)

    def _make_mhr(self, sd: dict[str, torch.Tensor], device: torch.device) -> MHR:
        return MHR(sd, device)

    def networks(self) -> tuple[torch.nn.Module, ...]:
        """The decoders and the backbone."""
        return self.nets

    def module(self) -> torch.nn.Module:
        """The backbone: crops `[B, 3, 512, 512]` RGB in `[0, 1]` -> features `[B, 1280, 32, 32]` (with "no mask").

        The decoders stay outside: between their layers each read-out poses the MHR body model (a float64 skeleton
        on the CPU), and the hand crops and the prompted second pass depend on the first pass's results.
        """
        est = self.estimator

        def fn(_net: torch.nn.Module, crops: torch.Tensor) -> torch.Tensor:
            return est.embed((crops - est.mean) / est.std)

        parts = torch.nn.ModuleList((self.nets[1], est.net.prompt_encoder))
        return Forward(parts, fn, output_names=("embeddings",))

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """The backbone on normalised crops: the compiled entry point."""
        return self.backbone(x)

    @host
    def __call__(
        self, image: torch.Tensor, boxes: torch.Tensor | None, intrinsics: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """Meshes and keypoints of the people in `boxes`; every score is 1 (the network predicts no confidence)."""
        assert boxes is not None  # noqa: S101 - the task API checks top-down calls
        return self.estimate_batch(image, [boxes], intrinsics)[0]

    @host
    def estimate_batch(
        self, images: torch.Tensor, boxes: list[torch.Tensor], intrinsics: torch.Tensor | None = None
    ) -> list[dict[str, torch.Tensor]]:
        """`__call__` on every image `[B, 3, H, W]` with its boxes: the people of all of them in one network call."""
        counts = [len(b) for b in boxes]
        every = torch.cat(boxes).float()
        out = self.estimator(images, every, intrinsics, counts)
        out["keypoint_scores"] = every.new_ones(len(every), KEYPOINTS)
        out["scores"] = every.new_ones(len(every))
        split = {name: v.split(counts) for name, v in out.items()}
        return [{name: v[i] for name, v in split.items()} for i in range(len(boxes))]


class _FastBackbone(DinoKernels):
    """The `features` DINOv3 ViT-H+ kernels network (flash attention, fused GEMMs) on this checkpoint."""

    def __init__(self, sd: dict[str, torch.Tensor], what: str, device: torch.device) -> None:
        """Fold the checkpoint's backbone (scale 8, float16) and pack it; no Runner context (no graphs, no options)."""
        cfg = CONFIGS[ARCH]
        bb = backbone_state(sd)
        self.scales = [
            (
                bb[f"layer.{i}.layer_scale1.lambda1"].to(device).float() / _STREAM_SCALE,
                bb[f"layer.{i}.layer_scale2.lambda1"].to(device).float() / _STREAM_SCALE,
            )
            for i in range(cfg.num_layers)
        ]
        self.net = _backbone(sd, what, device, torch.float16, epilogues=True)
        assert self.net.periods is not None  # noqa: S101 - _backbone installs the checkpoint periods
        self.periods = self.net.periods.to(device)
        self.cfg, self.attn = cfg, Flash64(fp16_scores=ARCH in _FP16_SCORES)
        flash_hacc.load(device)
        self.k = DptFused(device)
        self.vit = vit_gemm.load(device)
        self._rope: dict[tuple[int, int], torch.Tensor] = {}

    def _rope_table(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        """As DINOv3's, with the checkpoint's stored periods."""
        if (h, w) not in self._rope:
            cos, sin = rope_table(
                h, w, self.cfg.hidden_size // self.cfg.num_heads, self.cfg.rope_theta, device, self.periods
            )
            half = cos.shape[1] // 2
            self._rope[h, w] = torch.stack((cos[:, :half], sin[:, :half]), 1).contiguous()
        return self._rope[h, w]

    def __call__(self, image: torch.Tensor) -> torch.Tensor:  # ty: ignore[invalid-method-override]
        """Final-norm tokens `[B, 5 + h w, C]` (float16) of a normalised float16 batch."""
        with torch.autocast("cuda", enabled=False):
            return self._forward(image, ())[0]


class Kernels(Portable):
    """float16 on CUDA: the backbone on the DINOv3 kernels (flash_hacc, dpt_fused, vit_gemm) and the MHR rig kernels.

    The decoder layers' products and attention run in float16, their norms, sums and the heads in float32; each decoder
    pass replays a CUDA graph (the passes launch thousands of small kernels: graphs cut a one-person call by about a
    third).
    """

    replays = False  # the backbone, most of a call, runs without graphs

    def __init__(self, ctx: Context) -> None:
        """Portable's build with the kernels; float16 decoder products; CUDA graphs of the decoder passes."""
        super().__init__(ctx)
        if ctx.device.type == "cuda":
            est = self.estimator
            for hand in (False, True):
                half_linears(est.net.branch("decoder", hand=hand))
            # body: the first pass and the prompted one (1-4 prompts for one person); hand: two crops per person
            est.graphs = {False: GraphCache(est._body, graphs=5), True: GraphCache(est._hand, graphs=1)}  # noqa: SLF001

    def release_graphs(self) -> None:
        """Drop the decoder passes' CUDA graphs."""
        for cache in (self.estimator.graphs or {}).values():
            cache.release()

    def _make_mhr(self, sd: dict[str, torch.Tensor], device: torch.device) -> MHR:
        return FastMHR(sd, device)

    def _make_backbone(self, sd: dict[str, torch.Tensor], what: str, ctx: Context) -> _FastBackbone:
        return _FastBackbone(sd, what, ctx.device)

    module = MeshRunner.module  # the backbone's kernels are not exportable


RUNNERS = {"portable": Portable, "kernels": Kernels}
