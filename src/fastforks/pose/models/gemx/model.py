"""GEM-X Body Pose in plain PyTorch: body mesh recovery per person box.

DINOv3 ViT-H+ (`features.models.dinov3`) and `net.BodyHead` on the person crops give SOMA parameters and a crop
camera; the SOMA body model (`soma`) poses the 77 joints and the mesh.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, cast

import numpy as np
import torch

from fastforks._core.checkpoint import load_strict
from fastforks._core.runner import host as host_code
from fastforks.features.models.dinov3 import model as dino
from fastforks.features.models.dinov3.config import REGISTERS
from fastforks.features.models.dinov3.native import backbone_periods, backbone_state
from fastforks.features.models.dinov3.net import CONFIGS, DINOv3ViT
from fastforks.features.models.dinov3.params import Params as DinoParams
from fastforks.pose._runner import Forward, MeshRunner
from fastforks.shared.arena import upload

from . import cuda, host, net, soma, soma_correctives, soma_rig

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fastforks.pose._runner import Context

ARCH = "vith16plus"
_STREAM_SCALE = 8.0  # fixed: the fp16 residual stream of ViT-H+ runs past 65504 without it (as `features` DINOv3)
_HEAD = "soma_head."
FOLD_HEAD = True  # fixed: kernels-mode switch, head cross-attention projections folded (`net._Layer._folded`)


class BodyPose:
    """The two networks of `body_s240000.ckpt`. float16: the backbone; the head stays float32."""

    def __init__(
        self,
        sd: Mapping[str, torch.Tensor],
        what: str,
        device: torch.device,
        dtype: torch.dtype,
        kernels: Context | None = None,
    ) -> None:
        """`sd`: the checkpoint's `state_dict` entry with its key names; `kernels`: the backbone on DINOv3's kernels."""
        with torch.device("meta"):
            head = net.BodyHead()
        state = {k.removeprefix(_HEAD): v for k, v in sd.items() if k.startswith(_HEAD)}
        load_strict(head, net.head_state(state), what, assign=True)
        self.head = head.eval().to(device, torch.float32)
        self.device, self.dtype = device, dtype
        if kernels is not None:  # flash attention, fused GEMMs, RoPE, CUDA graphs
            params = DinoParams(arch=ARCH, fp16_accumulate=False)
            runner = dino.Kernels(dataclasses.replace(kernels, params=params, user_state=backbone_state(sd)))
            runner.net.periods = backbone_periods(sd)
            self.runner = runner
            self.backbone = lambda x: runner(x, ())["last_hidden_state"]
            self.dtype = torch.float32
            return
        with torch.device("meta"):
            backbone = DINOv3ViT(CONFIGS[ARCH])
        scale = _STREAM_SCALE if dtype == torch.float16 else 1.0
        backbone.load(backbone_state(sd), scale, what, dtype).eval()
        backbone.periods = backbone_periods(sd)
        if device.type == "cuda" and torch.cuda.get_device_properties(device).is_integrated:
            # Orin Nano: tensor by tensor from the memory-mapped checkpoint, packed on the GPU (packing on the host
            # first held a second 3 GB copy beside the GPU's and ran its 7.6 GB out at load)
            self.backbone = backbone.to(device).pack()
        elif device.type == "cuda":
            upload(backbone.pack(), device)
            self.backbone = backbone
        else:
            self.backbone = backbone.pack().to(device)

    def network(self, crops: torch.Tensor, cliff: torch.Tensor) -> net.GemBody:
        """Normalised crops `[B, 3, 256, 256]` and their CLIFF features `[B, 3]` (`host.cliff_features`): a forward."""
        context = self.backbone(crops.to(self.device, self.dtype))[:, 1 + REGISTERS :].float()
        return self.head(context, cliff)


class Portable(MeshRunner):
    """Plain PyTorch. float16: the backbone's weights and activations; the head and the body model stay float32."""

    batch = None
    takes_intrinsics = True

    dtypes = ("float32", "float16")
    compiled_methods = ("_network",)  # the crops and the SOMA body model (partly NumPy) stay eager

    def __init__(self, ctx: Context) -> None:
        """Build the two networks and the body model."""
        super().__init__(ctx)
        sd = ctx.state_dict(0, key="state_dict", strip="")
        self.pose = BodyPose(sd, f"{ctx.variant.ref} checkpoint", ctx.device, ctx.torch_dtype, self._kernels(ctx))
        del sd
        rig = soma_rig.load(*ctx.weights()[2:5])
        self.body = soma.Body(rig, soma_correctives.arrays(ctx.state_dict(1, strip="")), ctx.device)
        self.faces = torch.from_numpy(rig.faces.astype(np.int64)).to(ctx.device)
        self.extra_shapes = host.mesh_shapes(len(rig.shape))

    def _kernels(self, ctx: Context) -> Context | None:  # noqa: ARG002 - the subclass uses it
        """The context the backbone's kernels are built from (none: plain PyTorch)."""
        return None

    def networks(self) -> tuple[torch.nn.Module, ...]:
        """The head and the backbone."""
        return (self.pose.head, *(m for m in (self.pose.backbone,) if isinstance(m, torch.nn.Module)))

    def module(self) -> torch.nn.Module:
        """Backbone and head: crops `[B, 3, 256, 256]` RGB in `[0, 1]` and CLIFF features `[B, 3]` -> SOMA parameters.

        Outputs: `rotations` `[B, 77, 3, 3]`, `identity` `[B, 128]`, `scales` `[B, 57]`, `camera` `[B, 3]` (crop
        camera); the crops, `host.cliff_features` and the SOMA body model stay outside.
        """
        mean, std = (torch.from_numpy(v).to(self.ctx.device).view(1, 3, 1, 1) for v in (host.MEAN, host.STD))

        def fn(_net: torch.nn.Module, crops: torch.Tensor, cliff: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return tuple(self.pose.network((crops - mean) / std, cliff))[:4]

        names = ("rotations", "identity", "scales", "camera")
        return Forward(torch.nn.ModuleList(self.networks()), fn, output_names=names, input_names=("image", "cliff"))

    def example_extras(self, crops: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """`module()`'s CLIFF input for example crops: a person centred in the image, its crop as wide as the focal."""
        return (crops.new_tensor((0.0, 0.0, 1.0)).expand(crops.shape[0], 3).contiguous(),)

    def _network(self, crops: torch.Tensor, cliff: torch.Tensor) -> net.GemBody:
        """`BodyPose.network`: the compiled entry point."""
        return self.pose.network(crops, cliff)

    @host_code
    def __call__(
        self, image: torch.Tensor, boxes: torch.Tensor | None, intrinsics: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """Meshes and keypoints of the people in `boxes`; every score is 1 (the network predicts no confidence)."""
        assert boxes is not None  # noqa: S101 - the task API checks top-down calls
        return self.estimate_batch(image, [boxes], None if intrinsics is None else intrinsics[None])[0]

    def _crops(self, image: torch.Tensor, squares: np.ndarray) -> torch.Tensor:
        """The normalised crops of one image `[1, 3, H, W]`; on CUDA the same integer arithmetic as `host.crop`."""
        if self.ctx.device.type == "cuda":
            pixels = (image[0].permute(1, 2, 0) * 255).round().clamp(0, 255).byte()
            return cuda.prepare(pixels, squares, self.ctx.device)
        return torch.from_numpy(host.prepare(host.frame(image.float().cpu().numpy()), squares))

    @host_code
    def estimate_batch(
        self, images: torch.Tensor, boxes: list[torch.Tensor], intrinsics: torch.Tensor | None = None
    ) -> list[dict[str, torch.Tensor]]:
        """`__call__` on every image `[B, 3, H, W]` with its boxes: `host.CHUNK` people per network call."""
        counts = [len(b) for b in boxes]
        height, width = images.shape[-2:]
        given = [None] * len(boxes) if intrinsics is None else intrinsics.cpu().numpy()
        cameras = np.concatenate([host.cameras(width, height, n, k) for n, k in zip(counts, given, strict=True)])
        squares = host.square_boxes(torch.cat(boxes).float().cpu().numpy())
        owner = np.repeat(np.arange(len(boxes)), counts)

        def put(a: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(self.ctx.device)

        parts: list[dict[str, torch.Tensor]] = []
        for s in range(0, len(squares), host.CHUNK):
            chunk = squares[s : s + host.CHUNK]
            k, of = cameras[s : s + host.CHUNK], owner[s : s + host.CHUNK]
            cut = [self._crops(images[i : i + 1], chunk[of == i]) for i in np.unique(of).tolist()]
            crops = torch.cat(cut) if len(cut) > 1 else cut[0]
            cliff = torch.from_numpy(host.cliff_features(chunk, k)).to(self.ctx.device)
            got = {name: t.cpu().numpy() for name, t in self._network(crops, cliff)._asdict().items()}
            body = self.body(got["identity"], got["scales"], got["rotations"], np.zeros((len(chunk), 3), np.float32))
            seen = host.people(body["joints"].cpu().numpy(), host.translation(got["camera"], chunk, k), k)
            out = {name: put(a) for name, a in seen.items()}
            out["keypoints_3d"], out["vertices"] = body["joints"], body["vertices"]
            out["local_rotations"] = put(got["rotations"])
            out["shape_params"], out["scale_params"] = put(got["identity"]), put(got["scales"])
            parts.append(out)
        split = {name: torch.cat([p[name] for p in parts]).split(counts) for name in parts[0]}
        return [{name: v[i] for name, v in split.items()} for i in range(len(boxes))]


class Kernels(Portable):
    """The backbone on DINOv3's `Kernels` (flash attention, fused GEMMs, RoPE, CUDA graphs)."""

    replays = False  # no CUDA graphs

    def __init__(self, ctx: Context) -> None:
        """`Portable`, with the folded head (`FOLD_HEAD`) and the SOMA fit's rotations on `soma_fit`."""
        super().__init__(ctx)
        if isinstance(self.body.fit, cuda.GpuFitter):
            self.body.fit.fast = True
        for layer in self.pose.head.layers:
            cast("net._Layer", layer).folded = FOLD_HEAD  # noqa: SLF001 - Head.layers stores the private decoder blocks

    def _kernels(self, ctx: Context) -> Context:
        """The context itself: `BodyPose` swaps in DINOv3's parameters."""
        return ctx

    module = MeshRunner.module  # the backbone's kernels are not exportable


RUNNERS = {"portable": Portable, "kernels": Kernels}
