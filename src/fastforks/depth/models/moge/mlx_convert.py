"""MoGe's conversion to the MLX layout (imports torch: only a converting load runs it; the arrays go to the cache).

`prepare` returns every array of the trunk (`p.*` in the run dtype, `f.*` float32) and of the MoGe-3 refiner (`r.*`
float32) by name, and the configuration `mlx_net.Trunk` needs; `mlx_net` and `mlx_refine` read them back without torch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from torch import nn

from fastforks._core.mlx import mx, to_mx
from fastforks.shared.mlx_vit import PATCH, dinov2_params

from .mlx_net import _LEVELS

if TYPE_CHECKING:
    from .net import ConvStack, MoGeNet
    from .sparse import SparseUNet


def _f32(v: torch.Tensor | np.ndarray) -> mx.array:
    a = v.detach().double().numpy() if isinstance(v, torch.Tensor) else v
    return mx.array(np.ascontiguousarray(a, dtype=np.float32))


def _conv_params(out: dict[str, mx.array], k: str, m: nn.Module) -> None:
    """A 3x3 convolution as `[O, 3, 3, I]`."""
    conv = cast("nn.Conv2d", m)
    out[k + ".weight"] = _f32(conv.weight.permute(0, 2, 3, 1))
    out[k + ".bias"] = _f32(cast("torch.Tensor", conv.bias))


def _stack_params(out: dict[str, mx.array], k: str, cs: ConvStack) -> None:
    """Residual blocks and resamplers of the levels below the top one (the input convolutions differ per stack)."""
    for i in range(_LEVELS):
        for j, blk in enumerate(cast("nn.Sequential", cs.res_blocks[i])):
            layers = cast("nn.Sequential", blk.layers)  # (norm, relu, conv) twice
            _conv_params(out, f"{k}.res{i}.{j}.conv1", layers[2])
            _conv_params(out, f"{k}.res{i}.{j}.conv2", layers[5])
        if i < _LEVELS - 1:
            up = cast("nn.Sequential", cs.resamplers[i])
            t = cast("nn.ConvTranspose2d", up[0])  # [I, O, 2, 2] -> [I, (a, b, O)]
            out[f"{k}.up{i}.t.weight"] = _f32(t.weight.permute(0, 2, 3, 1).reshape(t.weight.shape[0], -1))
            out[f"{k}.up{i}.t.bias"] = _f32(cast("torch.Tensor", t.bias).repeat(4))
            _conv_params(out, f"{k}.up{i}.conv", up[1])


def _mat(m: nn.Module) -> torch.Tensor:
    """A 1x1 convolution's weight as `[O, I]`."""
    return cast("nn.Conv2d", m).weight.detach()[:, :, 0, 0]


def trunk_arrays(net: MoGeNet, folded: dict[str, nn.Module]) -> tuple[dict[str, mx.array], dict[str, mx.array]]:
    """The float32 arrays of `mlx_net.forward`, `(run-dtype part, float32 part)`, of the network and its folded tops."""
    p = dinov2_params(net.encoder.backbone.state_dict(), PATCH)
    f: dict[str, mx.array] = {}
    proj = [cast("nn.Conv2d", m) for m in net.encoder.output_projections]
    for i, m in enumerate(proj):
        p[f"proj{i}.weight"] = _f32(_mat(m).T)
    p["proj.bias"] = _f32(torch.stack([cast("torch.Tensor", m.bias).detach().double() for m in proj]).sum(0))
    width = proj[0].weight.shape[0]
    for i in range(_LEVELS):  # the neck's inputs: the features (level 0) and the view-plane uv
        m = cast("nn.Conv2d", net.neck.input_blocks[i])
        w = _mat(m)
        if i == 0:
            p["neck.feat.weight"] = _f32(w[:, :width].T)
        p[f"neck.uv{i}.weight"] = _f32(w[:, -2:].T)  # [2, C]: the rows for u and v
        p[f"neck.uv{i}.bias"] = _f32(cast("torch.Tensor", m.bias))
    _stack_params(p, "neck", net.neck)
    for k, top in folded.items():
        cs = cast("ConvStack", getattr(net, f"{k}_head"))
        for i in range(_LEVELS):
            m = cast("nn.Conv2d", cs.input_blocks[i])
            p[f"{k}.in{i}.weight"] = _f32(_mat(m).T)
            p[f"{k}.in{i}.bias"] = _f32(cast("torch.Tensor", m.bias))
        _stack_params(p, k, cs)
        f[f"{k}.top.weight"] = _f32(top.get_buffer("head").permute(0, 2, 3, 1))
        f[f"{k}.plane"] = _f32(top.get_buffer("plane").T)  # [2, O]
        f[f"{k}.bias"] = _f32(top.get_buffer("bias"))
    # the neck's part of every head's top level: one convolution, its outputs split per head
    f["top.neck.weight"] = _f32(torch.cat([top.get_buffer("neck") for top in folded.values()]).permute(0, 2, 3, 1))
    linear = [m for m in net.scale_head if isinstance(m, nn.Linear)]
    for i, m in enumerate(linear):
        f[f"scale{i}.weight"] = _f32(m.weight.T)
        f[f"scale{i}.bias"] = _f32(m.bias)
    return p, f


def refiner_arrays(net: SparseUNet) -> dict[str, mx.array]:
    """The refiner's parameters (float32) by name `r.<part>.<w | b | ln_w ...>`; linear weights as `[in, out]`."""
    out: dict[str, mx.array] = {}

    def lin(name: str, m: Any) -> None:  # noqa: ANN401 - torch modules of the vendored net
        out[f"r.{name}.w"] = to_mx(m.weight.detach().float().t())
        out[f"r.{name}.b"] = to_mx(m.bias.detach().float())

    def conv(name: str, m: Any) -> None:  # noqa: ANN401
        w = m.weight.detach().float()  # [C_out, 3 (i), 3 (j), 3 (z), C_in]
        o, c = w.shape[0], w.shape[-1]
        out[f"r.{name}.w"] = to_mx(w.reshape(o, 27, c).permute(1, 2, 0).contiguous())  # [27, C_in, C_out]
        out[f"r.{name}.b"] = to_mx(m.bias.detach().float())

    def block(name: str, stage: Any) -> None:  # noqa: ANN401
        for j, blk in enumerate(stage.children()):
            out[f"r.{name}.{j}.ln_w"] = to_mx(blk.norm1.weight.detach().float())
            out[f"r.{name}.{j}.ln_b"] = to_mx(blk.norm1.bias.detach().float())
            conv(f"{name}.{j}.c1", blk.conv1)
            conv(f"{name}.{j}.c2", blk.conv2)

    lin("input_proj", net.input_proj)
    lin("encoder_fuse", net.encoder_fuse)
    lin("fuse0", net.fuse_proj[0])
    lin("fuse1", net.fuse_proj[2])
    for i, s in enumerate(net.down_stages):
        block(f"down{i}", s)
    for i, m in enumerate(net.downsample_blocks):
        lin(f"downsample{i}", m.get_submodule("linear"))
    block("bottleneck", net.bottleneck_stage)
    for i, m in enumerate(net.upsample_blocks):
        lin(f"upsample{i}", m.get_submodule("linear"))
    for i, s in enumerate(net.up_stages):
        block(f"up{i}", s)
    lin("out_proj", net.out_proj)
    return out


def prepare(net: MoGeNet, folded: dict[str, nn.Module]) -> tuple[dict[str, mx.array], dict[str, Any]]:
    """Every array of the port by name and its configuration (the ViT's heads, the read-out blocks, the head names)."""
    p, f = trunk_arrays(net, folded)
    arrays = {f"p.{k}": v for k, v in p.items()} | {f"f.{k}": v for k, v in f.items()}
    if net.refiner is not None:
        arrays |= refiner_arrays(net.refiner)
    config = {
        "heads": int(net.encoder.backbone.blocks[0].attn.num_heads),
        "layers": [i + 1 for i in net.encoder.layers],
        "names": list(folded),
    }
    return arrays, config
