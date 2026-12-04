"""TripoSR runners: one object image -> triplane NeRF (upstream `TSR.forward`) -> marching-cubes mesh (`extract_mesh`).

Upstream inference re-implemented: the image resized to 512 x 512 (bilinear, antialiased, as `ImagePreprocessor`),
ImageNet-normalised, encoded by DINO ViT-B/16 (position table interpolated with transformers 4.35's `scale_factor`
rule, the version upstream pins: 1025 tokens); learned triplane tokens `[3 x 32 x 32, 1024]` cross-attend to them in
16 transformer blocks (GroupNorm + `proj_in`, self-attention, cross-attention, GEGLU, `proj_out` + residual); a 2 x 2
transposed convolution gives the triplane `[3, 40, 64, 64]`. The NeRF decoder (concatenated bilinear plane samples ->
10-layer SiLU MLP) is queried on a `resolution`^3 grid in `[-0.87, 0.87]^3`; the mesh is the `exp(density - 1) =
threshold` iso-surface (`fastforks.stereo.geometry.marching_cubes`, plain torch, instead of torchmcubes), coloured by
the decoder's sigmoid colour at the vertices.

The grid query is exact but factorised: on a regular grid the XY / XZ / YZ plane samples are shared along the third
axis, so the first decoder layer is split per plane and evaluated once per plane on `resolution`^2 points; the
remaining layers run on x-slabs of the grid in the model dtype, the last only for the density row.

`portable`: plain PyTorch, float32 or float16 (SDPA attention; the decoder's first layer and the density in float32).
`kernels`: fp16, portable's network; the grid decoder after the per-plane first layer as one fused tensor-core kernel
(`kernels.triposr_ops`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.checkpoint import load_strict
from fastforks._core.patch import override
from fastforks.kernels import dpt_fused, fastbb, triposr_ops, vit_gemm
from fastforks.multiview._runner import Forward, Runner
from fastforks.stereo.geometry.mesh import marching_cubes

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.multiview._runner import Context

RADIUS = 0.87  # fixed: upstream renderer radius (trained), the object fits in [-RADIUS, RADIUS]^3
_SIZE = 512  # fixed: cond_image_size of the released config
_PATCH = 16  # fixed: ViT patch size of the released config
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)
_POINTS = 1 << 20  # fixed: grid points per decoder slab (same speed as 2^21, 0.6 GB less peak at R 256)


@dataclass(frozen=True)
class Params:
    """Variant `params` and options.

    Attributes:
        resolution: Marching-cubes grid samples per axis (upstream `--mc-resolution`).
        threshold: Iso-level of the activated density (upstream `extract_mesh(threshold=25.0)`).
    """

    resolution: int = 256
    threshold: float = 25.0


def _linear(i: int, o: int, *, bias: bool = True) -> nn.Linear:
    return nn.Linear(i, o, bias=bias)


def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int) -> torch.Tensor:
    b, n, c = q.shape
    if _FLASH and q.dtype == torch.float16 and q.shape == k.shape and c == heads * 64 and n >= _FLASH_MIN:  # noqa: PLR2004
        return _FLASH[0](*(t.reshape(b, n, heads, 64) for t in (q, k, v)), 0.125).reshape(b, n, c)
    q, k, v = (t.reshape(b, -1, heads, c // heads).transpose(1, 2) for t in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)


class _Holder(nn.Module):
    """A named container (upstream module paths, so the checkpoint loads by name)."""

    def __init__(self, **children: nn.Module) -> None:
        super().__init__()
        for name, child in children.items():
            self.add_module(name, child)

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401 - the children and parameters are named by the checkpoint
        return super().__getattr__(name)


class _ViTLayer(nn.Module):
    """transformers `ViTLayer` (pre-norm, eps 1e-12, exact GELU)."""

    def __init__(self, dim: int = 768, heads: int = 12) -> None:
        super().__init__()
        self.heads = heads
        self.attention = _Holder(
            attention=_Holder(query=_linear(dim, dim), key=_linear(dim, dim), value=_linear(dim, dim)),
            output=_Holder(dense=_linear(dim, dim)),
        )
        self.intermediate = _Holder(dense=_linear(dim, 4 * dim))
        self.output = _Holder(dense=_linear(4 * dim, dim))
        self.layernorm_before = nn.LayerNorm(dim, eps=1e-12)
        self.layernorm_after = nn.LayerNorm(dim, eps=1e-12)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.attention.attention
        h = self.layernorm_before(x)
        x = x + self.attention.output.dense(_attend(a.query(h), a.key(h), a.value(h), self.heads))
        return x + self.output.dense(F.gelu(self.intermediate.dense(self.layernorm_after(x))))


class _ViT(nn.Module):
    """DINO ViT-B/16 (`ViTModel`, `last_hidden_state`; the unused pooler is not built)."""

    def __init__(self, dim: int = 768, depth: int = 12) -> None:
        super().__init__()
        self.embeddings = _Holder(patch_embeddings=_Holder(projection=nn.Conv2d(3, dim, _PATCH, _PATCH)))
        self.embeddings.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.embeddings.position_embeddings = nn.Parameter(torch.zeros(1, 197, dim))
        self.encoder = _Holder(layer=nn.ModuleList(_ViTLayer(dim) for _ in range(depth)))
        self.layernorm = nn.LayerNorm(dim, eps=1e-12)

    def _positions(self, h: int, w: int) -> torch.Tensor:
        """As transformers 4.35 `interpolate_pos_encoding`: bicubic, `scale_factor = (h + 0.1) / 14`, not `size=`."""
        pos = self.embeddings.position_embeddings
        n = round(math.sqrt(pos.shape[1] - 1))
        if h == w == n:
            return pos
        grid = pos[:, 1:].reshape(1, n, n, -1).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, scale_factor=((h + 0.1) / n, (w + 0.1) / n), mode="bicubic", align_corners=False)
        return torch.cat([pos[:, :1], grid.flatten(2).transpose(1, 2)], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embeddings.patch_embeddings.projection(x)
        h, w = x.shape[-2:]
        x = torch.cat([self.embeddings.cls_token.expand(x.shape[0], -1, -1), x.flatten(2).transpose(1, 2)], dim=1)
        x = x + self._positions(h, w)
        for layer in self.encoder.layer:
            x = layer(x)
        return self.layernorm(x)


class _Attention(nn.Module):
    """Upstream `Attention` (diffusers-style: q / k / v without bias, `to_out.0` with bias)."""

    def __init__(self, dim: int, context: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.to_q = _linear(dim, dim, bias=False)
        self.to_k = _linear(context, dim, bias=False)
        self.to_v = _linear(context, dim, bias=False)
        self.to_out = nn.ModuleList([_linear(dim, dim)])

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        c = x if context is None else context
        return self.to_out[0](_attend(self.to_q(x), self.to_k(c), self.to_v(c), self.heads))


class _Block(nn.Module):
    """Upstream `BasicTransformerBlock`: self-attention, cross-attention to the image tokens, GEGLU feed-forward."""

    def __init__(self, dim: int, context: int, heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn1 = _Attention(dim, dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.attn2 = _Attention(dim, context, heads)
        self.norm3 = nn.LayerNorm(dim)
        self.ff = _Holder(
            net=nn.ModuleList([_Holder(proj=_linear(dim, 8 * dim)), nn.Identity(), _linear(4 * dim, dim)])
        )

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        x = x + self.attn1(self.norm1(x))
        x = x + self.attn2(self.norm2(x), context)
        h, gate = self.ff.net[0].proj(self.norm3(x)).chunk(2, dim=-1)
        return x + self.ff.net[2](h * F.gelu(gate))


class _Backbone(nn.Module):
    """Upstream `Transformer1D` on `[B, C, N]` tokens."""

    def __init__(self, dim: int = 1024, context: int = 768, heads: int = 16, depth: int = 16) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(32, dim, eps=1e-6)
        self.proj_in = _linear(dim, dim)
        self.transformer_blocks = nn.ModuleList(_Block(dim, context, heads) for _ in range(depth))
        self.proj_out = _linear(dim, dim)

    def forward(self, tokens: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        x = self.proj_in(self.norm(tokens).transpose(1, 2))
        for block in self.transformer_blocks:
            x = block(x, context)
        return self.proj_out(x).transpose(1, 2) + tokens


class TripoSRNet(nn.Module):
    """Upstream `TSR` (eval): `[B, 3, 512, 512]` RGB in `[0, 1]` -> triplanes `[B, 3, 40, 64, 64]`; and the decoder."""

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self) -> None:
        """Build the network (the released config)."""
        super().__init__()
        self.image_tokenizer = _Holder(model=_ViT())
        self.tokenizer = _Holder()
        self.tokenizer.embeddings = nn.Parameter(torch.zeros(3, 1024, 32, 32))
        self.backbone = _Backbone()
        self.post_processor = _Holder(upsample=nn.ConvTranspose2d(1024, 40, 2, 2))
        layers: list[nn.Module] = [_linear(120, 64), nn.SiLU()]
        for _ in range(8):
            layers += [_linear(64, 64), nn.SiLU()]
        self.decoder = _Holder(layers=nn.Sequential(*layers, _linear(64, 4)))
        self.register_buffer("mean", torch.tensor(_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Triplanes of `[B, 3, 512, 512]` images."""
        context = self.image_tokenizer.model((image - self.mean) / self.std)
        b, (_, c, h, w) = image.shape[0], self.tokenizer.embeddings.shape
        tokens = self.tokenizer.embeddings.permute(1, 0, 2, 3).reshape(1, c, 3 * h * w).expand(b, -1, -1)
        tokens = self.backbone(tokens, context)  # [B, C, 3 * h * w]
        planes = tokens.reshape(b, c, 3, h, w).transpose(1, 2).reshape(b * 3, c, h, w)
        up = self.post_processor.upsample(planes)
        return up.reshape(b, 3, *up.shape[1:])


def _grid_coords(res: int, device: torch.device) -> torch.Tensor:
    """Grid-sample coordinates of the grid samples along one axis: upstream's two `scale_tensor` steps, float32."""
    t = torch.linspace(0, 1, res, device=device) * (2 * RADIUS) + (-RADIUS)
    return (t + RADIUS) / (2 * RADIUS) * 2 + (-1)


def query(decoder: nn.Sequential, planes: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Upstream `query_triplane` at `[N, 3]` points in `[-RADIUS, RADIUS]`: raw decoder output `[N, 4]` (float32)."""
    x = (points.float() + RADIUS) / (2 * RADIUS) * 2 + (-1)
    uv = torch.stack([x[:, [0, 1]], x[:, [0, 2]], x[:, [1, 2]]])[:, None]  # [3, 1, N, 2]
    f = F.grid_sample(planes.float(), uv, mode="bilinear", align_corners=False)  # [3, 40, 1, N]
    f = f[:, :, 0].permute(2, 0, 1).reshape(points.shape[0], -1)
    for m in decoder:  # float32 whatever the module dtype
        f = F.linear(f, m.weight.float(), m.bias.float()) if isinstance(m, nn.Linear) else m(f)
    return f


def linears(decoder: nn.Sequential) -> tuple[nn.Linear, list[nn.Linear], nn.Linear]:
    """The decoder's first, hidden and last linear layers."""
    layers = [m for m in decoder if isinstance(m, nn.Linear)]
    return layers[0], layers[1:-1], layers[-1]


def plane_maps(
    decoder: nn.Sequential, planes: torch.Tensor, res: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The first decoder layer per plane on the `res`^2 grid: XY (with the bias), XZ, YZ maps `[res, res, 64]` fp32.

    Exact factorisation of upstream's per-point query: the grid's XY / XZ / YZ plane samples are shared along the third
    axis, so `layers[0](concat(fxy, fxz, fyz)) = Axy + Bxz + Cyz + bias` at grid point `(i, j, k)` is
    `xy[i, j] + xz[i, k] + yz[j, k]`.
    """
    first = linears(decoder)[0]
    u = _grid_coords(res, planes.device)
    uv = torch.stack(torch.meshgrid(u, u, indexing="ij"), dim=-1)  # [res, res, 2]: (w, h) = (first, second axis)
    f = F.grid_sample(planes.float(), uv.expand(3, -1, -1, -1), mode="bilinear", align_corners=False)  # [3, 40, r, r]
    w = first.weight.float().reshape(-1, 3, f.shape[1])  # [64, 3, 40]
    maps = torch.einsum("pcij,opc->pijo", f, w)  # [3, r, r, 64]: (x, y), (x, z), (y, z)
    return maps[0] + first.bias.float(), maps[1], maps[2]


def density_grid(decoder: nn.Sequential, planes: torch.Tensor, res: int) -> torch.Tensor:
    """Activated density `exp(raw - 1)` on the `res`^3 grid of upstream `extract_mesh` (axes x, y, z), float32.

    The first layer per plane (`plane_maps`); the remaining layers on x-slabs of the grid in the model dtype.
    """
    _, hidden, last = linears(decoder)
    xy, xz, yz = plane_maps(decoder, planes, res)
    dtype = hidden[0].weight.dtype
    w_last, b_last = last.weight[:1].float(), last.bias[:1].float()
    out = torch.empty(res, res, res, device=planes.device)
    step = max(1, _POINTS // (res * res))
    for i in range(0, res, step):
        s = slice(i, min(res, i + step))
        h = (xy[s, :, None] + xz[s, None] + yz[None]).to(dtype)  # [s, r, r, 64]
        F.silu(h, inplace=True)
        for layer in hidden:
            h = F.silu(F.linear(h, layer.weight, layer.bias), inplace=True)
        out[s] = torch.exp(F.linear(h.float(), w_last, b_last)[..., 0].clamp(max=80.0) - 1.0)  # finite
    return out


def extract_mesh(
    decoder: nn.Sequential,
    planes: torch.Tensor,
    resolution: int,
    threshold: float,
    density_fn: Callable[[nn.Sequential, torch.Tensor, int], torch.Tensor] = density_grid,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Upstream `extract_mesh` of one triplane `[3, 40, 64, 64]` (`density_fn`: the `density_grid` implementation).

    Returns vertices `[N, 3]` float32 in the object frame, faces `[F, 3]` int64 and vertex colours `[N, 3]` uint8.
    """
    density = density_fn(decoder, planes, resolution)
    step = 2 * RADIUS / (resolution - 1)
    mesh = marching_cubes(density, threshold, spacing=(step,) * 3, origin=(-RADIUS,) * 3)
    del density
    rgb = torch.sigmoid(query(decoder, planes, mesh.vertices)[:, 1:4]) if len(mesh.vertices) else mesh.vertices
    return mesh.vertices, mesh.faces, (rgb * 255).round().to(torch.uint8)


class Portable(Runner):
    """Plain PyTorch, float32 or float16 (SDPA attention)."""

    Params = Params
    dtypes = ("float32", "float16")
    min_views = 1
    max_views = 1

    def __init__(self, ctx: Context) -> None:
        """Build the network and load the checkpoint strictly (the ViT pooler is unused)."""
        super().__init__(ctx)
        self.dtype = getattr(torch, ctx.dtype)
        net = TripoSRNet()
        state = ctx.state_dict()
        load_strict(net, state, f"{ctx.variant.ref} checkpoint", unused=("image_tokenizer.model.pooler.",))
        self.net = net.eval().to(ctx.device, self.dtype)

    def triplane(self, images: torch.Tensor) -> torch.Tensor:
        """`[B, 3, H, W]` RGB in `[0, 1]` -> triplanes `[B, 3, 40, 64, 64]` float32."""
        x = F.interpolate(images, (_SIZE, _SIZE), mode="bilinear", align_corners=False, antialias=True)
        return self.net(x.to(self.dtype)).float()

    def density(self, decoder: nn.Sequential, planes: torch.Tensor, res: int) -> torch.Tensor:
        """`density_grid` of one triplane `[3, 40, 64, 64]` on the `res`^3 grid."""
        return density_grid(decoder, planes, res)

    def __call__(
        self,
        images: torch.Tensor,
        intrinsics: torch.Tensor | None,  # noqa: ARG002 - unused
        cam_to_world: torch.Tensor | None,  # noqa: ARG002
        depth_range: torch.Tensor | None,  # noqa: ARG002
    ) -> dict[str, torch.Tensor]:
        """Triplane `[1, 3, 40, 64, 64]` and the coloured mesh (`mesh/*`) of one `[1, 3, H, W]` image."""
        p = self.ctx.params
        planes = self.triplane(images)
        decoder = self.net.decoder.layers
        vertices, faces, colors = extract_mesh(decoder, planes[0], p.resolution, p.threshold, self.density)
        return {"triplane": planes, "mesh/vertices": vertices, "mesh/faces": faces, "mesh/colors": colors}

    def module(self) -> torch.nn.Module:
        """The network with its pre-processing: images `[1, 3, H, W]` in `[0, 1]` -> `{"triplane"}`.

        The mesh extraction (`extract_mesh`) stays outside.
        """
        return Forward(self.net, lambda _net, images, *_: {"triplane": self.triplane(images)})


_FUSED: list = []
_FLASH: list = []  # the kernels runner's `fastbb.Flash64` (self-attention, head dim 64)
_FLASH_MIN = 512  # fixed: shorter sequences stay on SDPA


def _linear_fused(m: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    return _FUSED[0].gemm(x.contiguous(), m.weight, m.bias)


def _residual(m: nn.Linear, x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
    """`res + m(x)`, the residual in the GEMM epilogue."""
    return _FUSED[0].gemm(x.contiguous(), m.weight, m.bias, res=res)


def _attention_core(a: _Attention, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
    return _attend(a.to_q(x), a.to_k(context), a.to_v(context), a.heads)


def _block_fused(m: _Block, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
    """`_Block.forward` with the residuals and the GEGLU in GEMM epilogues (`geglu_rows_` order of `ff.net[0]`)."""
    h = m.norm1(x)
    x = _residual(m.attn1.to_out[0], _attention_core(m.attn1, h, h), x)
    x = _residual(m.attn2.to_out[0], _attention_core(m.attn2, m.norm2(x), context), x)
    p = m.ff.net[0].proj
    return _residual(m.ff.net[2], _FUSED[1].gemm(m.norm3(x), p.weight, p.bias, geglu=True), x)


def _vit_layer_fused(m: _ViTLayer, x: torch.Tensor) -> torch.Tensor:
    """`_ViTLayer.forward` with the residuals and the exact GELU in GEMM epilogues."""
    a, i = m.attention.attention, m.intermediate.dense
    h = m.layernorm_before(x)
    x = _residual(m.attention.output.dense, _attend(a.query(h), a.key(h), a.value(h), m.heads), x)
    return _residual(m.output.dense, _FUSED[1].gemm(m.layernorm_after(x), i.weight, i.bias, gelu=True), x)


def geglu_rows_(proj: nn.Linear) -> None:
    """GEGLU's `[h; gate]` projection rows in place, in the `vit_gemm` epilogue's `[gate; up]` `swiglu_rows` order."""
    for name in ("weight", "bias"):
        t = getattr(proj, name)
        half = t.shape[0] // 2
        setattr(proj, name, nn.Parameter(vit_gemm.swiglu_rows(torch.cat([t[half:], t[:half]])), requires_grad=False))


def fuse_epilogues(net: TripoSRNet) -> None:
    """Route the ViT layers and the backbone blocks through the epilogue-fused forwards (`_FUSED` loaded)."""
    for layer in net.image_tokenizer.model.encoder.layer:
        override(layer, _vit_layer_fused)
    for blk in net.backbone.transformer_blocks:
        geglu_rows_(blk.ff.net[0].proj)
        override(blk, _block_fused)


class Kernels(Portable):
    """fp16: portable's triplane network on fused GEMMs (`dpt_fused`, `vit_gemm`: the residuals, the ViT's GELU and
    the blocks' GEGLU in the GEMM epilogues); the grid decoder as one fused kernel (`kernels.triposr_ops.grid_mlp`).

    The per-plane first layer stays `plane_maps` (fp32); the SiLU, the eight 64 x 64 hidden layers and the density
    row of every grid point run in registers on the tensor cores instead of eight memory-bound GEMM + SiLU passes over
    `resolution`^3 x 64 activations, with the portable fp16 roundings (accumulation order aside).
    """

    def __init__(self, ctx: Context) -> None:
        """Portable's fp16 network, the kernel library and the hidden weights in the kernel's fragment order."""
        super().__init__(ctx)
        self.ops = triposr_ops.load(ctx.device)
        _FUSED[:] = [dpt_fused.load(ctx.device), vit_gemm.load(ctx.device)]
        fastbb.load(ctx.device)
        _FLASH[:] = [fastbb.Flash64("hh")]
        for m in (*self.net.image_tokenizer.modules(), *self.net.backbone.modules()):
            if isinstance(m, nn.Linear) and m.in_features % 8 == 0 and m.out_features % 8 == 0:
                override(m, _linear_fused)
        fuse_epilogues(self.net)
        _, hidden, last = linears(self.net.decoder.layers)
        self.frag, self.bias = triposr_ops.fragments(hidden)
        self.w_last = last.weight[0].float().contiguous()
        self.b_last = last.bias[:1].float().contiguous()

    def density(self, decoder: nn.Sequential, planes: torch.Tensor, res: int) -> torch.Tensor:
        """`density_grid` by the fused kernel."""
        xy, xz, yz = plane_maps(decoder, planes, res)
        return triposr_ops.grid_mlp(self.ops, xy, xz, yz, self.frag, self.bias, self.w_last, self.b_last)

    def module(self) -> torch.nn.Module:
        """No exportable module: the kernels are not PyTorch operations.

        Raises:
            NotImplementedError: Always (export `mode="portable"`).
        """
        msg = f"{type(self).__name__} has no exportable module"
        raise NotImplementedError(msg)


class MlxPortable(Runner):
    """Apple MLX: network, grid query and vertex colours hand-written (`mlx_net`); marching cubes in torch."""

    Params = Params
    dtypes = ("float32", "float16")
    min_views = 1
    max_views = 1
    module = Runner.module  # the MLX network is not exportable

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from . import mlx_net  # noqa: PLC0415 - imports mlx

        self.mlx = mlx_net.Engine(ctx)

    def __call__(
        self,
        images: torch.Tensor,
        intrinsics: torch.Tensor | None,  # noqa: ARG002 - unused
        cam_to_world: torch.Tensor | None,  # noqa: ARG002
        depth_range: torch.Tensor | None,  # noqa: ARG002
    ) -> dict[str, torch.Tensor]:
        """Triplane `[1, 3, 40, 64, 64]` and the coloured mesh (`mesh/*`) of one `[1, 3, H, W]` image."""
        from fastforks._core.mlx import to_torch  # noqa: PLC0415 - imports mlx

        p = self.ctx.params
        x = F.interpolate(images.float(), (_SIZE, _SIZE), mode="bilinear", align_corners=False, antialias=True)
        planes = self.mlx.triplane(x)
        vertices, faces, colors = self.mlx.mesh(planes, p.resolution, p.threshold)
        return {
            "triplane": to_torch(planes)[None],
            "mesh/vertices": vertices,
            "mesh/faces": faces,
            "mesh/colors": colors,
        }


RUNNERS = {"portable": Portable, "kernels": Kernels, "portable_mlx": MlxPortable}


def __getattr__(name: str) -> object:
    """`GRAPH_RUNNERS` (FASTFORKS_MLX_GRAPH=1, tools/mlx_core_ab.py): the exported-graph port the hand net replaced."""
    if name != "GRAPH_RUNNERS":
        raise AttributeError(name)
    from fastforks.shared import mlx_wrap  # noqa: PLC0415 - imports torch

    class _Graph(Portable):
        """The triplane network as one translated graph; the grid query and the mesh stay torch (CPU)."""

        def _net(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

        def triplane(self, images: torch.Tensor) -> torch.Tensor:
            x = F.interpolate(images, (_SIZE, _SIZE), mode="bilinear", align_corners=False, antialias=True)
            return self._net(x.to(self.dtype)).float()

    return {"portable_mlx": mlx_wrap.port(_Graph, attrs=(), methods=("_net",))}
