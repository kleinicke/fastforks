"""Fused convex upsampling of a two-channel optical flow field; FlowFormer's broad attention in one pass."""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library, linear

SIGNATURES = {
    "convex": "pppiiil",
    "broad_attn_h8i4d4": "ppppi",
    "gru_gate": "ppppplii",
    "gru_blend": "pppppplii",
    "bn_leaky_cl": "ppplif",
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def convex(flow: torch.Tensor, mask: torch.Tensor, upsample_factor: int = 8) -> torch.Tensor:
    """Softmax the nine neighbours and interpolate a batch of FP32 flow fields."""
    b, c, h, w = flow.shape
    k = upsample_factor
    if c != 2 or k not in (4, 8, 16) or mask.shape != (b, 9 * k * k, h, w) or flow.dtype != torch.float32:  # noqa: PLR2004 - two flow components
        msg = "Expected a two-channel FP32 flow field and its 4x, 8x or 16x convex mask"
        raise ValueError(msg)
    out = flow.new_empty((b, c, h * k, w * k))
    count = b * h * w * k * k
    load(flow.device).launch(
        "convex", *linear(count), flow.contiguous(), mask.float().contiguous(), out, h, w, k, count
    )
    return out


BROAD_MAX_J = 512  # flow.cu BA_MAX_J: the patches of a map held in shared memory


def broad_attention(qs: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor | None:
    """FlowFormer Small's broad attention `[N, 4, 32]` over each map's keys and values `k`, `v` (fp16 `[N, J, 32]`).

    `qs`: the scaled queries, fp32 `[32, 4]` (fp16 values), row `h 4 + i` token i's head-h query.

    None where the kernel does not apply (another geometry, a build without it).
    """
    n, j, c = k.shape
    if not (
        k.is_cuda
        and k.dtype == v.dtype == torch.float16
        and v.shape == k.shape
        and c == 32  # noqa: PLR2004 - 8 heads of 4 channels
        and 0 < j <= BROAD_MAX_J
        and k.is_contiguous()
        and v.is_contiguous()
        and qs.shape == (32, 4)
        and qs.dtype == torch.float32
        and qs.is_contiguous()
    ):
        return None
    library = load(k.device)
    if "broad_attn_h8i4d4" not in library.symbols:
        return None
    out = k.new_empty((n, 4, 32))
    library.launch("broad_attn_h8i4d4", (n, 1, 1), (256, 1, 1), k, v, qs, out, j)
    return out


def _channels_last(t: torch.Tensor, dtype: torch.dtype) -> bool:
    return t.is_cuda and t.dtype == dtype and t.dim() == 4 and t.is_contiguous(memory_format=torch.channels_last)  # noqa: PLR2004 - NCHW


def gru_state(gate: torch.Tensor, bias: torch.Tensor | None, h: torch.Tensor, hx: torch.Tensor) -> torch.Tensor | None:
    """A float32-state GRU's gates (channels last): `z = sigmoid(gate[:, :hd])` returned, `fp16(r h)` into `hx[:, :hd]`.

    `gate` fp16 `[B, 2 hd, H, W]` (its conv's fp16 `bias` not yet added, or None), `h` fp32 `[B, hd, H, W]`, `hx` the
    fp16 `[h | x]` buffer. None where the kernel does not apply (other layouts, a build without it).
    """
    b, hd, height, width = h.shape
    if not (
        _channels_last(gate, torch.float16)
        and _channels_last(h, torch.float32)
        and _channels_last(hx, torch.float16)
        and gate.shape == (b, 2 * hd, height, width)
        and hx.shape[0] == b
        and hx.shape[2:] == h.shape[2:]
        and (bias is None or (bias.dtype == torch.float16 and bias.shape == (2 * hd,) and bias.is_contiguous()))
    ):
        return None
    library = load(h.device)
    if "gru_gate" not in library.symbols:
        return None
    z = torch.empty_like(h)
    count = h.numel()
    library.launch("gru_gate", *linear(count), gate, bias if bias is not None else 0, h, hx, z, count, hd, hx.shape[1])
    return z


def gru_blend(
    candidate: torch.Tensor, bias: torch.Tensor | None, z: torch.Tensor, h: torch.Tensor, hx: torch.Tensor | None
) -> torch.Tensor:
    """`lerp(h, tanh(candidate + bias), z)` in float32 (after `gru_state`), also cast into `hx[:, :hd]` when given."""
    if (
        not _channels_last(candidate, torch.float16)
        or candidate.shape != h.shape
        or (
            bias is not None
            and (bias.dtype != torch.float16 or bias.shape != (h.shape[1],) or not bias.is_contiguous())
        )
    ):
        msg = "Expected the fp16 channels-last candidate of the GRU state"
        raise ValueError(msg)
    out = torch.empty_like(h)
    count = h.numel()
    load(h.device).launch(
        "gru_blend",
        *linear(count),
        candidate,
        bias if bias is not None else 0,
        z,
        h,
        out,
        hx if hx is not None else 0,
        count,
        h.shape[1],
        hx.shape[1] if hx is not None else 0,
    )
    return out


def bn_leaky_(x: torch.Tensor, norm: torch.nn.BatchNorm2d, slope: float) -> torch.Tensor | None:
    """`leaky_relu(norm(x), slope)` in place for an inference BatchNorm over a channels-last fp16 map.

    None where the kernel does not apply (older builds, other layouts, training-mode norms).
    """
    c = x.shape[1] if x.dim() == 4 else 0  # noqa: PLR2004 - NCHW
    if not (
        c
        and x.is_cuda
        and x.dtype == torch.float16
        and x.is_contiguous(memory_format=torch.channels_last)
        and c % 8 == 0
        and x.data_ptr() % 16 == 0
        and not norm.training
        and norm.running_mean is not None
        and norm.running_var is not None
        and norm.weight is not None
        and norm.bias is not None
    ):
        return None
    library = load(x.device)
    if "bn_leaky_cl" not in library.symbols:
        return None
    folded = norm.__dict__.get("_folded")
    if folded is None:
        scale = (norm.weight.float() / torch.sqrt(norm.running_var.float() + norm.eps)).contiguous()
        folded = norm.__dict__["_folded"] = (
            scale,
            (norm.bias.float() - norm.running_mean.float() * scale).contiguous(),
        )
    library.launch("bn_leaky_cl", *linear(x.numel() // 8), x, *folded, x.numel() // 8, c, slope)
    return x
