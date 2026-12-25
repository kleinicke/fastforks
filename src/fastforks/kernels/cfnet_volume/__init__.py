"""Fused CUDA cost volumes for CFNet, GwcNet, Cas-GwcNet and PSMNet."""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library, linear

SIGNATURES = dict.fromkeys(("coarse_half", "coarse_float", "refinement"), "ppppppiiiiiiil")
SIGNATURES["cascade_groups8"] = "ppppppiiiiiilllllfff"
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def volume(  # noqa: PLR0913 - planes, geometry, samples and the channel alignment
    features: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor],
    groups: int,
    depth: int,
    dtype: torch.dtype,
    samples: torch.Tensor | None = None,
    *,
    align: int = 1,
) -> torch.Tensor:
    """Form one channels-last volume from four fp16 feature planes; samples are optional for uniform disparities.

    The feature tuple contains the left and right correlation features (4 or 8 channels per group) or two `None` values,
    followed by the left and right concatenation features. `align`: zero channels appended up to a multiple of it (the
    fused conv takes multiples of 8).
    """
    name = {torch.float16: "coarse_half", torch.float32: "coarse_float"}.get(dtype)
    if name is None:
        msg = "Cost volumes require a float16 or float32 output"
        raise ValueError(msg)
    gl, gr, cl, cr = features
    b, cc, h, w = cl.shape
    width = gl.shape[1] // groups if groups and gl is not None else 8
    g = (b, width * groups, h, w) if groups else None
    if cr.shape != cl.shape or [None if x is None else x.shape for x in (gl, gr)] != [g, g] or width not in {4, 8}:
        msg = "Cost volumes need feature planes of one size and 4 or 8 channels per correlation group"
        raise ValueError(msg)
    if any(t is not None and (t.dtype != torch.float16 or t.device != cl.device) for t in features):
        msg = "Cost volumes require fp16 feature planes on a common device"
        raise ValueError(msg)
    if samples is not None:
        if (
            samples.shape != (b, depth, h, w)
            or samples.dtype != torch.float32
            or samples.device != cl.device
            or dtype != torch.float16
        ):
            msg = "Refinement expects FP32 [B,D,H,W] disparity samples and an fp16 output"
            raise ValueError(msg)
        name = "refinement"
        samples = samples.contiguous()
    c = -(-(groups + 2 * cc + int(samples is not None)) // align) * align
    out = torch.empty((b, c, depth, h, w), device=cl.device, dtype=dtype, memory_format=torch.channels_last_3d)
    planes = [None if x is None else x.contiguous(memory_format=torch.channels_last) for x in features]
    planes = [x.clone() if x is not None and x.data_ptr() % 16 else x for x in planes]
    total = b * h * w * c  # one thread per pixel and channel
    load(cl.device).launch(name, *linear(total), *planes, samples, out, groups, width, cc, c, depth, h, w, total)
    return out


def cascade(
    features: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor],
    samples: torch.Tensor,
    groups: int,
    scale: float,
) -> torch.Tensor:
    """Sample fractional disparity costs and write the CNN's packed FP16 volume directly.

    The feature tuple contains the left and right correlation features (`8 * groups` channels) or two `None` values,
    followed by the left and right concatenation features. `samples` is broadcastable to `[B, D, H, W]`.

    Raises:
        ValueError: Features or disparity samples do not have the expected CUDA dtype or geometry.
    """
    lg, rg, left, right = features
    b, cc, h, w = left.shape
    cg = 0 if lg is None else lg.shape[1]
    if (
        left.shape != right.shape
        or h <= 1
        or w <= 1
        or min(b, cc) < 1
        or groups < 0
        or any(x is not None and (x.dtype != torch.float16 or x.device != left.device) for x in features)
        or not left.is_cuda
        or samples.dtype != torch.float32
        or samples.device != left.device
    ):
        msg = "Cascade costs require CUDA FP16 feature pairs and FP32 disparity samples on the same device"
        raise ValueError(msg)
    if groups:
        if lg is None or rg is None or cg != 8 * groups or lg.shape != (b, cg, h, w) or rg.shape != lg.shape:
            msg = "Correlation feature pairs must have the same geometry and eight channels per group"
            raise ValueError(msg)
    elif lg is not None or rg is not None:
        msg = "Correlation features require at least one channel group"
        raise ValueError(msg)
    if (
        samples.ndim != 4  # noqa: PLR2004 - BDHW disparity planes
        or samples.shape[0] not in (1, b)
        or samples.shape[1] < 1
        or samples.shape[2] not in (1, h)
        or samples.shape[3] not in (1, w)
    ):
        msg = "Expected nonempty [B or 1,D,H or 1,W or 1] cascade disparity samples"
        raise ValueError(msg)
    d = samples.shape[1]
    samples = samples.expand(b, d, h, w)
    out = torch.empty(
        (b, groups + 2 * cc, d, h, w), device=left.device, dtype=left.dtype, memory_format=torch.channels_last_3d
    )
    planes = [x.contiguous(memory_format=torch.channels_last) if x is not None else None for x in features]
    if any(x is not None and x.data_ptr() % 16 for x in planes[:2]):
        msg = "Correlation features must start on a 16-byte boundary"
        raise ValueError(msg)
    total = b * h * w * out.shape[1]  # one thread per pixel and channel
    load(left.device).launch(
        "cascade_groups8", *linear(total, 256), *planes, samples, out,
        groups, cg, cc, d, h, w, *samples.stride(), total, 2 / (h - 1), 2 / (w - 1), scale
    )  # fmt: skip
    return out
