"""TripoSR fp16 kernels: the NeRF decoder MLP on the regular marching-cubes grid, fused into one kernel.

`grid_mlp` takes the per-plane first-layer maps of `density_grid` and runs the SiLU, the 64 x 64 hidden layers and the
density row of every grid point in registers (tensor-core mma), with the roundings of the portable fp16 path. On GeForce
cards `grid_mlp16` sums every two tensor-core steps in fp16.
"""

from pathlib import Path

import torch
from torch import nn

from fastforks._core.kernels import CubinModule, cubin_library, half_rate_fp32_acc, shared_memory

SIGNATURES = dict.fromkeys(("grid_mlp",) if torch.version.hip else ("grid_mlp", "grid_mlp16"), "ppppppppiil")
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)

WIDTH = 64
_THREADS = 512 if torch.version.hip else 256  # fixed: the kernel's launch bound
_POINTS_PER_WARP = 32  # fixed: two m16 tiles per warp
_AMD_LAYERS = 8  # triposr_ops.hip.cu: its own shared memory has the weights of so many


def _smem(layers: int) -> int:
    if torch.version.hip:
        return 0
    return layers * (WIDTH * WIDTH * 2 + WIDTH * 4) + WIDTH * 4


def supported(layers: int, device: torch.device) -> bool:
    """Whether the weights of `layers` hidden layers fit into shared memory (TripoSR's 8: not on Turing)."""
    if torch.version.hip:
        return layers <= _AMD_LAYERS
    return _smem(layers) <= shared_memory(device)


def fragments(hidden: list[nn.Linear]) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp16 hidden weights in the kernel's mma B-fragment order and their biases (fp32), for `grid_mlp`.

    `W [L, n, k]` with `n = 8 nt + g`, `k = 16 kt + 8 hi + 2 t + pair` becomes `[L, kt, nt, g, t, hi, pair]`: lane
    `4 g + t` of warp-wide 8-byte loads reads its two B registers of tile `(kt, nt)` without bank conflicts. On AMD GPUs
    it stays `W`.
    """
    w = torch.stack([m.weight.detach() for m in hidden]).half()
    if w.shape[1:] != (WIDTH, WIDTH):
        msg = f"grid_mlp needs {WIDTH} x {WIDTH} hidden layers, not {tuple(w.shape[1:])}"
        raise ValueError(msg)
    frag = (
        w if torch.version.hip else w.reshape(len(hidden), 8, 8, 4, 2, 4, 2).permute(0, 3, 1, 2, 5, 4, 6).contiguous()
    )
    bias = torch.stack([m.bias.detach() for m in hidden]).half().float().contiguous()
    return frag, bias


def grid_mlp(  # noqa: PLR0913, PLR0917 - the kernel's arguments
    lib: CubinModule,
    xy: torch.Tensor,
    xz: torch.Tensor,
    yz: torch.Tensor,
    frag: torch.Tensor,
    bias: torch.Tensor,
    w_last: torch.Tensor,
    b_last: torch.Tensor,
) -> torch.Tensor:
    """Activated density `[r, r, r]` float32 from the fp32 first-layer maps `[r, r, 64]` (`xy` with the bias).

    Point `(i, j, k)` starts from `fp16(xy[i, j] + xz[i, k] + yz[j, k])`; `frag` / `bias` from `fragments`, `w_last`
    `[64]` and `b_last` `[1]` the fp32 density row.
    """
    r = xy.shape[0]
    for name, m in (("xy", xy), ("xz", xz), ("yz", yz)):
        if m.shape != (r, r, WIDTH) or m.dtype != torch.float32 or not m.is_contiguous():
            msg = f"grid_mlp: {name} must be a contiguous float32 [{r}, {r}, {WIDTH}] map, not {tuple(m.shape)}"
            raise ValueError(msg)
    layers = frag.shape[0]
    out = torch.empty(r, r, r, device=xy.device)
    total = r**3
    warps = -(-total // _POINTS_PER_WARP)
    sms = torch.cuda.get_device_properties(xy.device).multi_processor_count
    blocks = min(-(-warps // (_THREADS // 32)), sms * 4)
    lib.launch(
        "grid_mlp16" if not torch.version.hip and half_rate_fp32_acc(xy.device) else "grid_mlp",
        (blocks, 1, 1),
        (_THREADS, 1, 1),
        xy,
        xz,
        yz,
        frag,
        bias,
        w_last,
        b_last,
        out,
        r,
        layers,
        total,
        smem=_smem(layers),
    )
    return out
