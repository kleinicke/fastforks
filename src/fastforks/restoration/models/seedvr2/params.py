"""SeedVR2's torch-free pieces: the parameters, the network's constants, the window plans and RoPE tables in NumPy.

`model.py` (the PyTorch runners) and `mlx.py` (the torch-free MLX runner) both read them. The window partition of a
token grid is plain Python; the RoPE tables use the float32 inverse frequencies PyTorch computes (baked in below: its
`pow` differs from NumPy's in the last bit for a few) and float64 `cos` and `sin` rounded to float32 (equal to torch's
to within one float32 ulp).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

LATENT = 16
SPATIAL = 8  # pixels per latent

HEAD_DIM = 128
EPS = 1e-5  # every RMS norm
TIMESTEP = 1000.0  # the one step of SeedVR2: t = T
SINUSOID = 256  # time embedding input width
ROPE_AXIS = 42  # 3B RoPE dims per axis (t, h, w): 126 of the 128 head dims rotate
PIXEL_AXIS = 20  # 7B: `RotaryEmbedding(dim=21, freqs_for="pixel", max_freq=256)`, 10 frequencies per axis: 60 dims
PIXEL_MAX_FREQ = 256
WINDOWS = (4, 3, 3)  # windows per (t, h, w) at 720p (45 x 80 tokens), as configured
WINDOW_AREA = 45 * 80  # token grid of 720p


@dataclass(frozen=True)
class Config:
    """The transformer's shape (`configs_{3b,7b}/main.yaml`)."""

    dim: int
    heads: int
    layers: int
    mm_layers: int  # blocks with separate video / text weights (the rest share them: `.all.`)
    swiglu: bool  # 3B: SwiGLU MLP without biases; 7B: tanh-GELU MLP with biases
    out_norm: bool  # 3B: RMS norm + AdaSingle before `vid_out`
    mm_rope: bool  # 3B: "lang" RoPE on video and text (text positions first); 7B: "pixel" RoPE on video only
    last_vid_only: bool  # 3B: the last block's AdaSingle modulates only the video tokens


CONFIGS = {
    "3b": Config(
        dim=2560, heads=20, layers=32, mm_layers=10, swiglu=True, out_norm=True, mm_rope=True, last_vid_only=True
    ),
    "7b": Config(
        dim=3072, heads=24, layers=36, mm_layers=36, swiglu=False, out_norm=False, mm_rope=False, last_vid_only=False
    ),
}


# --- windows (models/dit_v2/window.py, vendored) -----------------------------------------------------------------


def make_720p_windows(
    size: tuple[int, int, int], num_windows: tuple[int, int, int]
) -> list[tuple[slice, slice, slice]]:
    """`make_720Pwindows_bysize`."""
    t, h, w = size
    resized_nt, resized_nh, resized_nw = num_windows
    scale = math.sqrt(WINDOW_AREA / (h * w))
    resized_h, resized_w = round(h * scale), round(w * scale)
    wh, ww = math.ceil(resized_h / resized_nh), math.ceil(resized_w / resized_nw)
    wt = math.ceil(min(t, 30) / resized_nt)
    nt, nh, nw = math.ceil(t / wt), math.ceil(h / wh), math.ceil(w / ww)
    return [
        (
            slice(it * wt, min((it + 1) * wt, t)),
            slice(ih * wh, min((ih + 1) * wh, h)),
            slice(iw * ww, min((iw + 1) * ww, w)),
        )
        for iw in range(nw)
        if min((iw + 1) * ww, w) > iw * ww
        for ih in range(nh)
        if min((ih + 1) * wh, h) > ih * wh
        for it in range(nt)
        if min((it + 1) * wt, t) > it * wt
    ]


def make_shifted_720p_windows(
    size: tuple[int, int, int], num_windows: tuple[int, int, int]
) -> list[tuple[slice, slice, slice]]:
    """`make_shifted_720Pwindows_bysize`: shifted by half a window along every axis with more than one window."""
    t, h, w = size
    resized_nt, resized_nh, resized_nw = num_windows
    scale = math.sqrt(WINDOW_AREA / (h * w))
    resized_h, resized_w = round(h * scale), round(w * scale)
    wh, ww = math.ceil(resized_h / resized_nh), math.ceil(resized_w / resized_nw)
    wt = math.ceil(min(t, 30) / resized_nt)
    st, sh, sw = (0.5 if wt < t else 0, 0.5 if wh < h else 0, 0.5 if ww < w else 0)
    nt, nh, nw = math.ceil((t - st) / wt), math.ceil((h - sh) / wh), math.ceil((w - sw) / ww)
    nt, nh, nw = (nt + 1 if st > 0 else 1, nh + 1 if sh > 0 else 1, nw + 1 if sw > 0 else 1)
    return [
        (
            slice(max(int((it - st) * wt), 0), min(int((it - st + 1) * wt), t)),
            slice(max(int((ih - sh) * wh), 0), min(int((ih - sh + 1) * wh), h)),
            slice(max(int((iw - sw) * ww), 0), min(int((iw - sw + 1) * ww), w)),
        )
        for iw in range(nw)
        if min(int((iw - sw + 1) * ww), w) > max(int((iw - sw) * ww), 0)
        for ih in range(nh)
        if min(int((ih - sh + 1) * wh), h) > max(int((ih - sh) * wh), 0)
        for it in range(nt)
        if min(int((it - st + 1) * wt), t) > max(int((it - st) * wt), 0)
    ]


# --- the VAE ---------------------------------------------------------------------------------------------------

CHANNELS = (128, 256, 512, 512)
GROUPS = 32
SCALE = 0.9152  # latent scaling factor
TEMPORAL_DOWN = (False, True, True)  # encoder downsamplers 0..2
TEMPORAL_UP = (True, True, False)  # decoder upsamplers 0..2
VAE_EPS = 1e-6  # the VAE's group norms


# float32 `1 / 10000 ** (arange(0, 42, 2) / 42)` as PyTorch computes it
_INV = np.asarray(
    (1.0, 0.6449466943740845, 0.41595619916915894, 0.2682695686817169, 0.17301957309246063, 0.11158840358257294,
     0.07196855545043945, 0.04641588404774666, 0.029935769736766815, 0.019306976348161697, 0.01245197094976902,
     0.008030855096876621, 0.005179473198950291, 0.0033404843416064978, 0.002154434332624078, 0.0013894952135160565,
     0.0008961503626778722, 0.0005779692437499762, 0.00037275932845659554, 0.00024040989228524268,
     0.0001550515735289082),
    np.float32,
)  # fmt: skip
# `linspace(1, PIXEL_MAX_FREQ / 2, 10) * pi` (the 7B "pixel" RoPE's frequencies) in float32
_PIXEL = np.asarray(
    (3.1415927410125732, 47.47295379638672, 91.8043212890625, 136.13568115234375, 180.467041015625,
     224.7984161376953, 269.1297912597656, 313.4611511230469, 357.7925109863281, 402.1238708496094),
    np.float32,
)  # fmt: skip


def angles(pos: np.ndarray) -> np.ndarray:
    """`[n]` positions -> `[n, 42]` angles (each frequency twice, interleaved), float32."""
    return np.repeat(pos.astype(np.float32)[:, None] * _INV, 2, axis=-1)


def _linspace(n: int) -> np.ndarray:
    """`torch.linspace(-1, 1, n)` in float32 (within 6e-8)."""
    f = np.float32
    if n == 1:
        return np.array([-1], f)
    step = f(2) / f(n - 1)
    i = np.arange(n, dtype=f)
    return np.where(i < n // 2, f(-1) + i * step, f(1) - (f(n - 1) - i) * step).astype(f)


def _pixel_angles(n: int) -> np.ndarray:
    """`freqs_for="pixel"` axial angles: positions `linspace(-1, 1, n)` times the frequencies, `[n, 20]`."""
    return np.repeat(_linspace(n)[:, None] * _PIXEL, 2, axis=-1)


def rope_table(ft: int, fh: int, fw: int, t0: int | None) -> tuple[np.ndarray, np.ndarray]:
    """cos, sin `[ft * fh * fw, 1, 128]` (float32) of a `(ft, fh, fw)` grid.

    "lang" with time positions from `t0`, or "pixel" (`t0` None).

    The head dims past the rotated ones pass through (cos 1, sin 0: `x * 1 + y * 0 == x` exactly).
    """
    if t0 is None:
        a = [_pixel_angles(n) for n in (ft, fh, fw)]
    else:
        a = [angles(np.arange(n) + o) for n, o in ((ft, t0), (fh, 0), (fw, 0))]
    grid = np.concatenate(
        [
            np.broadcast_to(a[0][:, None, None], (ft, fh, fw, a[0].shape[-1])),
            np.broadcast_to(a[1][None, :, None], (ft, fh, fw, a[1].shape[-1])),
            np.broadcast_to(a[2][None, None, :], (ft, fh, fw, a[2].shape[-1])),
        ],
        axis=-1,
    ).reshape(ft * fh * fw, 1, -1)
    pad = ((0, 0), (0, 0), (0, HEAD_DIM - grid.shape[-1]))
    cos = np.pad(np.cos(grid.astype(np.float64)).astype(np.float32), pad, constant_values=1.0)
    sin = np.pad(np.sin(grid.astype(np.float64)).astype(np.float32), pad)
    return cos, sin


@dataclass
class Group:
    """Windows of one shape: token indices `[n_win, n]` and the RoPE tables of the window grid."""

    idx: np.ndarray
    cos: np.ndarray
    sin: np.ndarray


@dataclass
class Plan:
    """The windows of one token grid, by shape; `count` windows in all (the text tokens' output is their mean)."""

    groups: list[Group]
    count: int


def make_plan(size: tuple[int, int, int], *, shifted: bool, txt_len: int | None) -> Plan:
    """The window partition of a `(t, h, w)` token grid as gathers, grouped by window shape (upstream's order).

    `txt_len` None: pixel RoPE (see `rope_table`).
    """
    wins = (make_shifted_720p_windows if shifted else make_720p_windows)(size, WINDOWS)
    grid = np.arange(size[0] * size[1] * size[2]).reshape(size)
    by_shape: dict[tuple[int, ...], list[np.ndarray]] = {}
    for s in wins:
        g = grid[s]
        by_shape.setdefault(g.shape, []).append(g.reshape(-1))
    groups = []
    for shape, idx in by_shape.items():
        cos, sin = rope_table(*shape, t0=txt_len)
        groups.append(Group(np.stack(idx), cos, sin))
    return Plan(groups, len(wins))


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params` + `[options]`."""

    scale: int  # output size / input size
    variant: str  # "3b" or "7b": the transformer configuration (`net.dit.CONFIGS`)
    seed: int  # seed of the CPU generator of both noises (upstream's default 666)
    stream: bool  # transformer blocks on the host, uploaded one at a time (small device memory)
    quant: str  # "none" (bf16, as upstream) or "nf4" (the blocks' linear weights in 4 bit)
    keep: float  # GiB of streamed transformer blocks held on the device instead (CUDA, stream=True)
