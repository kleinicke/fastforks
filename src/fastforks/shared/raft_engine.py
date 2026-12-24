# ruff: noqa: N803, N806, D102, D107, D205, D209, D403, PLR0913, PLR2004, C901, SIM108, TRY003, EM101, EM102 - the ported-kernels set of `*/models/*/kernels/**` (moved from flow/models/raft/kernels)
"""RAFT kernels engine (raft-large and raft-small): batch 1, fp16 NHWC activations, fp32 flow state.

Used by the RAFT family (the whole pass) and by GIMM-VFI (`Engine.refine`: the update loop on its own features).

- No correlation volume: the 4-level pyramid of RAFT is avgpool^l(corr) = corr(f1, avgpool^l(f2)) (pooling is linear),
  so only the pooled fmap2 pyramid is kept (fp16, O(HW) memory) and `corr_lookup` takes the dot products of each
  pixel's (2r + 2)^2 window on the fly (fp32 accumulation) and interpolates them bilinearly, as grid_sample.
- Convolutions: one kernel each with the bias / BatchNorm, activation and residual (`fvm_conv`) or the GRU math
  (`gru_conv`) in its epilogue.
- GRU inputs: A = [h | motion | flow] for the z|r conv and B = [r*h | motion | flow] for the q conv; the motion
  features are written into both by the motion conv's epilogue, the flow by `write_flow`, r*h by the z|r epilogue; the
  state update runs in place on A's h. The context's part of these convs runs once (`ContextGRU`).
- Everything else (InstanceNorm, the lookup, the 7 x 7 flow conv, the flow head output + coords update, upsampling)
  is a custom kernel (`raft_flow`).
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import torch

from fastforks._core.kernels import linear
from fastforks._optimize import conv_ops
from fastforks._optimize.conv_ops import RELU, TANH
from fastforks.kernels import raft_flow
from fastforks.shared.cnn_kernels.raft import ContextGRU

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from fastforks._core.kernels import CubinModule

IN_CHUNK = 1024  # fixed: pixels per InstanceNorm partial-statistics block
MIN_CELLS = 16  # fixed: 1/8 cells per side the 4-level pyramid needs (the card's `min_size` 128; coarsest level 2 x 2)


class S:
    """Channel slice [c0, c0 + c) of an NHWC buffer [H, W, Ctot] (fp16, contiguous)."""

    __slots__ = ("buf", "c", "c0", "ctot", "h", "w")

    def __init__(self, buf: torch.Tensor, c0: int = 0, c: int | None = None) -> None:
        self.buf, self.c0 = buf, c0
        self.h, self.w, self.ctot = buf.shape
        self.c = self.ctot - c0 if c is None else c

    @property
    def ptr(self) -> int:
        return self.buf.data_ptr() + 2 * self.c0

    @property
    def p(self) -> int:
        return self.h * self.w

    @property
    def full(self) -> bool:
        return self.c0 == 0 and self.c == self.ctot

    def t4(self) -> torch.Tensor:
        """Strided `[1, C, H, W]` view of the slice (no copy)."""
        return self.buf[:, :, self.c0 : self.c0 + self.c].permute(2, 0, 1)[None]


def half_weight(w: torch.Tensor, device: torch.device) -> torch.Tensor:
    """A conv weight `[K, C, R, S]` as the kernels read it: fp16, channels-last."""
    return w.detach().half().contiguous(memory_format=torch.channels_last).to(device)


def pad_in(w: torch.Tensor, c: int) -> torch.Tensor:
    """Zero input channels up to c (16-byte rows)."""
    return torch.cat([w, w.new_zeros(w.shape[0], c - w.shape[1], *w.shape[2:])], 1)


def pad_out(w: torch.Tensor, b: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero output channels up to k."""
    return torch.cat([w, w.new_zeros(k - w.shape[0], *w.shape[1:])]), torch.cat([b, b.new_zeros(k - b.shape[0])])


def up8(n: int) -> int:
    """`n` rounded up to a multiple of 8."""
    return (n + 7) // 8 * 8


class Convs:
    """What the RAFT engines share: convs and InstanceNorm on channel slices of `[H, W, C]` buffers.

    `W` holds by layer name the conv weights `w` and what is added in the epilogue, per channel: the shift `t` (a bias)
    and the scale `s` (a BatchNorm's, folded). `k` has the kernels `in_stats_partial`, `in_stats_final` and `in_apply`.
    """

    def __init__(self, device: torch.device, weights: Any, k: CubinModule) -> None:  # noqa: ANN401 - each engine's Weights
        """Keep the engine's weights and kernels."""
        self.device, self.W, self.k = device, weights, k

    def _new(self, h: int, w: int, c: int) -> torch.Tensor:
        return torch.empty(h, w, c, device=self.device, dtype=torch.half)

    def conv(
        self,
        x: S,
        name: str,
        act: int = 0,
        stride: int = 1,
        *,
        out: S | None = None,
        copy: S | None = None,
        r: S | None = None,
        flow_x: tuple[int, torch.Tensor] | None = None,
    ) -> S:
        """`act(conv(x) * s + t)`, with `r` ReLU(ReLU(.) + r), into `out` (and `copy`) or a new buffer.

        `flow_x = (i, coords)`: channel i of the output is `coords` minus the pixel's column instead.
        """
        w = self.W.w[name]
        y = conv_ops.conv_fused(
            x.t4(), w, None, None if r is None else r.t4(), (w.shape[2] // 2, w.shape[3] // 2), (stride, stride), act,
            scale=self.W.s.get(name), shift=self.W.t.get(name), after=r is not None,
            out=None if out is None else out.t4(), copy=None if copy is None else copy.t4(),
            extra=flow_x, minus_x=flow_x is not None,
        )  # fmt: skip
        return S(y[0].permute(1, 2, 0)) if out is None else out

    def in_stats(self, y: S) -> torch.Tensor:
        """The mean and standard deviation of each channel of a full buffer."""
        if not y.full:
            raise ValueError("instance-norm statistics need a full (unpadded) tensor")
        p, c = y.p, y.c
        nblk = (p + IN_CHUNK - 1) // IN_CHUNK
        part = torch.empty(nblk * 2 * c, device=self.device, dtype=torch.float32)
        st = torch.empty(2 * c, device=self.device, dtype=torch.float32)
        cv = c // 8
        self.k.launch("in_stats_partial", (nblk, 1, 1), ((256 // cv) * cv, 1, 1), y.ptr, p, c, IN_CHUNK, part)
        self.k.launch("in_stats_final", (c, 1, 1), (32, 1, 1), part, nblk, c, p, IN_CHUNK, 1e-5, st)
        return st

    def in_apply(
        self, y: S, st: torch.Tensor, mode: int = 0, r: S | None = None, st_r: torch.Tensor | None = None
    ) -> None:
        """y = IN(y), then mode 0: ReLU(y), 1: ReLU(ReLU(y) + IN(r)), 2: ReLU(ReLU(y) + r) (in place)."""
        n = y.p * y.c
        self.k.launch("in_apply", *linear(n // 8), y.ptr, st, 0 if r is None else r.ptr, st_r, y.ptr, n, y.c, mode)

    def in_conv(self, x: S, name: str, stride: int = 1) -> S:
        """relu(IN(conv(x)))."""
        y = self.conv(x, name, 0, stride)
        self.in_apply(y, self.in_stats(y))
        return y


class Weights:
    """Inference weights from a torchvision RAFT state dict: fp16 conv weights, BatchNorm folded into per-channel
    fp32 scale `s` / shift `t`, conv biases as `t` (InstanceNorm layers: dropped, they cancel)."""

    def __init__(self, sd: dict[str, torch.Tensor], device: torch.device, *, large: bool) -> None:
        sd = {k: v.float() for k, v in sd.items()}
        self.w: dict[str, torch.Tensor] = {}
        self.s: dict[str, torch.Tensor] = {}
        self.t: dict[str, torch.Tensor] = {}
        dev = device

        def conv(name: str, key: str) -> torch.Tensor:
            w = sd[key + ".weight"]
            self.w[name] = half_weight(pad_in(w, up8(w.shape[1])), dev)  # the images' 3 channels: to 8
            return sd[key + ".bias"]

        def cna(name: str, key: str, norm: str | None) -> None:
            """`_cna` / conv: conv at `key`.0 (or `key` itself), norm at `key`.1."""
            b = conv(name, key + ".0")
            if norm == "batch":  # BN(conv(x) + b) = conv(x) * s + ((b - mean) * s + beta)
                s = sd[key + ".1.weight"] / torch.sqrt(sd[key + ".1.running_var"] + 1e-5)
                self.s[name] = s.to(dev).contiguous()
                self.t[name] = ((b - sd[key + ".1.running_mean"]) * s + sd[key + ".1.bias"]).to(dev).contiguous()
            elif norm is None:
                self.t[name] = b.to(dev).contiguous()

        for enc, norm in (("feature_encoder", "instance"), ("context_encoder", "batch" if large else None)):
            cna(f"{enc}.stem", f"{enc}.convnormrelu", norm)
            for li in (1, 2, 3):
                for bi in (0, 1):
                    k = f"{enc}.layer{li}.{bi}"
                    for ci in (1, 2) if large else (1, 2, 3):
                        cna(f"{k}.c{ci}", f"{k}.convnormrelu{ci}", norm)
                    if bi == 0 and li > 1:
                        cna(f"{k}.ds", f"{k}.downsample", norm)
            self.t[f"{enc}.conv"] = conv(f"{enc}.conv", f"{enc}.conv").to(dev)

        m = "update_block.motion_encoder"
        look = up8(sd[f"{m}.convcorr1.0.weight"].shape[1])
        self.look = look
        self.w["convc1"] = half_weight(pad_in(sd[f"{m}.convcorr1.0.weight"], look), dev)
        self.t["convc1"] = sd[f"{m}.convcorr1.0.bias"].to(dev)
        if large:
            cna("convc2", f"{m}.convcorr2", None)
        self.convf1_w = sd[f"{m}.convflow1.0.weight"].contiguous().to(dev)  # fp32 [K, 2, 7, 7]
        self.convf1_b = sd[f"{m}.convflow1.0.bias"].contiguous().to(dev)
        cna("convf2", f"{m}.convflow2", None)
        w, b = sd[f"{m}.conv.0.weight"], sd[f"{m}.conv.0.bias"]
        self.motion = w.shape[0]  # 126 / 80 features, then the 2 flow channels
        w, b = pad_out(w, b, up8(w.shape[0]))
        self.w["mconv"], self.t["mconv"] = half_weight(w, dev), b.to(dev)

        r, steps = "update_block.recurrent_block", []
        for g, padding in (("convgru1", (0, 2)), ("convgru2", (2, 0))) if large else (("convgru1", (1, 1)),):
            w, b = (
                torch.cat([sd[f"{r}.{g}.{c}.{t}"] for c in ("convz", "convr", "convq")]) for t in ("weight", "bias")
            )
            steps.append((w, b, padding))
        self.gru = ContextGRU(steps, 128 if large else 64, dev)
        f = "update_block.flow_head"
        self.w["fh1"] = half_weight(sd[f"{f}.conv1.weight"], dev)
        self.t["fh1"] = sd[f"{f}.conv1.bias"].to(dev)
        self.fh2_w = half_weight(sd[f"{f}.conv2.weight"], dev)  # [2, 3, 3, FH]
        self.fh2_b = sd[f"{f}.conv2.bias"].half().to(dev)
        if large:
            cna("mask1", "mask_predictor.convrelu", None)
            self.w["mask2"] = half_weight(sd["mask_predictor.conv.weight"], dev)
            self.t["mask2"] = sd["mask_predictor.conv.bias"].to(dev)


def check(image1: torch.Tensor, image2: torch.Tensor) -> None:
    """Raise ValueError unless both are float32 `[B, 3, H, W]` of one shape, H and W multiples of 8 and at least
    `8 * MIN_CELLS`: the kernels index their buffers from these sizes without further checks."""
    if image1.shape != image2.shape or image1.ndim != 4 or image1.shape[1] != 3:
        raise ValueError(
            f"expected two [B, 3, H, W] batches of one shape, got {tuple(image1.shape)}, {tuple(image2.shape)}"
        )
    if image1.dtype != torch.float32 or image2.dtype != torch.float32:
        raise ValueError(f"expected float32 images, got {image1.dtype}, {image2.dtype}")
    h, w = image1.shape[-2:]
    if h % 8 or w % 8 or min(h, w) < 8 * MIN_CELLS:
        raise ValueError(f"H and W must be multiples of 8 and at least {8 * MIN_CELLS}, got {h} x {w}")


class Engine(Convs):
    """The kernels forward pass of torchvision's raft_large / raft_small."""

    def __init__(
        self,
        sd: dict[str, torch.Tensor],
        device: torch.device,
        k: CubinModule,
        iters: int,
        *,
        large: bool,
    ) -> None:
        """Convert the weights; `k` is the loaded `raft_flow`."""
        super().__init__(device, Weights(sd, device, large=large), k)
        self.large, self.iters = large, iters
        self.fdim = 256 if large else 128  # feature channels
        self.radius = 4 if large else 3
        self.hd = 128 if large else 96  # hidden state
        self.cc = 128 if large else 64  # context

    # ---- encoders
    def block(self, x: S, name: str, stride: int, *, norm: bool) -> S:
        """Residual (large) or bottleneck (small) block; norm: InstanceNorm (feature encoder), else folded BN / bias."""
        ds = name.endswith(".0") and ".layer1." not in name
        convs = ("c1", "c2") if self.large else ("c1", "c2", "c3")
        strides = (stride, 1) if self.large else (1, stride, 1)
        if not norm:
            r = self.conv(x, name + ".ds", 0, stride) if ds else x
            y = x
            for c, st in zip(convs[:-1], strides[:-1], strict=True):
                y = self.conv(y, f"{name}.{c}", RELU, st)
            return self.conv(y, f"{name}.{convs[-1]}", RELU, r=r)
        d = st_d = None
        if ds:
            d = self.conv(x, name + ".ds", 0, stride)
            st_d = self.in_stats(d)
        y = x
        for c, st in zip(convs[:-1], strides[:-1], strict=True):
            y = self.in_conv(y, f"{name}.{c}", st)
        o = self.conv(y, f"{name}.{convs[-1]}")
        del y
        so = self.in_stats(o)
        if ds:
            self.in_apply(o, so, 1, d, st_d)
        else:
            self.in_apply(o, so, 2, x)
        return o

    def encoder(self, img: torch.Tensor, enc: str, taps: list[S] | None = None) -> S:
        """[3, H, W] float32 -> 1/8 feature map before the final 1 x 1 conv; `taps` collects each layer's output."""
        x = S(conv_ops.input_nhwc8(img[None])[0].permute(1, 2, 0))
        norm = enc == "feature_encoder"
        if norm:
            x = self.in_conv(x, f"{enc}.stem", 2)
        else:
            x = self.conv(x, f"{enc}.stem", RELU, 2)
        for li, stride in ((1, 1), (2, 2), (3, 2)):
            x = self.block(x, f"{enc}.layer{li}.0", stride, norm=norm)
            x = self.block(x, f"{enc}.layer{li}.1", 1, norm=norm)
            if taps is not None:
                taps.append(x)
        return x

    # ---- update loop
    def motion(self, L: dict[str, Any]) -> None:
        k, W = self.k, self.W
        h8, w8, p = L["h8"], L["w8"], L["p8"]
        A, B, M = L["A"], L["B"], L["M"]
        cx = self.hd  # motion features start here in A / B
        # raft-small: the tiled lookup in builds that export it (Orin 1080p: 21 -> 3 ms a call; 453 -> 234 ms)
        small = "corr_tile_c128_r3" if "corr_tile_c128_r3" in k.symbols else "corr_lookup_c128_r3"
        kname = "corr_tile_c256_r4" if self.large else small
        raft_flow.corr_lookup(k, kname, L["f1"], L["pyr"], h8, w8, L["coords"], L["look"], W.look,
                              1.0 / math.sqrt(self.fdim))  # fmt: skip
        nc = 192 if self.large else 96
        if self.large:
            c1 = self.conv(S(L["look"]), "convc1", RELU, out=S(L["c1"]))
            self.conv(c1, "convc2", RELU, out=S(M, 0, nc))
        else:
            self.conv(S(L["look"]), "convc1", RELU, out=S(M, 0, nc))
        kf = W.convf1_w.shape[0]
        grid = ((w8 + 15) // 16, (h8 + 15) // 16, kf // 64)
        k.launch("convflow1", grid, (16, 16, 1), L["coords"], h8, w8, W.convf1_w, W.convf1_b, L["fl1"], kf)
        self.conv(S(L["fl1"]), "convf2", RELU, out=S(M, nc, M.shape[2] - nc))
        mk = W.w["mconv"].shape[0]
        self.conv(S(M), "mconv", RELU, out=S(A, cx, mk), copy=S(B, cx, mk))
        n = 2 if self.large else 8
        k.launch("write_flow", *linear(p), L["coords"], w8, p, A.data_ptr() + 2 * (cx + W.motion),
                 B.data_ptr() + 2 * (cx + W.motion), A.shape[2], n)  # fmt: skip

    def iteration(self, L: dict[str, Any]) -> None:
        self.motion(L)
        self.W.gru(S(L["A"]).t4(), S(L["B"]).t4(), L["terms"])
        fh = self.conv(S(L["A"], 0, self.hd), "fh1", RELU, out=S(L["fh"]))
        fd = fh.c
        self.k.launch(f"flow_head_out_{fd}", ((L["p8"] * 32 + 255) // 256, 1, 1), (256, 1, 1), fh.buf, L["h8"],
                      L["w8"], self.W.fh2_w, self.W.fh2_b, L["coords"])  # fmt: skip

    # ---- full pass
    @torch.inference_mode()
    def __call__(self, image1: torch.Tensor, image2: torch.Tensor) -> torch.Tensor:
        """image1, image2: float32 `[B, 3, H, W]` in [-1, 1], H and W multiples of 8. Returns float32 `[B, 2, H, W]`.

        One pair at a time: the pass is GPU-bound from KITTI sizes up, so batching would only add memory.

        Raises:
            ValueError: Inputs the kernels would read or write out of bounds with (see `check`).
        """
        check(image1, image2)
        with torch.cuda.device(self.device):
            return torch.stack([self._run(a.contiguous(), b.contiguous()) for a, b in zip(image1, image2, strict=True)])

    def adjacent(self, frames: Iterable[torch.Tensor]) -> Iterator[torch.Tensor]:
        """Flow of successive prepared frames. Keep one independent feature map inside this call."""
        previous: list[S] = []
        for a, b in pairwise(frames):
            check(a, b)
            yield self._run(a[0].contiguous(), b[0].contiguous(), previous)

    def _run(self, image1: torch.Tensor, image2: torch.Tensor, previous: list[S] | None = None) -> torch.Tensor:
        if previous:
            f1 = previous.pop()
        else:
            f1 = S(self._new(image1.shape[1] // 8, image1.shape[2] // 8, self.fdim))
            self.conv(self.encoder(image1, "feature_encoder"), "feature_encoder.conv", out=f1)
        f2 = S(self._new(f1.h, f1.w, self.fdim))
        self.conv(self.encoder(image2, "feature_encoder"), "feature_encoder.conv", out=f2)
        if previous is not None:
            previous.append(f2)
        ctx = self.conv(self.encoder(image1, "context_encoder"), "context_encoder.conv")
        return self.refine(f1.buf, f2.buf, ctx.buf, self.iters)

    def refine(self, f1: torch.Tensor, f2: torch.Tensor, ctx: torch.Tensor, iters: int) -> torch.Tensor:
        """`iters` update steps from zero flow, then the 8x upsampling: float32 `[2, 8 h8, 8 w8]`.

        `f1`, `f2`: the feature maps, `ctx`: the context encoder's output (hidden | context channels, before the
        tanh / ReLU), all fp16 contiguous `[h8, w8, C]` with `h8, w8 >= MIN_CELLS`; `f2` is pooled in place of a
        volume (its first level is `f2` itself, not modified).
        """
        k, W = self.k, self.W
        h8, w8, _ = f1.shape
        hh, ww = 8 * h8, 8 * w8
        p = h8 * w8
        hd, cc = self.hd, self.cc

        # the pooled f2 pyramid
        pyr = [S(f2)]
        for _ in range(3):
            src = pyr[-1]
            dst = S(self._new(src.h // 2, src.w // 2, self.fdim))
            k.launch("avgpool2", *linear(dst.p * self.fdim // 8), src.buf, src.h, src.w, dst.buf, dst.h, dst.w,
                     self.fdim)  # fmt: skip
            pyr.append(dst)

        # context -> h (tanh) and what the context (relu) adds in the GRU
        wide = up8(hd + W.motion + 2)
        A, B = self._new(h8, w8, wide), self._new(h8, w8, wide)
        conv_ops.epilogue(S(ctx, 0, hd).t4(), act=TANH, out=S(A, 0, hd).t4())
        context = self._new(h8, w8, cc)
        conv_ops.epilogue(S(ctx, hd, cc).t4(), act=RELU, out=S(context).t4())

        coords = torch.empty(p, 2, device=self.device, dtype=torch.float32)
        k.launch("init_coords", *linear(p), coords, w8, p)
        L: dict[str, Any] = {
            "h8": h8, "w8": w8, "p8": p, "A": A, "B": B, "coords": coords, "f1": f1,
            "pyr": [s.buf for s in pyr], "look": self._new(h8, w8, W.look),
            "terms": W.gru.terms(S(context).t4()),
            "c1": self._new(h8, w8, W.w["convc1"].shape[0]) if self.large else None,
            "M": self._new(h8, w8, W.w["mconv"].shape[1]),
            "fl1": self._new(h8, w8, W.convf1_w.shape[0]),
        }  # fmt: skip
        L["fh"] = self._new(h8, w8, W.w["fh1"].shape[0])
        for _ in range(iters):
            self.iteration(L)
        del L, B, pyr, context

        out = torch.empty(2, hh, ww, device=self.device, dtype=torch.float32)
        if self.large:
            m2 = self.conv(self.conv(S(A, 0, hd), "mask1", RELU), "mask2")
            k.launch("upsample_convex", *linear(hh * ww), coords, m2.buf, h8, w8, out)
        else:
            k.launch("upsample_bilinear", *linear(hh * ww), coords, h8, w8, out)
        return out
