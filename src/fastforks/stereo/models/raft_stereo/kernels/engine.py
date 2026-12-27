"""RAFT-Stereo kernels engine: any input size, no per-size compilation, autotuning or CUDA graph.

Default architecture (3 GRU levels at 1/4, n_downsample 2), batch 1, fp16 NHWC activations, fp32 disparity state.

- Convolutions: one kernel each with the bias / BatchNorm, activation and residual (`fvm_conv`) or the GRU math
  (`gru_conv`) in its epilogue, on channel slices of packed NHWC buffers.
- Everything else (InstanceNorm, GRU gates and update, correlation GEMM, pyramid, lookup, resampling, flow head
  output, convex upsampling) is a custom kernel (`raft`).
- Buffers are ordinary PyTorch tensors allocated per call: the encoder activations are freed before the correlation
  volume and the loop buffers are allocated, so the peak is max(encoder, loop), not the sum.
- GRU inputs per level: A = [h | x] for the z|r conv and B = [r*h | x] for the q conv; x is written into both by its
  producers (resampling kernels, motion epilogue), r*h by the gate kernel; the state update runs in place on A's h
  and also writes a packed copy of the 1/4 h for the flow and mask heads.
- The motion branch (needs only the disparity) runs on a side stream, concurrently with the coarse GRUs.

Ported from our RAFT-Stereo fork (`cuda-kernels` branch, `core/general.py`, fused GRU path).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from fastforks._core.kernels import linear
from fastforks.kernels import gru_conv
from fastforks.kernels.cudnn_hacc import pad8
from fastforks.shared.cuda_graphs import side_stream
from fastforks.shared.raft_engine import RELU, TANH, Convs, S, half_weight, pad_in, pad_out, up8

if TYPE_CHECKING:
    from fastforks._core.kernels import CubinModule

CX = (256, 256, 128)  # x-part channels of the GRU inputs at 1/4, 1/8, 1/16
_PAD = 32


class Weights:
    """Inference weights from an upstream RAFT-Stereo state dict (default architecture): fp16 conv weights,
    BatchNorm folded into per-channel fp32 scale `s` / shift `t`."""

    def __init__(self, sd: dict[str, torch.Tensor], device: torch.device) -> None:
        sd = {k.removeprefix("module."): v.float() for k, v in sd.items()}
        self.w: dict[str, torch.Tensor] = {}
        self.s: dict[str, torch.Tensor] = {}
        self.t: dict[str, torch.Tensor] = {}
        dev = device

        def conv(name: str, key: str) -> torch.Tensor | None:
            w = sd[key + ".weight"]
            self.w[name] = half_weight(pad_in(w, up8(w.shape[1])), dev)  # the images' 3 channels: to 8
            return sd.get(key + ".bias")

        def bn(name: str, conv_key: str, norm_key: str) -> None:
            # BN(conv(x) + b) = conv(x) * s + ((b - mean) * s + beta), applied in fp32
            b = conv(name, conv_key)
            s = sd[norm_key + ".weight"] / torch.sqrt(sd[norm_key + ".running_var"] + 1e-5)
            mean, beta = sd[norm_key + ".running_mean"], sd[norm_key + ".bias"]
            self.s[name] = s.to(dev).contiguous()
            self.t[name] = (((0 if b is None else b) - mean) * s + beta).to(dev).contiguous()

        def bias(name: str, key: str) -> None:
            b = conv(name, key)
            if b is None:
                raise KeyError(f"checkpoint has no bias {key}")
            self.t[name] = b.to(dev).contiguous()

        def resblock(name: str, *, batch: bool, ds: bool) -> None:
            if batch:
                bn(name + ".c1", name + ".conv1", name + ".norm1")
                bn(name + ".c2", name + ".conv2", name + ".norm2")
                if ds:
                    bn(name + ".ds", name + ".downsample.0", name + ".downsample.1")
            else:  # InstanceNorm: the conv bias cancels
                conv(name + ".c1", name + ".conv1")
                conv(name + ".c2", name + ".conv2")
                if ds:
                    conv(name + ".ds", name + ".downsample.0")

        conv("fnet.conv1", "fnet.conv1")
        bn("cnet.conv1", "cnet.conv1", "cnet.norm1")
        for net, layers in (("fnet", (1, 2, 3)), ("cnet", (1, 2, 3, 4, 5))):
            for li in layers:
                resblock(f"{net}.layer{li}.0", batch=net == "cnet", ds=li > 1)
                resblock(f"{net}.layer{li}.1", batch=net == "cnet", ds=False)
        bias("fnet.conv2", "fnet.conv2")
        for head in ("outputs08", "outputs16"):
            for j in (0, 1):
                bn_name, conv_name = f"cnet.{head}.{j}.rb", f"cnet.{head}.{j}.conv"
                for c in ("1", "2"):
                    bn(f"{bn_name}.c{c}", f"cnet.{head}.{j}.0.conv{c}", f"cnet.{head}.{j}.0.norm{c}")
                bias(conv_name, f"cnet.{head}.{j}.1")
        for j in (0, 1):
            bias(f"cnet.outputs32.{j}.conv", f"cnet.outputs32.{j}")
        for lvl in range(3):
            bias(f"zqr.{lvl}", f"context_zqr_convs.{lvl}")
        u = "update_block"
        self.gru: list[dict[str, torch.Tensor]] = []
        for gname in ("gru08", "gru16", "gru32"):
            k = f"{u}.{gname}"
            self.gru.append(
                {
                    "zr": half_weight(torch.cat([sd[k + ".convz.weight"], sd[k + ".convr.weight"]], 0), dev),
                    "q": half_weight(sd[k + ".convq.weight"], dev),
                    "bz": sd[k + ".convz.bias"].half().to(dev),
                    "br": sd[k + ".convr.bias"].half().to(dev),
                    "bq": sd[k + ".convq.bias"].half().to(dev),
                }
            )
        e = f"{u}.encoder"
        bias("convc1", e + ".convc1")
        bias("convc2", e + ".convc2")
        bias("convf2", e + ".convf2")
        self.convf1_w = sd[e + ".convf1.weight"][:, 0].contiguous().to(dev)
        self.convf1_b = sd[e + ".convf1.bias"].contiguous().to(dev)
        w, b = pad_out(sd[e + ".conv.weight"], sd[e + ".conv.bias"], 128)  # [126 motion | flow_x, 0]
        self.w["mconv"], self.t["mconv"] = half_weight(w, dev), b.to(dev)
        self.fh1_b = conv("fh1", f"{u}.flow_head.conv1").to(dev)  # bias + ReLU: in the output kernel
        self.fh2_w = half_weight(sd[f"{u}.flow_head.conv2.weight"][:1], dev)
        self.fh2_b = sd[f"{u}.flow_head.conv2.bias"][:1].half().to(dev)
        bias("mask1", f"{u}.mask.0")
        bias("mask2", f"{u}.mask.2")


class Engine(Convs):
    """The kernels forward pass of the default RAFT-Stereo architecture."""

    def __init__(
        self,
        sd: dict[str, torch.Tensor],
        device: torch.device,
        k: CubinModule,
        iters: int,
    ) -> None:
        """Convert the weights; `k` is the loaded `raft`."""
        super().__init__(device, Weights(sd, device), k)
        self.grus = gru_conv.load(device)
        self.iters = iters
        self.side = side_stream(device, driver_owned=True)

    # ---- encoders
    def res_block(self, x: S, name: str, stride: int, *, ds: bool, batch: bool) -> S:
        if batch:
            r = self.conv(x, name + ".ds", 0, stride) if ds else x
            return self.conv(self.conv(x, name + ".c1", RELU, stride), name + ".c2", RELU, r=r)
        d = st_d = None
        if ds:
            d = self.conv(x, name + ".ds", 0, stride)
            st_d = self.in_stats(d)
        o = self.conv(self.in_conv(x, name + ".c1", stride), name + ".c2")
        st = self.in_stats(o)
        if ds:
            self.in_apply(o, st, 1, d, st_d)
        else:
            self.in_apply(o, st, 2, x)
        return o

    def prep_image(self, img: torch.Tensor, hp: int, wp: int, top: int, left: int) -> S:
        """float32 [3, H, W] in [0, 1] -> replicate-padded fp16 NHWC in [-1, 1], zero-padded to 8 channels."""
        _, h, w = img.shape
        out = self._new(hp, wp, 3)
        self.k.launch("prep_image_chw", *linear(hp * wp), img, out, h, w, hp, wp, top, left)
        return S(pad8(S(out).t4())[0].permute(1, 2, 0))

    def fnet(self, x: S, out: S) -> None:
        x = self.in_conv(x, "fnet.conv1")
        for li, stride in ((1, 1), (2, 2), (3, 2)):
            x = self.res_block(x, f"fnet.layer{li}.0", stride, ds=stride > 1, batch=False)
            x = self.res_block(x, f"fnet.layer{li}.1", 1, ds=False, batch=False)
        self.conv(x, "fnet.conv2", out=out)

    def _state(self, x: S, name: str, h: S, h0: S | None) -> None:
        """The initial state tanh(conv(x)) into `h` and its packed copy."""
        self.conv(x, name, TANH, out=h)
        if h0 is not None:
            h0.buf.copy_(h.buf[:, :, : h.c])

    def context_head(self, x: S, lvl: int, head: str, L: dict[str, Any]) -> None:
        # the level's long-lived buffers are allocated here, after the full-resolution encoder stage is freed
        h, w = x.h, x.w
        L["A"][lvl], L["czr"][lvl], L["cq"][lvl] = (
            self._new(h, w, 128 + CX[lvl]),
            self._new(h, w, 256),
            self._new(h, w, 128),
        )
        if lvl == 0:
            L["h0"] = self._new(h, w, 128)
        h_sl = S(L["A"][lvl], 0, 128)
        h0 = S(L["h0"]) if lvl == 0 else None
        if head == "outputs32":
            self._state(x, f"cnet.{head}.0.conv", h_sl, h0)
            inp = self.conv(x, f"cnet.{head}.1.conv", RELU)
        else:
            o = self.res_block(x, f"cnet.{head}.0.rb", 1, ds=False, batch=True)
            self._state(o, f"cnet.{head}.0.conv", h_sl, h0)
            o = self.res_block(x, f"cnet.{head}.1.rb", 1, ds=False, batch=True)
            inp = self.conv(o, f"cnet.{head}.1.conv", RELU)
            del o
        z = self.conv(inp, f"zqr.{lvl}")
        g = self.W.gru[lvl]
        self.k.launch(
            "prep_context", *linear(z.p * 128), z.buf, g["bz"], g["br"], g["bq"], L["czr"][lvl], L["cq"][lvl], z.p
        )

    def cnet(self, img: S, L: dict[str, Any]) -> None:
        x = self.conv(img, "cnet.conv1", RELU)
        for li, stride in ((1, 1), (2, 2), (3, 2)):
            x = self.res_block(x, f"cnet.layer{li}.0", stride, ds=stride > 1, batch=True)
            x = self.res_block(x, f"cnet.layer{li}.1", 1, ds=False, batch=True)
        self.context_head(x, 0, "outputs08", L)
        for lvl, li, head in ((1, 4, "outputs16"), (2, 5, "outputs32")):
            x = self.res_block(x, f"cnet.layer{li}.0", 2, ds=True, batch=True)
            x = self.res_block(x, f"cnet.layer{li}.1", 1, ds=False, batch=True)
            self.context_head(x, lvl, head, L)

    # ---- update loop
    def resample(self, kind: str, L: dict[str, Any], src: int, dst: int, slot: int) -> None:
        """pool2x / bilinear of level src's h into x-slot `slot` of level dst (both its [h | x] and [rh | x])."""
        sb, da, db = L["A"][src], L["A"][dst], L["B"][dst]
        hs, ws, cs = sb.shape
        hd, wd, wide = da.shape
        off = 2 * (128 + slot)
        self.k.launch(
            kind, *linear(hd * wd * 16), sb, cs, hs, ws, da.data_ptr() + off, db.data_ptr() + off, wide, hd, wd, 128
        )

    def gru(self, L: dict[str, Any], lvl: int) -> None:
        """One step, h updated in place in A; at 1/4 also the packed copy h0."""
        A, B, z, g = S(L["A"][lvl]).t4(), S(L["B"][lvl]).t4(), S(L["z"][lvl], 0, 128).t4(), self.W.gru[lvl]
        h = A[:, :128]
        self.grus.gates(A, g["zr"], h, z, B[:, :128], ctx=S(L["czr"][lvl]).t4())
        outs = (h, S(L["h0"]).t4()) if lvl == 0 else (h,)
        self.grus.state(B, g["q"], h, z, outs, ctx=S(L["cq"][lvl]).t4())

    def motion(self, L: dict[str, Any]) -> None:
        k, W = self.k, self.W
        h2, w2, p = L["h2"], L["w2"], L["p2"]
        A0, B0 = L["A"][0], L["B"][0]
        k.launch("corr_lookup", *linear(p), *L["corr"], *L["corr_w"], L["coords"], L["look"], p)
        mc1 = self.conv(S(L["look"]), "convc1", RELU, out=S(L["mc1"]))
        self.conv(mc1, "convc2", RELU, out=S(L["mot_in"], 0, 64))
        grid = ((w2 + 15) // 16, (h2 + 15) // 16, 1)
        k.launch("convf1_direct", grid, (16, 16, 1), L["coords"], h2, w2, W.convf1_w, W.convf1_b, L["f1"])
        self.conv(S(L["f1"]), "convf2", RELU, out=S(L["mot_in"], 64, 64))
        # motion features [relu(conv) (126) | flow_x, 0] into the x-slot of both level-0 GRU buffers
        x = S(L["mot_in"])
        self.conv(x, "mconv", RELU, out=S(A0, 128, 128), copy=S(B0, 128, 128), flow_x=(126, L["coords"]))

    def flow_head(self, L: dict[str, Any]) -> None:
        self.conv(S(L["h0"]), "fh1", out=S(L["fh"]))
        grid = ((L["h2"] * ((L["w2"] + 15) // 16) * 32 + 255) // 256, 1, 1)  # a warp per 16 pixels of a row
        args = L["fh"], self.W.fh1_b, L["h2"], L["w2"], self.W.fh2_w, self.W.fh2_b, L["coords"]
        self.k.launch("flow_head_out_br_run", grid, (256, 1, 1), *args)

    def iteration(self, L: dict[str, Any]) -> None:
        main = torch.cuda.current_stream(self.device)
        self.side.wait_stream(main)
        with torch.cuda.stream(self.side):
            self.motion(L)
        self.resample("pool2x_into", L, 1, 2, 0)
        self.gru(L, 2)
        self.resample("pool2x_into", L, 0, 1, 0)
        self.resample("interp_into", L, 2, 1, 128)
        self.gru(L, 1)
        main.wait_stream(self.side)
        self.resample("interp_into", L, 1, 0, 128)
        self.gru(L, 0)
        self.flow_head(L)

    # ---- full pass
    @torch.inference_mode()
    def __call__(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        """left, right: float32 `[1, 3, H, W]` in [0, 1] on the device. Returns float32 `[H, W]` disparity (px)."""
        with torch.cuda.device(self.device):
            return self._run(left[0].contiguous(), right[0].contiguous())

    def _run(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        k = self.k
        _, h, w = left.shape
        pad_h, pad_w = (-h) % _PAD, (-w) % _PAD
        top, lft = pad_h // 2, pad_w // 2  # upstream InputPadder ('sintel' mode, divis_by=32)
        hp, wp = h + pad_h, w + pad_w
        h2, w2 = hp // 4, wp // 4
        sizes = [(h2, w2), (h2 // 2, w2 // 2), (h2 // 4, w2 // 4)]
        p = h2 * w2

        # feature encoder, one image at a time
        fmaps = [self._new(h2, w2, 256) for _ in range(2)]
        for img, fm in zip((left, right), fmaps, strict=True):
            self.fnet(self.prep_image(img, hp, wp, top, lft), S(fm))
        L: dict[str, Any] = {"h2": h2, "w2": w2, "p2": p, "A": [None] * 3, "czr": [None] * 3, "cq": [None] * 3}
        self.cnet(self.prep_image(left, hp, wp, top, lft), L)

        # correlation pyramid
        L["corr_w"] = [w2 >> level for level in range(4)]
        L["corr"] = [torch.empty(p * cw, device=self.device, dtype=torch.half) for cw in L["corr_w"]]
        t = (w2 + 127) // 128
        k.launch("corr_gemm", (t, t, h2), (256, 1, 1), fmaps[0], fmaps[1], L["corr"][0], w2, 1.0 / 16.0)
        del fmaps
        for level in range(3):
            cw0, cw1 = L["corr_w"][level], L["corr_w"][level + 1]
            k.launch("corr_pool", *linear(p * cw1), L["corr"][level], L["corr"][level + 1], p, cw0, cw1)
        L["coords"] = torch.empty(p, device=self.device, dtype=torch.float32)
        k.launch("init_coords", *linear(p), L["coords"], w2, p)

        # loop buffers
        L["B"] = [self._new(hh, ww, 128 + cx) for (hh, ww), cx in zip(sizes, CX, strict=True)]  # [r*h | x]
        for name, c in (("look", 40), ("mc1", 64), ("mot_in", 128), ("f1", 64), ("fh", 256)):
            L[name] = self._new(h2, w2, c)
        L["z"] = [L["fh"], *(self._new(hh, ww, 128) for hh, ww in sizes[1:])]  # fh: written after the last use of z[0]
        for _ in range(self.iters):
            self.iteration(L)
        fh, h0, coords = L["fh"], L["h0"], L["coords"]
        del L  # free the loop buffers before the mask head

        # mask head + convex upsampling (unpadded output)
        m2 = self.conv(self.conv(S(h0), "mask1", RELU, out=S(fh)), "mask2")
        out = torch.empty(h, w, device=self.device, dtype=torch.float32)
        k.launch("upsample_out", *linear(h * w), coords, m2.buf, h2, w2, top, lft, h, w, out, 0)
        return out.neg_()  # upstream's flow_x = -disparity
