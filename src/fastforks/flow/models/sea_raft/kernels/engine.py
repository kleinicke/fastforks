"""SEA-RAFT kernels engine (S and M): batch 1, fp16 NHWC activations, fp32 flow state.

- No correlation volume: SEA-RAFT's pyramid halves fmap2 bilinearly (align_corners=False, scale 0.5), which is 2 x 2
  average pooling, and pooling commutes with the dot product, so only the pooled fmap2 pyramid is kept (fp16, O(HW)
  memory) and `corr_tile_c256_r4` takes the dot products of each 8 x 4 pixel tile's windows on the fly as tensor-core
  GEMMs (fp32 accumulation).
- Encoders: ResNet stages with BatchNorm folded into the convolutions; bias, activation and the residual
  ReLU in the convs' epilogue.
- State buffer A = [hidden | context | motion | flow | MLP hidden]: the ConvNeXt blocks read their input
  [hidden | context | motion | flow] from A's first 384 channels; the first MLP layer writes GELU(.) into A's last 512 channels (its epilogue), and the rest of the
  block (second MLP layer, layer scale, residual, 1 x 1 output conv: all linear) is folded into one 1 x 1 conv over
  all of A.
- The motion encoder, the flow head output + coords update and the convex upsampling are the RAFT kernels of
  `raft_flow` (SEA-RAFT keeps torchvision RAFT-large's motion encoder and 0.25-scaled upsampling mask).
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import torch

from fastforks._core.kernels import linear
from fastforks._optimize.conv_ops import GELU, RELU, dwconv, rsc
from fastforks.kernels import raft_flow, torch_ln
from fastforks.shared.bn_fold import fold_conv_bn
from fastforks.shared.raft_engine import Convs, S, half_weight, pad_in, pad_out, up8

from ..model import FOLD

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from fastforks._core.kernels import CubinModule

    from ..net import Config

BN_EPS, LN_EPS = 1e-5, 1e-6  # fixed: upstream nn.BatchNorm2d default, ConvNextBlock's LayerNorm
_BN = ("weight", "bias", "running_mean", "running_var")


class Weights:
    """Inference weights from a SEA-RAFT state dict: fp16 conv weights (BatchNorms folded in), conv biases as
    per-channel fp32 shift `t`; the ConvNeXt blocks' tail folded into one 1 x 1 conv."""

    def __init__(self, sd: dict[str, torch.Tensor], cfg: Config, device: torch.device) -> None:
        sd = {k: v.double() for k, v in sd.items()}  # folds in float64, stored as fp16 / fp32
        self.w: dict[str, torch.Tensor] = {}
        self.s: dict[str, torch.Tensor] = {}
        self.t: dict[str, torch.Tensor] = {}
        dev = device

        def put(name: str, w: torch.Tensor, b: torch.Tensor) -> None:
            self.w[name] = half_weight(w, dev)
            self.t[name] = b.float().to(dev).contiguous()

        def conv_bn(name: str, conv: str, bn: str, cin: int | None = None) -> None:
            """BN(conv(x) + b) as one conv, folded as the portable runner's (`model.FOLD`)."""
            w, b = fold_conv_bn(
                sd[conv + ".weight"], sd[conv + ".bias"], *(sd[f"{bn}.{k}"] for k in _BN), BN_EPS,
                dtype_out=torch.float32, **FOLD,
            )  # fmt: skip
            put(name, w if cin is None else pad_in(w, cin), b)

        def conv(name: str, key: str, cin: int | None = None) -> None:
            w = sd[key + ".weight"]
            put(name, w if cin is None else pad_in(w, cin), sd[key + ".bias"])

        for enc in ("cnet", "fnet"):
            conv_bn(f"{enc}.stem", f"{enc}.conv1", f"{enc}.bn1", cin=8)  # 6 / 3 input channels, zero-padded to 8
            for li, n in enumerate(cfg.blocks, 1):
                for j in range(n):
                    k = f"{enc}.layer{li}.{j}"
                    conv_bn(f"{k}.c1", f"{k}.conv1", f"{k}.bn1")
                    conv_bn(f"{k}.c2", f"{k}.conv2", f"{k}.bn2")
                    if f"{k}.bn3.weight" in sd:
                        conv_bn(f"{k}.ds", f"{k}.downsample.0", f"{k}.bn3")
            conv(f"{enc}.out", f"{enc}.final_conv")
        conv("init", "init_conv")

        m = "update_block.encoder"
        self.look = up8(sd[f"{m}.convc1.weight"].shape[1])  # 4 levels x 81 lookups, padded to 328
        conv("convc1", f"{m}.convc1", cin=self.look)
        conv("convc2", f"{m}.convc2")
        self.convf1_w = sd[f"{m}.convf1.weight"].float().contiguous().to(dev)  # fp32 [K, 2, 7, 7]
        self.convf1_b = sd[f"{m}.convf1.bias"].float().contiguous().to(dev)
        conv("convf2", f"{m}.convf2")
        w, b = sd[f"{m}.conv.weight"], sd[f"{m}.conv.bias"]
        self.motion = w.shape[0]  # 126 features, then the 2 flow channels
        put("mconv", *pad_out(w, b, up8(w.shape[0])))

        self.dw: list[dict[str, torch.Tensor]] = []
        for i in range(cfg.num_blocks):
            r = f"update_block.refine.{i}"
            self.dw.append(
                {
                    "w": rsc(sd[f"{r}.dwconv.weight"]).half().to(dev),
                    "b": sd[f"{r}.dwconv.bias"].half().to(dev),
                    "g": sd[f"{r}.norm.weight"].half().to(dev),
                    "be": sd[f"{r}.norm.bias"].half().to(dev),
                }
            )
            w1 = sd[f"{r}.pwconv1.weight"]  # [4 dim, C]
            put(f"mlp{i}", w1[:, :, None, None], sd[f"{r}.pwconv1.bias"])
            # final(x + gamma * (W2 g + b2)) = Wf x + (Wf diag(gamma) W2) g + Wf (gamma b2) + bf, as one conv on [x | g]
            wf, bf = sd[f"{r}.final.weight"][:, :, 0, 0], sd[f"{r}.final.bias"]
            gam, w2, b2 = sd[f"{r}.gamma"], sd[f"{r}.pwconv2.weight"], sd[f"{r}.pwconv2.bias"]
            put(f"tail{i}", torch.cat([wf, wf @ (gam[:, None] * w2)], 1)[:, :, None, None], wf @ (gam * b2) + bf)

        conv("fh1", "flow_head.0")
        self.fh2_w = half_weight(sd["flow_head.2.weight"][:2], dev)  # [2, 3, 3, 2 dim]: the flow (not the uncertainty)
        self.fh2_b = sd["flow_head.2.bias"][:2].half().to(dev)
        conv("up1", "upsample_weight.0")
        conv("up2", "upsample_weight.2")


class Engine(Convs):
    """The kernels forward pass of SEA-RAFT (`net.SEARAFT`)."""

    def __init__(
        self,
        sd: dict[str, torch.Tensor],
        cfg: Config,
        device: torch.device,
        k: CubinModule,
        iters: int,
    ) -> None:
        """Convert the weights; `k` is the loaded `raft_flow`."""
        if (cfg.dim, cfg.radius, cfg.levels) != (128, 4, 4):  # the shapes the kernels are built for
            raise ValueError(f"SEA-RAFT kernels need dim 128, radius 4, 4 levels; got {cfg}")
        super().__init__(device, Weights(sd, cfg, device), k)
        self.cfg, self.iters = cfg, iters
        self.fdim = 2 * cfg.dim  # feature channels
        self.xc = 3 * cfg.dim  # ConvNeXt block input: [hidden | context | motion | flow]
        self.wide = self.xc + self.W.w["mlp0"].shape[0]  # + the MLP hidden layer

    # ---- encoders
    def encoder(self, x: S, enc: str) -> S:
        """[H, W, 8] fp16 input -> [H / 8, W / 8, 256] (ResNet stages and the 1 x 1 output conv)."""
        x = self.conv(x, f"{enc}.stem", RELU, 2)
        for li, n in enumerate(self.cfg.blocks, 1):
            for j in range(n):
                name = f"{enc}.layer{li}.{j}"
                stride = 2 if li > 1 and j == 0 else 1
                r = self.conv(x, name + ".ds", 0, stride) if name + ".ds" in self.W.w else x
                y = self.conv(x, name + ".c1", RELU, stride)
                # The epilogue reads each residual vector before replacing that vector.
                x = self.conv(y, name + ".c2", RELU, out=r, r=r)
                del r, y
        return self.conv(x, f"{enc}.out")

    def _input(self, *images: torch.Tensor) -> S:
        """float32 `[3, H, W]` images -> fp16 NHWC with their channels side by side, zero-padded to 8."""
        _, h, w = images[0].shape
        x = torch.zeros(h, w, 8, device=self.device, dtype=torch.half)
        for i, img in enumerate(images):
            x[:, :, 3 * i : 3 * i + 3] = img.permute(1, 2, 0)
        return S(x)

    # ---- update loop
    def flow_head(self, L: dict[str, Any]) -> None:
        """coords += flow_head(hidden)[:2] (fp16-rounded delta)."""
        fh = self.conv(S(L["h"]), "fh1", RELU, out=S(L["fh"]))
        self.k.launch("flow_head_out_256", ((L["p8"] * 32 + 255) // 256, 1, 1), (256, 1, 1), fh.buf, L["h8"],
                      L["w8"], self.W.fh2_w, self.W.fh2_b, L["coords"])  # fmt: skip

    def motion(self, L: dict[str, Any]) -> None:
        k, W = self.k, self.W
        h8, w8, p = L["h8"], L["w8"], L["p8"]
        A, M = L["A"], L["M"]
        raft_flow.corr_lookup(k, "corr_tile_c256_r4", L["f1"], L["pyr"], h8, w8, L["coords"], L["look"], W.look,
                              1.0 / math.sqrt(self.fdim))  # fmt: skip
        c1 = self.conv(S(L["look"]), "convc1", RELU, out=S(L["c1"]))
        nc = W.w["convc2"].shape[0]
        self.conv(c1, "convc2", RELU, out=S(M, 0, nc))
        kf = W.convf1_w.shape[0]
        grid = ((w8 + 15) // 16, (h8 + 15) // 16, kf // 64)
        k.launch("convflow1", grid, (16, 16, 1), L["coords"], h8, w8, W.convf1_w, W.convf1_b, L["fl1"], kf)
        self.conv(S(L["fl1"]), "convf2", RELU, out=S(M, nc, M.shape[2] - nc))
        cx = 2 * self.cfg.dim  # motion features start after hidden and context
        self.conv(S(M), "mconv", RELU, out=S(A, cx, W.w["mconv"].shape[0]))
        k.launch("write_flow", *linear(p), L["coords"], w8, p, A.data_ptr() + 2 * (cx + W.motion), 0, A.shape[2], 2)

    def refine(self, L: dict[str, Any], i: int) -> None:
        """ConvNeXt block i: hidden <- block([hidden | context | motion | flow])."""
        A, d = L["A"], self.W.dw[i]
        x = dwconv(A[None, :, :, : self.xc].permute(0, 3, 1, 2), d["w"], d["b"], padding=(3, 3))
        x = torch_ln.norm_rows(x[0].permute(1, 2, 0), d["g"], d["be"], LN_EPS)
        self.conv(S(x), f"mlp{i}", GELU, out=S(A, self.xc, self.wide - self.xc))
        self.conv(S(A), f"tail{i}", out=S(L["h"]))
        A[:, :, : self.cfg.dim].copy_(L["h"])

    # ---- full pass
    @torch.inference_mode()
    def __call__(self, image1: torch.Tensor, image2: torch.Tensor) -> torch.Tensor:
        """image1, image2: float32 `[B, 3, H, W]` in [-1, 1], H and W multiples of 8. Returns float32 `[B, 2, H, W]`.

        One pair at a time: the pass is GPU-bound from KITTI sizes up, so batching would only add memory.
        """
        with torch.cuda.device(self.device):
            return torch.stack([self._run(a.contiguous(), b.contiguous()) for a, b in zip(image1, image2, strict=True)])

    def _check(self, image1: torch.Tensor, image2: torch.Tensor) -> tuple[int, int]:
        """(H, W) of a pair the kernels can take; they trust the shapes, so anything else is refused here."""
        if image1.shape != image2.shape or image1.dim() != 3 or image1.shape[0] != 3:
            raise ValueError(f"need two [3, H, W] images, got {tuple(image1.shape)} and {tuple(image2.shape)}")
        if image1.dtype != torch.float32 or image2.dtype != torch.float32:
            raise ValueError(f"need float32 images, got {image1.dtype} and {image2.dtype}")
        _, hh, ww = image1.shape
        cells = 1 << (self.cfg.levels - 1)  # 1/8 cells one cell of the coarsest pyramid level covers
        if hh % 8 or ww % 8 or hh < 8 * cells or ww < 8 * cells:
            raise ValueError(f"need H and W as multiples of 8 of at least {8 * cells} px, got {hh}x{ww}")
        return hh, ww

    def adjacent(self, frames: Iterable[torch.Tensor]) -> Iterator[torch.Tensor]:
        """Flow of successive prepared frames. Keep one independent feature map inside this call."""
        previous: list[S] = []
        for a, b in pairwise(frames):
            yield self._run(a[0].contiguous(), b[0].contiguous(), previous)

    def _run(self, image1: torch.Tensor, image2: torch.Tensor, previous: list[S] | None = None) -> torch.Tensor:
        k, W, dim = self.k, self.W, self.cfg.dim
        hh, ww = self._check(image1, image2)
        h8, w8 = hh // 8, ww // 8
        p = h8 * w8

        # Keep the compact context features during feature encoding; allocate the recurrent state afterwards.
        context = self.encoder(self._input(image1, image2), "cnet")
        f1 = previous.pop() if previous else self.encoder(self._input(image1), "fnet")
        pyr = [self.encoder(self._input(image2), "fnet")]
        if previous is not None:
            previous.append(pyr[0])
        A = self._new(h8, w8, self.wide)
        self.conv(context, "init", out=S(A, 0, 2 * dim))
        del context
        for _ in range(self.cfg.levels - 1):
            src = pyr[-1]
            dst = S(self._new(src.h // 2, src.w // 2, self.fdim))
            k.launch("avgpool2", *linear(dst.p * self.fdim // 8), src.buf, src.h, src.w, dst.buf, dst.h, dst.w,
                     self.fdim)  # fmt: skip
            pyr.append(dst)

        coords = torch.empty(p, 2, device=self.device, dtype=torch.float32)
        k.launch("init_coords", *linear(p), coords, w8, p)
        L: dict[str, Any] = {
            "h8": h8, "w8": w8, "p8": p, "A": A, "coords": coords, "f1": f1.buf, "pyr": [s.buf for s in pyr],
            "look": self._new(h8, w8, W.look), "c1": self._new(h8, w8, W.w["convc1"].shape[0]),
            "M": self._new(h8, w8, W.w["mconv"].shape[1]), "fl1": self._new(h8, w8, W.convf1_w.shape[0]),
            "fh": self._new(h8, w8, W.w["fh1"].shape[0]),
            "h": A[:, :, :dim].contiguous(),
        }  # fmt: skip
        self.flow_head(L)  # iteration 0: the regressed initial flow
        for _ in range(self.iters):
            self.motion(L)
            for i in range(self.cfg.num_blocks):
                self.refine(L, i)
            self.flow_head(L)
        hstate = L["h"]
        del L, A, pyr, f1

        out = torch.empty(2, hh, ww, device=self.device, dtype=torch.float32)
        m2 = self.conv(self.conv(S(hstate), "up1", RELU), "up2")  # the 0.25 scale is in upsample_convex
        k.launch("upsample_convex", *linear(hh * ww), coords, m2.buf, h8, w8, out)
        return out
