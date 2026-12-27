"""GeoCalib runners: the vendored network and its Levenberg-Marquardt camera fit.

The network (`net/geocalib.py`): SegNeXt's MSCAN encoder (`shared.mscan`), light Hamburger up / latitude heads; the
fit: `net/lm_optimizer.py`. The encoder is not folded: its folded biases and scales, rounded to fp16, would move the
focal length by 0.06 instead of 0.02 %.

Pre-processing as upstream `GeoCalib.calibrate`: the shorter side resized to `resize` (kornia: Gaussian antialiasing
blur, then bilinear), the result centre-cropped to multiples of `edge`; the fitted camera is mapped back to the input
image (`undo_scale_crop`).

Differences from upstream: the Hamburger heads' NMF starts from fixed bases (upstream draws new random bases per call:
results differ from run to run; the fixed ones are its draws after `torch.manual_seed(0)`, the same for every image of
a batch); the LM linear solve runs on the device (upstream copies each step's 3x3 systems to the CPU); the
uncertainties are standard deviations, computed on the device (upstream divides that of the field of view by sqrt(2)).

`portable`: plain PyTorch, the network in float32 or float16, the LM fit always in float32. `kernels`: the network in
float16 with fused convolutions (`fused_net.py`, `mscan.kernels`), the LM fit in the kernels of `pinhole_fit`; both
replay from one CUDA graph per input shape.
"""

from __future__ import annotations

import functools
import sys
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import load_strict
from fastforks._core.half import tf32_matmul
from fastforks._core.patch import override
from fastforks._core.runner import host
from fastforks._core.upload import device_tensor
from fastforks.calibration._runner import Forward, Runner
from fastforks.kernels import cudnn_hacc, cv_resample, pinhole_fit
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import GraphCache

from . import fused_net
from .host import resize_taps, uncertainties
from .net.geocalib import GeoCalib
from .net.gravity import Gravity
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.calibration._runner import Context

    from .net.camera import BaseCamera
    from .net.lm_optimizer import LMOptimizer
    from .net.modules import Hamburger
    from .net.perspective_fields import ImageGrid


def _resized(image: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Blur and resize in one product per axis: only the output's lines are computed, not a blurred full-size photo."""
    (ih, iw), device = image.shape[-2:], image.device
    return _axis(ih, h, device) @ (image.float() @ _axis(iw, w, device).T)  # width first: no copy of the photo


@functools.lru_cache(maxsize=16)
def _taps(n: int, target: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    columns, weights = resize_taps(n, target)
    return device_tensor(columns, device=device), device_tensor(weights, device=device)


def _tapped(image: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """`_resized` by a kernel that reads only the taps."""
    (ih, iw), device = image.shape[-2:], image.device
    return cv_resample.tapped(image, _taps(ih, h, device), _taps(iw, w, device))


def _axis(n: int, target: int, device: torch.device) -> torch.Tensor:
    """`host.resize_taps` as a `[target, n]` matrix on `device`."""
    columns, weights = resize_taps(n, target)
    m = torch.zeros((target, n), device=device)
    return m.scatter_(1, device_tensor(columns, device=device), device_tensor(weights, device=device))


def preprocess(
    image: torch.Tensor, side: int, edge: int, resize: Callable[[torch.Tensor, int, int], torch.Tensor] = _resized
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Upstream `ImagePreprocessor({"resize": side, "edge_divisible_by": edge})` on `[B, 3, H, W]`.

    Returns:
        `(network input, scales [2] (x, y), crop_pad [2] (x, y, <= 0))`, the last two on the image's device.
    """
    h, w = image.shape[-2:]
    aspect = w / h
    nh, nw = (side, int(side * aspect)) if aspect >= 1 else (int(side / aspect), side)
    x = resize(image, nh, nw)
    pw, ph = (nw // edge) * edge - nw, (nh // edge) * edge - nh  # fit_to_multiple(crop=True): pads <= 0
    left, top = pw // 2, ph // 2
    x = x[..., -top : nh + ph - top, -left : nw + pw - left]
    dev = image.device
    scales = device_tensor([nw / w, nh / h], dtype=torch.float32, device=dev)
    crop = device_tensor([float(pw), float(ph)], dtype=torch.float32, device=dev)
    return x, scales, crop


def _last_system(
    self: LMOptimizer,
    camera: BaseCamera,
    gravity: Gravity,
    *terms: Any,  # noqa: ANN401 - passed on
    grid: ImageGrid,
    **unused: None,
) -> dict[str, torch.Tensor]:
    """What `host.uncertainties` needs (upstream: the inverse and eigenvalues on the CPU)."""
    del unused
    hess = self.setup_system(camera, gravity, *terms, grid=grid)[1]
    upper = [hess[:, i, j] for i in range(3) for j in range(i, 3)]
    return {"hess": torch.stack(upper, -1), "tangent": gravity.J_update(spherical=True)}


def build(ctx: Context) -> GeoCalib:
    """The upstream network on the CPU in float32 with the variant's weights and fixed NMF bases (seed 0)."""
    net = GeoCalib(camera_model=ctx.params.camera_model)
    state = {k.replace(".dwconv.dwconv.", ".dwconv."): v for k, v in ctx.state_dict(key="model").items()}
    load_strict(net, state, f"{ctx.variant.ref} checkpoint")
    gen = torch.Generator().manual_seed(0)
    for ham in _hamburgers(net):  # upstream call order
        ham.bases = F.normalize(torch.rand(ham.bases.shape, generator=gen), dim=1)
    net.eval().requires_grad_(requires_grad=False)
    override(net.optimizer, _last_system, "estimate_uncertainty")
    return net


def _hamburgers(net: GeoCalib) -> list[Hamburger]:
    heads = net.perspective_decoder.up_head, net.perspective_decoder.latitude_head
    return [head.decoder.hamburger for head in heads]


class _GeoCalib(Runner):
    """Pre-processing, network, LM fit, camera of the input image."""

    Params = Params
    batch = None
    net: GeoCalib
    _resize = staticmethod(_resized)

    def _fields(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Up / latitude fields and confidences of the network input `x`."""
        raise NotImplementedError

    @host
    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Camera and gravity of `[B, 3, H, W]` RGB in `[0, 1]`."""
        p = self.ctx.params
        return self._calibrate(*preprocess(image, p.resize, p.edge, self._resize))

    def _calibrate(self, x: torch.Tensor, scales: torch.Tensor, crop: torch.Tensor) -> dict[str, torch.Tensor]:
        """Camera of the input image and gravity from the output of `preprocess`."""
        fields = self._fields(x)
        with torch.autocast(x.device.type, enabled=False):
            camera, gravity, hess, tangent = self._fit(fields, scales)
        camera = camera.undo_scale_crop({"scales": scales, "crop_pad": crop})
        result = {
            "intrinsics": camera.K,
            "gravity": gravity.vec3d,
            "roll": gravity.roll,
            "pitch": gravity.pitch,
            "vfov": camera.vfov,
        }
        result |= uncertainties(hess, tangent, gravity.vec3d, camera.vfov.sin())
        if "k1" in self.ctx.variant.outputs:
            result["k1"] = camera.k1
        return result

    def _fit(
        self, fields: dict[str, torch.Tensor], scales: torch.Tensor
    ) -> tuple[BaseCamera, Gravity, torch.Tensor, torch.Tensor]:
        """The LM fit of the fields (upstream `LMOptimizer.forward`), and `hess`, `tangent` of `uncertainties`."""
        out = self.net.optimizer({k: v.float() for k, v in fields.items()} | {"scales": scales})
        return out["camera"], out["gravity"], out["hess"], out["tangent"]

    def module(self) -> torch.nn.Module:
        """The network with its pre-processing and fit: `[B, 3, H, W]` in `[0, 1]` -> intrinsics `[B, 3, 3]`."""
        return Forward(self.net, lambda _net, image: self(image)["intrinsics"])


def _features(net: GeoCalib, x: torch.Tensor) -> dict[str, torch.Tensor]:
    # the encoder takes BGR in [0, 255]
    features = {"hl": net.backbone(x.flip(1) * 255.0), "ll": net.ll_enc({"image": x})["features"]}
    return net.perspective_decoder({"features": features})


class Portable(_GeoCalib):
    """Plain PyTorch: the network in float32 or float16, the LM fit in float32."""

    dtypes = ("float32", "float16")
    compiled_methods = ("_fields",)

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.dtype = getattr(torch, ctx.dtype)
        net = build(ctx)
        bases = [ham.bases for ham in _hamburgers(net)]
        self.net = net.to(ctx.device, self.dtype)
        for ham, b in zip(_hamburgers(net), bases, strict=True):  # the factorisation stays in float32
            ham.bases = b.to(ctx.device)

    def _fields(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return _features(self.net, x.to(self.dtype))


class Kernels(Portable):
    """float16 network with fused convolutions, the LM fit in kernels; a CUDA graph per input shape."""

    module = Runner.module  # the fused GEMMs are not exportable
    _resize = staticmethod(_tapped)

    def __init__(self, ctx: Context) -> None:
        """Build the fp16 network on our kernels, set up the graph cache."""
        super().__init__(ctx)  # the card's kernels dtype is float16
        cudnn_hacc.load(ctx.device)
        pinhole_fit.load(ctx.device)
        cv_resample.load(ctx.device)
        fused_net.fuse(self.net, ctx.device)
        after = cudnn_hacc.capture_after()
        self.graphs = (
            GraphCache(super()._calibrate, graphs=1, capture_after=after, capture_warmup=sys.platform != "linux")
            if ctx.params.cuda_graphs
            else None
        )

    @tf32_matmul()  # the NMF's products on the tensor cores, still float32 sums
    def _fields(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return _features(self.net, x.half().contiguous(memory_format=torch.channels_last))

    def _fit(
        self, fields: dict[str, torch.Tensor], scales: torch.Tensor
    ) -> tuple[BaseCamera, Gravity, torch.Tensor, torch.Tensor]:
        opt = self.net.optimizer
        confidences = fields["up_confidence"], fields["latitude_confidence"]
        focal, gravity, hess, tangent = pinhole_fit.fit_perspective(
            fields["up_field"], fields["latitude_field"], confidences, scales, opt.num_steps
        )
        b, _, h, w = fields["up_field"].shape
        size = torch.stack((focal.new_full((b,), w), focal.new_full((b,), h)), -1)
        camera = opt.camera_model(torch.cat((size, focal, size / 2), -1))
        return camera, Gravity(gravity), hess, tangent

    def _calibrate(self, x: torch.Tensor, scales: torch.Tensor, crop: torch.Tensor) -> dict[str, torch.Tensor]:
        out = None if self.graphs is None else self.graphs.run((x.device, tuple(x.shape)), x, scales, crop)
        return super()._calibrate(x, scales, crop) if out is None else out


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
GRAPH_RUNNERS = {  # `FASTFORKS_MLX_GRAPH=1`: the exported-graph translation the hand port replaced
    "portable_mlx": mlx_wrap.port(Portable, attrs=(), methods=("_fields",)),
}
