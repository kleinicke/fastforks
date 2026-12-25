"""Training-free anomaly inspection: a memory bank of patch features of a few normal images (PatchCore, AnomalyDINO).

```python
from fastforks.features import anomaly

bank = anomaly.fit(["good1.jpg", "good2.jpg", "good3.jpg"])  # DINOv2 patch features of the normal images
r = bank.score("new.jpg")
r.heatmap  # [H, W] float32 in pixels of the image: distance of every pixel's patch to the closest normal patch
r.score  # image anomaly score (mean of the highest 1 % of the patch distances)
bank.threshold  # the highest score of a normal image against the others, `None` for one image
bank.save("bottle.safetensors"); bank = anomaly.load("bottle.safetensors")
```

Nothing is trained. `fit` runs the features model on the normal images (at the size of the first one, shorter side
`size`; a bank scores images of that aspect), L2-normalises every patch feature and keeps them as the bank
(optionally cut to `coreset` patches by greedy k-center selection on a random projection, as PatchCore, or at
random). A patch of a new image scores its Euclidean distance to the closest bank patch (exact, on the GPU, in
chunks); the distance map is blurred (Gaussian) and resized to the image. The image score is the mean of the highest
`topk` share of the patch distances (`topk` tiny: the maximum, PatchCore's score).

The method follows PatchCore (Roth et al., CVPR 2022; code Apache-2.0 in anomalib, ideas only) and AnomalyDINO (Damm
et al., 2024: DINOv2 patch features, nearest-neighbour distance, top-1 % mean) and is our own short PyTorch code. The
licence of the bank is the licence of the features model (DINOv2: Apache-2.0 code and weights; DINOv3: its own
licence, `features.model_card(id)`).
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from fastforks._core.errors import InputError
from fastforks._core.image import to_rgb_batch
from fastforks._core.lazy import lazy
from fastforks._core.outputs import short_repr
from fastforks.features._api import network_size

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import torch
    import torch.nn.functional as tf

    from fastforks._core.image import ImageLike
    from fastforks.features._api import FeaturesModel
else:
    torch = lazy("torch")
    tf = lazy("torch.nn.functional")

__all__ = ["Anomaly", "AnomalyBank", "fit", "load"]

DEFAULT_MODEL = "dinov2-vits14"
"""Features of `fit`: DINOv2 ViT-S/14 (Apache-2.0 code and weights)."""
_CHUNK = 1 << 26  # elements of one distance block (256 MB float32)
_FOLDS = 5  # `threshold` with a coreset: groups of images left out in turn (each selects a coreset: seconds)
_PROJECTION = 128  # random projection dimension of the greedy k-center selection


@dataclass(frozen=True, repr=False)
class Anomaly:
    """Where and how much an image differs from the normal images.

    Attributes:
        heatmap: `[H, W]` float32 in pixels of the image: blurred distance to the closest normal patch (cosine-
            normalised features: 0 identical, at most 2).
        score: Image anomaly score (the mean of the highest `topk` share of the patch distances).
        patches: `[h, w]` float32 distance of every patch (before blur and resize).
        seconds: Time per stage (`features`, `search`).
    """

    heatmap: torch.Tensor
    score: float
    patches: torch.Tensor
    seconds: dict[str, float] = field(default_factory=dict)

    __repr__ = short_repr


@dataclass(frozen=True, repr=False)
class AnomalyBank:
    """Patch features of the normal images and the model that makes them.

    Attributes:
        features: `[M, C]` float32 L2-normalised patch features (on the model's device).
        model: The features model id.
        size: `(height, width)` of the network input every image is resized to.
        layers: `hidden_states` indices the features come from, `()` for the model's last features.
        shots: Number of normal images.
        patches: Patches of all normal images before the coreset (`M` after).
        threshold: The highest leave-one-out image score of a normal image (its patches against the other images'),
            `None` for a single normal image. Scores above it are unlike every normal image seen.
        topk: Share of the highest patch distances the image score averages.
        blur: Sigma in pixels of the network input of the Gaussian blur of the heat map.
    """

    features: torch.Tensor
    model: str
    size: tuple[int, int]
    layers: tuple[int, ...]
    shots: int
    patches: int
    threshold: float | None
    topk: float = 0.01
    blur: float = 4.0
    _net: FeaturesModel | None = field(default=None, repr=False, compare=False)

    __repr__ = short_repr

    def score(self, image: ImageLike) -> Anomaly:
        """Heat map and image score of one image (any size; it is resized to the bank's network input).

        Raises:
            InputError: A batch of images (pass one at a time).
        """
        t0 = time.perf_counter()
        x = to_rgb_batch(image, self.features.device)
        if x.shape[0] != 1:
            msg = f"score takes one image, got a batch of {x.shape[0]}"
            raise InputError(msg)
        q = _patch_features(self._model(), x, self.size, self.layers)[0]  # [h*w, C]
        dev = self.features.device
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        d = _nearest(q, self.features)
        grid = (self.size[0] // self._model().stride, self.size[1] // self._model().stride)
        patches = d.view(grid)
        up = tf.interpolate(patches[None, None], self.size, mode="bilinear", align_corners=False)
        heat = _blur(up, self.blur)
        heat = tf.interpolate(heat, x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        return Anomaly(
            heat, _image_score(d, self.topk), patches, {"features": t1 - t0, "search": time.perf_counter() - t1}
        )

    def _model(self) -> FeaturesModel:
        if self._net is None:
            from fastforks import features  # noqa: PLC0415 - the package imports this module

            object.__setattr__(self, "_net", features.load(self.model, device=self.features.device))
        return self._net  # ty: ignore[invalid-return-type]

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the bank to a `.safetensors` file (features and the numbers `load` needs)."""
        from safetensors.torch import save_file  # noqa: PLC0415

        meta = {
            "model": self.model,
            "size": f"{self.size[0]},{self.size[1]}",
            "layers": ",".join(map(str, self.layers)),
            "shots": str(self.shots),
            "patches": str(self.patches),
            "threshold": "" if self.threshold is None else repr(self.threshold),
            "topk": repr(self.topk),
            "blur": repr(self.blur),
        }
        save_file({"features": self.features.cpu().contiguous()}, str(path), metadata=meta)


def load(path: str | os.PathLike[str], *, device: str | torch.device | None = None) -> AnomalyBank:
    """Read a bank written by `AnomalyBank.save`; the features model loads on the first `score`.

    Raises:
        InputError: The file is no bank.
    """
    from safetensors import safe_open  # noqa: PLC0415

    dev = _device(device)
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata() or {}
        if "features" not in f.keys() or "model" not in meta:  # noqa: SIM118 - safetensors' handle
            msg = f"{path}: not an anomaly bank (written by AnomalyBank.save)"
            raise InputError(msg)
        feats = f.get_tensor("features").to(dev)
    if not {"size", "layers", "shots", "patches", "threshold", "topk", "blur"} <= meta.keys():
        msg = f"{path}: not an anomaly bank (metadata incomplete)"
        raise InputError(msg)
    h, w = (int(v) for v in meta["size"].split(","))
    layers = tuple(int(v) for v in meta["layers"].split(",") if v)
    thr = float(meta["threshold"]) if meta["threshold"] else None
    return AnomalyBank(
        feats, meta["model"], (h, w), layers, int(meta["shots"]), int(meta["patches"]), thr,
        float(meta["topk"]), float(meta["blur"]),
    )  # fmt: skip


def fit(  # noqa: PLR0913 - the options of the method
    images: Sequence[ImageLike],
    *,
    model: str | FeaturesModel = DEFAULT_MODEL,
    size: int = 448,
    layers: Sequence[int] = (),
    coreset: float | None = None,
    method: Literal["greedy", "random"] = "greedy",
    topk: float = 0.01,
    blur: float = 4.0,
    seed: int = 0,
    mode: Literal["auto", "portable", "kernels"] = "auto",
    device: str | torch.device | None = None,
) -> AnomalyBank:
    """Build the memory bank from normal images (see the module docstring).

    Args:
        images: The normal images (paths, PIL, arrays, tensors), at least one, of one aspect ratio.
        model: A features model id (`features.list_models()`) or a loaded features model.
        size: Shorter side of the network input in pixels (of the first image; every image is resized to its
            network size). More: finer maps, slower; patches are 14 px (DINOv2) or 16 px (DINOv3).
        layers: `hidden_states` indices (HF: block i; negative from the end) whose patch features are joined; the
            default `()` is the model's last features. A middle block (8 of 12) finds texture defects better.
        coreset: Patches kept: a share in (0, 1) or a count; `None` keeps all (fine for a few images).
        method: `"greedy"`: k-center selection (PatchCore, covers the feature space); `"random"`.
        topk: Share of the highest patch distances the image score averages, in (0, 1].
        blur: Sigma of the heat map's Gaussian blur in pixels of the network input (0: none).
        seed: Of the random projection and the random subset.
        mode: Backend of the model.
        device: Of the model (default CUDA when there is one).

    Returns:
        The `AnomalyBank`.

    Raises:
        InputError: No image, options out of range, a coreset below one patch.
    """
    if isinstance(images, (str, os.PathLike)):
        msg = f"fit takes a list of images, got the single path {images!r}: pass [path]"
        raise InputError(msg)
    if len(images) == 0:
        msg = "fit needs at least one normal image"
        raise InputError(msg)
    if size < 28 or not 0 < topk <= 1 or blur < 0 or method not in {"greedy", "random"}:  # noqa: PLR2004
        msg = (
            f"need size >= 28, 0 < topk <= 1, blur >= 0 and method greedy / random, got {size!r}, {topk!r}, {blur!r},"
            f" {method!r}"
        )
        raise InputError(msg)
    if isinstance(model, str):
        from fastforks import features  # noqa: PLC0415 - the package imports this module

        dev = _device(device)
        net = features.load(model, mode=mode, device=dev)
    else:
        net = model
        dev = _device(device if device is not None else getattr(net, "device", None))
    name = net.variant.ref
    lay = tuple(layers)
    shape: tuple[int, int] | None = None
    parts = []
    for img in images:
        x = to_rgb_batch(img, dev)
        if shape is None:
            shape = network_size(*x.shape[-2:], size, net.stride)
        # a batch tensor holds several normal images; one image at a time: any aspect
        parts.extend(_patch_features(net, frame[None], shape, lay)[0] for frame in x)
    assert shape is not None  # noqa: S101
    bank = torch.cat(parts)
    total, shots = len(bank), len(parts)
    thin = None if coreset is None else lambda r: _coreset(r, coreset, method, seed)
    threshold = _leave_out(parts, topk, thin) if shots > 1 else None
    del parts
    if thin is not None:
        bank = thin(bank)
    return AnomalyBank(bank, name, shape, lay, shots, total, threshold, topk, blur, net)


def _device(device: str | torch.device | None) -> torch.device:
    return torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _patch_features(
    net: FeaturesModel, x: torch.Tensor, size: tuple[int, int], layers: tuple[int, ...]
) -> torch.Tensor:
    with torch.inference_mode():
        return _patch_features_(net, x, size, layers)


def _patch_features_(
    net: FeaturesModel, x: torch.Tensor, size: tuple[int, int], layers: tuple[int, ...]
) -> torch.Tensor:
    """`[B, h * w, C]` L2-normalised patch features (several layers: each normalised, then joined and renormalised)."""
    r = net(x, size=size, layers=layers)
    maps = [r.feature_map(i) for i in layers] if layers else [r.feature_map()]
    f = torch.cat([tf.normalize(m.flatten(-2).transpose(-1, -2).float(), dim=-1) for m in maps], dim=-1)
    return tf.normalize(f, dim=-1)


def _nearest(q: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
    """Euclidean distance `[N]` of every row of `q` to the closest row of `bank`, exact, in blocks."""
    step = max(1, _CHUNK // max(1, len(bank)))
    out = [torch.cdist(q[i : i + step], bank).amin(dim=1) for i in range(0, len(q), step)]
    return torch.cat(out)


def _image_score(d: torch.Tensor, topk: float) -> float:
    k = max(1, math.ceil(topk * d.numel()))
    return float(d.topk(k).values.mean())


def _leave_out(parts: list[torch.Tensor], topk: float, thin: Callable[[torch.Tensor], torch.Tensor] | None) -> float:
    """The highest image score of a normal image against the patches of the others (thinned like the bank).

    Every image is left out alone. With a coreset at most `_FOLDS` groups are, as each needs a selection of its own.
    """
    worst = 0.0
    folds = len(parts) if thin is None else min(len(parts), _FOLDS)
    for k in range(folds):
        rest = torch.cat([p for j, p in enumerate(parts) if j % folds != k])
        if thin is not None:
            rest = thin(rest)
        worst = max(worst, *(_image_score(_nearest(q, rest), topk) for q in parts[k::folds]))
    return worst


def _blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of `[1, 1, H, W]` (edges repeated)."""
    if sigma <= 0:
        return x
    r = max(1, math.ceil(3 * sigma))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k /= k.sum()
    x = tf.conv2d(tf.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return tf.conv2d(tf.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))


def _coreset(bank: torch.Tensor, coreset: float, method: str, seed: int) -> torch.Tensor:
    n = len(bank)
    keep = round(coreset * n) if isinstance(coreset, float) else int(coreset)
    if keep < 1 or (isinstance(coreset, float) and not 0 < coreset <= 1):
        msg = f"coreset must be a share in (0, 1] or a count >= 1, got {coreset!r}"
        raise InputError(msg)
    if keep >= n:
        return bank
    g = torch.Generator(device=bank.device).manual_seed(seed)
    if method == "random":
        return bank[torch.randperm(n, device=bank.device, generator=g)[:keep]]
    proj = bank
    if bank.shape[1] > _PROJECTION:  # Johnson-Lindenstrauss: the selection runs in a small space
        proj = bank @ torch.randn(bank.shape[1], _PROJECTION, device=bank.device, generator=g) / math.sqrt(_PROJECTION)
    idx = torch.empty(keep, dtype=torch.long, device=bank.device)
    idx[0] = torch.randint(n, (1,), device=bank.device, generator=g)[0]
    dist = torch.cdist(proj, proj[idx[:1]]).squeeze(1)
    for i in range(1, keep):
        idx[i] = dist.argmax()
        dist = torch.minimum(dist, torch.cdist(proj, proj[idx[i : i + 1]]).squeeze(1))
    return bank[idx]
