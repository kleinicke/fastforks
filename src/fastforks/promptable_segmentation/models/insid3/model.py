"""INSID3 runners: training-free in-context segmentation on the fastforks DINOv3 backbone.

Upstream (`models/insid3.py`): DINOv3 last-layer patch features of the references and the target at 1024 x 1024,
positional debiasing (projection off the top 500 left singular vectors of a black image's features), a reference
prototype, candidate patches by forward (prototype) and backward (nearest-neighbour vote) matching, average-linkage
clustering of the target patches (cosine distance, threshold 1 - tau), then seed selection and cluster aggregation.

Here the backbone is `fastforks.features` DINOv3 in the same mode (portable: SDPA fp16; kernels: the fastbb / dpt_fused
ViT), and the clustering runs on the device (`average_linkage`: reciprocal-nearest-neighbour merges, the same
dendrogram as upstream's scikit-learn on the CPU) until at most `HOST_TAIL` clusters remain, then on the host. The
per-cluster loops are scatter reductions.

`portable_mlx`: the backbone's patch features (resize, normalisation, the `features` DINOv3 MLX engine, unit length) are
written in MLX (`mlx_net`); the matching and the clustering stay on the host as above. `FASTFORKS_MLX_GRAPH=1` builds
the graph translation of `portable` (`GRAPH_RUNNERS`) instead.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np
import torch
import torch.nn.functional as F

from fastforks._core import registry
from fastforks._core.image import checked_ranges
from fastforks._core.mlx_cast import to_float32
from fastforks._core.model import load_variant
from fastforks._core.preprocess import mean_std
from fastforks._core.runner import host
from fastforks._core.upload import to_device
from fastforks.features._api import TASK, FeaturesModel
from fastforks.promptable_segmentation._runner import Forward, Runner
from fastforks.shared import mlx_wrap

if TYPE_CHECKING:
    from fastforks._core.cards import Dtype
    from fastforks.promptable_segmentation._runner import Context

PREFIX = 5  # fixed: DINOv3 cls + 4 register tokens in front of the patch grid
HALF = 0.5  # fixed: upstream's threshold of resized binary masks
# Clusters below which the merge rounds continue in numpy: a GPU round costs about 15 launches, a host sync and an
# upload whatever its size, a numpy round on a 256 x 256 float64 matrix a fraction of a millisecond (4096 patches:
# 34 rounds; RTX 5060 Ti, Windows: 43.5 -> 21.7 ms). The labels do not depend on it.
HOST_TAIL = 256  # fixed: a speed threshold, not the architecture
MLX_CACHE_MB = 256  # fixed: MLX buffer cache the hand network asks for (warm embed, 512 px: fp32 128 MB +7%, 256 +2.7%)


@dataclass(frozen=True)
class Params:
    """Variant `params`."""

    encoder: str  # fastforks.features DINOv3 id
    image_size: int  # square network input (upstream 1024)
    svd_components: int  # positional subspace size (upstream 500)
    tau: float  # clustering similarity threshold (upstream 0.6)
    merge_threshold: float  # cluster aggregation threshold (upstream 0.2)


def average_linkage(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """Average-linkage agglomerative clustering of unit rows `x` `[N, C]` under cosine distance, cut at `threshold`.

    Clusters merge while their average distance is below `threshold` (scikit-learn's `distance_threshold`). Average
    linkage is reducible, so merging every reciprocal-nearest-neighbour pair of a round at once gives the dendrogram of
    the sequential algorithm (up to ties); distances are float64 as scikit-learn's.

    Returns:
        `[N]` int64 labels `0 .. K-1` (numbered by first point).
    """
    if x.device.type == "mps":  # float64: on the CPU (MPS has none)
        return average_linkage(x.cpu(), threshold).to(x.device)
    n = x.shape[0]
    dev = x.device
    d = (1.0 - (x @ x.T).clamp(-1, 1)).double()
    d.fill_diagonal_(math.inf)
    # the bookkeeping on the host: original representative of each row of `d`, cluster sizes, representative of each
    # point; the device does only the dense row / column work of a round (one copy each way per round)
    ids, size, owner = np.arange(n), np.ones(n), np.arange(n)
    while d.shape[0] > 1:
        m = d.shape[0]
        if m <= HOST_TAIL:  # small: the rest of the rounds in numpy
            owner = _merge_rounds(d.cpu().numpy(), ids, size, owner, threshold)
            break
        nn_d, nn = d.min(1)
        host = torch.cat((nn_d, nn.double())).cpu().numpy()  # one host sync; indices < 2**53 are exact in float64
        merge = _merge_plan(host[:m], host[m:].astype(np.int64), size, threshold)
        if merge is None:
            break
        i, j, a, b = merge
        keep = np.ones(m, dtype=bool)
        keep[j] = False
        idx = to_device(torch.from_numpy(np.concatenate((i, j, np.flatnonzero(keep)))), dev)
        ab = to_device(torch.from_numpy(np.stack((a, b))), dev)
        ti, tj, rows, ta, tb = idx[: i.size], idx[i.size : 2 * i.size], idx[2 * i.size :], ab[0], ab[1]
        # Lance-Williams: rows of the merged clusters, then their columns (fixes merged-merged entries too)
        d.index_copy_(0, ti, ta[:, None] * d.index_select(0, ti) + tb[:, None] * d.index_select(0, tj))
        d.index_copy_(1, ti, d.index_select(1, ti) * ta + d.index_select(1, tj) * tb)
        d = d.index_select(0, rows).index_select(1, rows)
        ids, size, owner = _merged((ids, size, owner), i, j, keep)
    return torch.unique(torch.from_numpy(owner), return_inverse=True)[1].to(dev)


def _merge_plan(
    nn_d: np.ndarray, nn: np.ndarray, size: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """The merges of a round: mutual nearest-neighbour rows `i < j` closer than `threshold`, and their row weights."""
    r = np.arange(nn.shape[0])
    i = np.flatnonzero((nn[nn] == r) & (r < nn) & (nn_d < threshold))
    if i.size == 0:
        return None
    j = nn[i]
    a = size[i] / (size[i] + size[j])
    return i, j, a, 1.0 - a


_State = tuple[np.ndarray, np.ndarray, np.ndarray]  # ids, size, owner


def _merged(state: _State, i: np.ndarray, j: np.ndarray, keep: np.ndarray) -> _State:
    """The bookkeeping after merging rows `j` into rows `i`: `ids` and `size` of the rows kept, `owner` relabelled."""
    ids, size, owner = state
    size = size.copy()
    size[i] += size[j]
    remap = np.arange(owner.shape[0])
    remap[ids[j]] = ids[i]
    return ids[keep], size[keep], remap[owner]


def _merge_rounds(d: np.ndarray, ids: np.ndarray, size: np.ndarray, owner: np.ndarray, threshold: float) -> np.ndarray:
    """`average_linkage`'s merge rounds in numpy, from a state of its loop; returns `owner`.

    The same float64 operations, so the same merges (argmin returns the first minimum, as torch's `min`).
    """
    while d.shape[0] > 1:
        m = d.shape[0]
        nn = d.argmin(1)
        merge = _merge_plan(d[np.arange(m), nn], nn, size, threshold)
        if merge is None:
            break
        i, j, a, b = merge
        d[i] = a[:, None] * d[i] + b[:, None] * d[j]
        d[:, i] = d[:, i] * a + d[:, j] * b
        keep = np.ones(m, dtype=bool)
        keep[j] = False
        d = d[np.ix_(keep, keep)]
        ids, size, owner = _merged((ids, size, owner), i, j, keep)
    return owner


def _downsample_mask(mask: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Upstream `downsample_mask`: `[1, 1, H, W]` binary -> `[h, w]` bool, never empty for a non-empty mask."""
    down = F.interpolate(mask.float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0] > HALF
    if not down.any():
        down = F.interpolate(mask.float(), size=(h, w), mode="nearest")[0, 0] > HALF
        if not down.any() and mask.any():
            centre = torch.argwhere(mask[0, 0]).float().mean(0) / (mask.shape[-1] // w)
            down[int(centre[0]), int(centre[1])] = True
    return down


def _counts(labels: torch.Tensor, k: int, where: torch.Tensor | None = None) -> torch.Tensor:
    """`torch.bincount(labels[where], minlength=k)` for labels in `[0, k)`, without the host syncs on CUDA."""
    ones = torch.ones_like(labels) if where is None else where.long()
    return torch.zeros(k, dtype=torch.long, device=labels.device).index_add_(0, labels, ones)


def _cluster_means(x: torch.Tensor, labels: torch.Tensor, k: int) -> torch.Tensor:
    """Per-cluster means `[K, C]` of rows `x` `[N, C]`."""
    s = torch.zeros(k, x.shape[1], device=x.device, dtype=x.dtype).index_add_(0, labels, x)
    return s / _counts(labels, k).clamp_min(1)[:, None].to(x.dtype)


class Portable(Runner):
    """`fastforks.features` DINOv3 portable (SDPA, fp16 on CUDA); clustering and matching in float32 on the device."""

    dtypes = ("float32", "float16")
    batch = None
    Params = Params
    prompts = frozenset({"reference"})
    compiled_methods = ("embed",)
    encoder_mode: ClassVar[Literal["portable", "kernels"]] = "portable"

    def __init__(self, ctx: Context) -> None:
        """Estimate the positional subspace with a float32 backbone, then build the backbone of the mode.

        The subspace is float32 as upstream's (built outside its autocast): its trailing singular vectors are nearly
        degenerate, so fp16 features of the black image rotate them (similarity off by ~0.05). The checkpoint is
        read and moved to the device once; both backbones are built from that copy, the second while the first embeds.
        """
        super().__init__(ctx)
        p = ctx.params
        self.size = (p.image_size, p.image_size)
        card, variant = registry.resolve(TASK, p.encoder)
        path = ctx.weights()[0]
        state = {k: v.to(ctx.device) for k, v in ctx.state_dict(strip="").items()}
        encoder = functools.partial(
            load_variant,
            TASK,
            card,
            variant,
            FeaturesModel,
            device=ctx.device,
            weights=path,
            state=state,
        )
        fp32 = self.encoder_mode == "portable" and ctx.dtype == "float32"
        self.encoder = encoder(mode="portable", dtype="float32")  # assigned the device checkpoint, no copy
        e = self.embed(torch.zeros(1, 3, *self.size, device=ctx.device))["features"][0].flatten(1)  # [C, N] unit
        if not fp32:  # built on the CPU while the device still runs the float32 embed
            self.encoder = encoder(mode=self.encoder_mode, dtype=ctx.dtype if self.encoder_mode == "portable" else None)
        del state
        z = e - e.mean(1, keepdim=True)
        on_cpu = z.device.type == "mps"  # MPS runs an SVD this size on the CPU anyway, with a warning
        u = torch.linalg.svd(z.cpu() if on_cpu else z, full_matrices=False)[0][:, : p.svd_components].to(z.device)
        self.p_perp = torch.eye(u.shape[0], device=ctx.device) - u @ u.T

    def embed(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Unit last-layer patch features `[B, C, h, w]` at `image_size` x `image_size` (upstream's square resize)."""
        with checked_ranges():  # the core checked the pixel range
            tokens = self.encoder(image, size=self.size).last_hidden_state.reshape(image.shape[0], -1, self.hidden)
        h, w = self.size[0] // 16, self.size[1] // 16
        f = to_float32(tokens[:, PREFIX:]).transpose(1, 2).reshape(image.shape[0], -1, h, w)  # norm: no fp16 overflow
        return {"features": F.normalize(f, dim=1)}

    @property
    def hidden(self) -> int:
        """Backbone width."""
        return self.encoder.hidden_size

    def _debias(self, f: torch.Tensor) -> torch.Tensor:
        b, c, h, w = f.shape
        return F.normalize((self.p_perp @ f.reshape(b, c, h * w)).reshape(b, c, h, w), dim=1)

    @host
    def segment_reference(
        self, target: torch.Tensor, references: torch.Tensor, masks: list[torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Target mask `[h, w]` bool at the patch grid, and each patch's similarity to the reference prototype.

        Args:
            target: `embed` features of the target `[1, C, h, w]`.
            references: `embed` features of the references `[S, C, h, w]`.
            masks: Per reference `[H_s, W_s]` bool (any size; resized to `image_size` with nearest as upstream).
        """
        _, c, h, w = target.shape
        s = references.shape[0]
        deb = self._debias(torch.cat([references, target]))
        ref_deb, tgt_deb, tgt = deb[:s], deb[s], target[0]
        sq = [F.interpolate(m[None, None].float(), size=self.size, mode="nearest") > HALF for m in masks]
        small = [_downsample_mask(m, h, w) for m in sq]
        protos = [ref_deb[i][:, small[i]].mean(1) for i in range(s) if small[i].any()]
        tgt_deb_flat = tgt_deb.reshape(c, -1)  # [C, N]
        if not protos:  # every reference mask is empty
            return {
                "masks": torch.zeros(h, w, dtype=torch.bool, device=target.device),
                "similarity": target.new_zeros(h, w),
            }
        proto = F.normalize(torch.stack(protos).mean(0), dim=0)  # [C]
        fg_sim = proto @ tgt_deb_flat  # [N]
        out = {"similarity": fg_sim.reshape(h, w)}
        forward = fg_sim > 0
        if not forward.any():
            forward = fg_sim > torch.quantile(fg_sim, 0.9)
        votes = torch.zeros(h * w, dtype=torch.int32, device=target.device)
        for i in range(s):  # backward: the target patch's nearest reference patch lies in the mask
            best = (ref_deb[i].reshape(c, -1).T @ tgt_deb_flat).argmax(0)
            votes += small[i].reshape(-1)[best].to(torch.int32)
        candidate = forward & (votes >= math.ceil(s / 2))
        if not candidate.any():
            return out | {"masks": candidate.reshape(h, w)}
        tgt_flat = tgt.reshape(c, -1).T  # [N, C]
        labels = average_linkage(tgt_flat, 1.0 - self.ctx.params.tau)
        k = int(labels.max()) + 1
        protos_deb = F.normalize(_cluster_means(tgt_deb_flat.T, labels, k), dim=1)
        protos_orig = F.normalize(_cluster_means(tgt_flat, labels, k), dim=1)
        counts = _counts(labels, k).float()
        matched = _counts(labels, k, candidate).float()
        area = matched / counts
        cross_matched = (protos_deb @ proto).masked_fill(matched == 0, -math.inf)
        seed = int(cross_matched.argmax())  # the matched cluster closest to the reference (first on ties)
        intra = protos_orig @ protos_orig[seed]
        cross = _cluster_means(fg_sim[:, None], labels, k)[:, 0]
        area[seed] = 1.0
        score = cross * intra * area
        return out | {"masks": (score[labels] > self.ctx.params.merge_threshold).reshape(h, w)}

    def predict(self, *_args: object, **_kwargs: object) -> dict[str, torch.Tensor]:
        """Not a point / box model."""
        msg = "INSID3 takes reference images and masks"
        raise NotImplementedError(msg)

    def upsample(self, pred_masks: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """Feature-resolution masks `[..., h, w]` (bool or float) -> bool at `size` (upstream: bilinear > 0.5)."""
        lead = pred_masks.shape[:-2]
        x = pred_masks.float().reshape(-1, 1, *pred_masks.shape[-2:])
        return (F.interpolate(x, size=size, mode="bilinear", align_corners=False) > HALF).reshape(*lead, *size)

    def module(self) -> torch.nn.Module:
        """The backbone (`fastforks.features` portable module): normalised `[B, 3, h, w]` -> `last_hidden_state`."""
        net = self.encoder._runner.module()  # noqa: SLF001 - the backbone model's own export module
        return Forward(net, lambda n, image: n(image), output_names=("last_hidden_state",))

    def networks(self) -> tuple[torch.nn.Module, ...]:
        """The backbone's networks."""
        return self.encoder._runner.networks()  # noqa: SLF001


class Kernels(Portable):
    """`fastforks.features` DINOv3 kernels (fastbb flash attention, dpt_fused fp16-accumulate GEMMs)."""

    encoder_mode = "kernels"

    def module(self) -> torch.nn.Module:
        """Kernels export nothing."""
        raise NotImplementedError


class _MlxPortable(Portable):
    """Apple MLX: the DINOv3 patch features in MLX (`mlx_net`); the matching and the clustering as `Portable` (host).

    The backbone is the `features` family's DINOv3 MLX engine (its own conversion cache entry); the positional
    projector comes from this family's cache entry (float32 in both run dtypes), so a warm load builds nothing: no
    float32 backbone, no SVD, no PyTorch network.
    """

    module = Runner.module  # the MLX network is not exportable

    def __init__(self, ctx: Context) -> None:
        """The features engine in the run dtype, the cached positional projector (a miss: float32 engine + SVD)."""
        Runner.__init__(self, ctx)
        from fastforks._core.mlx import converted, mx, request_cache  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        p = ctx.params
        self.size = (p.image_size, p.image_size)
        card, variant = registry.resolve(TASK, p.encoder)
        norm = mean_std(variant.io)
        if norm is None:
            msg = f"insid3: the MLX runner normalises with a mean / std, the backbone's card has {variant.io.input!r}"
            raise ValueError(msg)

        def backbone(dtype: Dtype) -> mlx_net.MlxInsid3:
            enc = load_variant(TASK, card, variant, FeaturesModel, mode="portable", device="mlx", dtype=dtype)
            return mlx_net.MlxInsid3(enc._runner.engine, self.size, norm, variant.io.interpolation)  # noqa: SLF001  # ty: ignore[unresolved-attribute] - the features MLX runner's

        self.mlx = backbone(ctx.dtype)

        def build() -> dict[str, Any]:
            net = self.mlx if ctx.dtype == "float32" else backbone("float32")
            return {"p_perp": mx.array(mlx_net.positional_projector(net, p.svd_components))}

        layout = f"{mlx_net.LAYOUT}-k{p.svd_components}-s{p.image_size}"
        arrays = converted(ctx, layout, build, dtype=ctx.dtype, fp32=("p_perp",))
        self.p_perp = torch.from_numpy(np.array(arrays["p_perp"], dtype=np.float32))
        request_cache(self, MLX_CACHE_MB)

    def embed(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Unit last-layer patch features `[B, C, h, w]` at `image_size` x `image_size`."""
        return {"features": self.mlx.embed(image)}

    @property
    def hidden(self) -> int:
        """Backbone width."""
        return self.mlx.engine.cfg.hidden_size

    def networks(self) -> tuple[torch.nn.Module, ...]:
        """No PyTorch network: every weight lives on MLX."""
        return ()


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
    "portable_mlx": _MlxPortable,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaces
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable, attrs=(), methods=("embed",), net_attr="encoder")}
