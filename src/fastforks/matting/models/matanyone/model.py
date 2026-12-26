"""MatAnyone runners: the network of pq-yang/MatAnyone and `InferenceCore.process_video`'s loop.

`process_video` closes the first-frame mask (`gen_dilate` then `gen_erosion`: cv2 dilate / erode with a 10 x 10
elliptical kernel; `close_mask` here, the same pixels), prepends 10 copies of frame 0 (warm-up: each predicts as a
first frame and replaces the memory), then steps through the video with the memory of `InferenceCore` (one object,
working memory every 5th frame, top-30 readout); the alpha of each real frame is the matting channel of the step's
output. Upstream runs it under CUDA fp16 autocast with fp32 regions inside; `portable` float16 does the same, float32
runs without autocast. An image is a one-frame video (with the warm-up).

The memory readout runs in query chunks (`_read`): upstream's full similarity maps (several per frame, 1 GB each at
1080p with five memory frames) never exist, and the allocator keeps no growing set of them.

Upstream's `encode_image` moves the normalisation buffers to the default device (CUDA if there is one) on every call;
here it uses the buffers where the network is (`_encode_image`). The network is built without ImageNet weights
(upstream's `pretrained_resnet` default downloads them before the checkpoint replaces them).
"""

from __future__ import annotations

import contextlib
import functools
import itertools
import math
import weakref
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import load_strict
from fastforks._core.decoder_ops import area_pool, up2_proj, up2_skip
from fastforks._core.mlx_cast import to_float32, to_run_dtype
from fastforks._core.patch import base_type, override
from fastforks._core.runner import host
from fastforks._core.upload import to_device
from fastforks._optimize import conv_ops
from fastforks.kernels import cudnn_hacc, head_conv, image_normalize, seg_up, topk_readout
from fastforks.kernels.cudnn_hacc import module_conv
from fastforks.matting._runner import Runner
from fastforks.shared import mlx_wrap
from fastforks.shared.bn_fold import fold_batchnorms, fold_bn
from fastforks.shared.cuda_graphs import GraphCache, SmallShapeGraphs, graph_tile

from .net.inference.image_feature_store import ImageFeatureStore
from .net.inference.inference_core import InferenceCore
from .net.inference.memory_manager import MemoryManager
from .net.model.big_modules import MaskDecoder, UncertPred
from .net.model.channel_attn import CAResBlock
from .net.model.group_modules import GConv2d, GroupResBlock
from .net.model.matanyone import MatAnyone
from .net.model.modules import DecoderFeatureProcessor, MaskUpsampleBlock, SensoryUpdater_fullscale, _recurrent_update
from .net.model.transformer.positional_encoding import PositionalEncoding
from .net.model.transformer.transformer_layers import PixelFFN
from .net.model.utils.resnet import BasicBlock, Bottleneck
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterator, Sequence

    from fastforks.matting._runner import Context


_PE3 = {"add_pe_to_qkv": [True, True, False]}
CONFIG = {  # eval_matanyone_config.yaml + model/base.yaml at the pinned commit (inference keys)
    "mem_every": 5, "max_mem_frames": 5, "use_long_term": False, "top_k": 30, "stagger_updates": 5,
    "chunk_size": -1, "save_aux": False, "max_internal_size": -1, "flip_aug": False,
    "long_term": {
        "count_usage": True, "max_mem_frames": 10, "min_mem_frames": 5, "num_prototypes": 128,
        "max_num_tokens": 10000, "buffer_tokens": 2000,
    },
    "model": {
        "pretrained_resnet": False,  # fastforks: upstream's getattr default True downloads ImageNet weights
        "pixel_mean": [0.485, 0.456, 0.406], "pixel_std": [0.229, 0.224, 0.225],
        "pixel_dim": 256, "key_dim": 64, "value_dim": 256, "sensory_dim": 256, "embed_dim": 256,
        "pixel_encoder": {"type": "resnet50", "ms_dims": [1024, 512, 256, 64, 3]},
        "mask_encoder": {"type": "resnet18", "final_dim": 256},
        "pixel_pe_scale": 32, "pixel_pe_temperature": 128,
        "object_transformer": {
            "embed_dim": 256, "ff_dim": 2048, "num_heads": 8, "num_blocks": 3, "num_queries": 16,
            "read_from_pixel": {"input_norm": False, "input_add_pe": False, **_PE3},
            "read_from_past": _PE3, "read_from_memory": _PE3,
            "read_from_query": {**_PE3, "output_norm": False},
            "query_self_attention": _PE3, "pixel_self_attention": _PE3,
        },
        "object_summarizer": {"embed_dim": 256, "num_summaries": 16, "add_pe": True},
        "aux_loss": {"sensory": {"enabled": True, "weight": 0.01}, "query": {"enabled": True, "weight": 0.01}},
        "mask_decoder": {"up_dims": [256, 128, 128, 64, 16]},
    },
}  # fmt: skip


class _Config(dict):
    """The OmegaConf config upstream reads: keys as attributes (a missing one is an `AttributeError`) and items."""

    def __getattr__(self, key: str) -> Any:  # noqa: ANN401 - config values
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key) from None


def _config(d: dict[str, Any]) -> _Config:
    return _Config({k: _config(v) if isinstance(v, dict) else v for k, v in d.items()})


def _ellipse(k: int, device: torch.device) -> torch.Tensor:
    """`cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))` as a `[1, 1, k, k]` float kernel."""
    kernel = torch.zeros(k, k)
    r = c = k // 2
    for i in range(k):
        dy = i - r
        if abs(dy) <= r:
            dx = round(c * math.sqrt((r * r - dy * dy) / (r * r)))
            kernel[i, max(c - dx, 0) : min(c + dx + 1, k)] = 1
    return to_device(kernel, device)[None, None]


def close_mask(mask: torch.Tensor, dilate: int, erode: int) -> torch.Tensor:
    """`gen_erosion(gen_dilate(mask, dilate), erode)`: `[H, W]` nonzero = object -> `[H, W]` float 0 / 255.

    cv2 dilate / erode with an elliptical kernel anchored at its centre `k // 2`; the border counts as background
    for the dilation and as foreground for the erosion (cv2's default border value).
    """
    x = mask.ne(0).float()[None, None]
    if dilate > 0:
        k, a = _ellipse(dilate, x.device), dilate // 2
        x = F.conv2d(F.pad(x, (a, dilate - 1 - a, a, dilate - 1 - a)), k).gt(0).float()
    if erode > 0:
        k, a = _ellipse(erode, x.device), erode // 2
        x = F.conv2d(F.pad(x, (a, erode - 1 - a, a, erode - 1 - a), value=1.0), k).eq(k.sum()).float()
    return x[0, 0] * 255


def _encode_image(
    m: MatAnyone,
    image: torch.Tensor,
    seq_length: int | None = None,
    last_feats: Any = None,  # noqa: ANN401, ARG001 - unused upstream
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """`MatAnyone.encode_image` with the normalisation buffers where they are (upstream: moved per call)."""
    image = m.normalize_image(image)
    ms_image_feat = m.pixel_encoder(image, seq_length)
    return ms_image_feat, m.pix_feat_proj(ms_image_feat[0])


READ_TOKENS = (
    1 << 11
)  # query pixels per memory-readout chunk (1080p: 8160 queries x 6 memory frames = 0.8 GB per full map)


def affinity_readout(  # noqa: PLR0913, PLR0917 - the memory's tensors
    query_key: torch.Tensor,
    selection: torch.Tensor,
    mk: torch.Tensor,
    ms: torch.Tensor,
    v: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    """`MemoryManager`'s similarity, top-k softmax and value readout over `READ_TOKENS` query columns at a time.

    `query_key` / `selection` `[B, CK, H, W]`, memory keys `mk` `[B, CK, N]` and shrinkage `ms` `[B, 1, N]`, values
    `v` `[B, objects C, N]` -> the readout `[B, objects C, H * W]`. A float32 key (float32, or the float32 twin an MLX
    runner exports) keeps the similarity and its softmax float32 in a float16 MLX replay too, and the weights meet the
    values in the values' (run) dtype; under float16 autocast all of it stays float16, as upstream.
    """
    query_key, selection = query_key.flatten(2), selection.flatten(2)
    if query_key.dtype == torch.float32:
        query_key, selection, mk, ms = map(to_float32, (query_key, selection, mk, ms))
    ck, ms_t, vt, mk_sq = mk.shape[1], ms.flatten(1)[:, None], v.transpose(1, 2), mk.pow(2)
    reads = []
    for s in range(0, query_key.shape[2], READ_TOKENS):  # similarity [B, chunk, N]: top-k over the last dim is faster
        qk, qe = query_key[:, :, s : s + READ_TOKENS], selection[:, :, s : s + READ_TOKENS]
        sim = (
            (
                (2 * ((qk * qe).transpose(1, 2) @ mk))
                - (qe.transpose(1, 2) @ mk_sq)
                - (qe * qk.pow(2)).sum(1).unsqueeze(2)
            )
            * ms_t
            / math.sqrt(ck)
        )
        val, idx = torch.topk(sim, k=top_k, dim=2)
        val = val.exp_()
        val /= val.sum(2, keepdim=True)
        weights = to_run_dtype(sim.zero_().scatter_(2, idx, val), v.dtype)
        reads.append(weights @ vt)  # [B, chunk, objects C]
        del weights, sim  # release the dense affinity before the next chunk's similarity GEMMs
    return torch.cat(reads, 1).transpose(1, 2)


def fused_readout(
    query_key: torch.Tensor,
    selection: torch.Tensor,
    mk: torch.Tensor,
    ms: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    """`affinity_readout` of one image in float16: one product for the similarity, one kernel for the rest.

    `(2 (qk qe) . mk - qe . mk^2 - qe . qk^2) ms / sqrt(CK)` is one product of the query's factors with the memory's,
    so only the similarity itself is rounded to float16. Upstream rounds the first two terms, which are far larger.
    It is a weighted distance: without the memory keys' mean the factors are smaller, and so are their rounding errors.
    """
    qk, qe = (t.flatten(2)[0].t().float() for t in (query_key, selection))
    key, scale = mk[0].t().float(), ms[0].t().float() / math.sqrt(mk.shape[1])
    mean = key.mean(0)
    qk, key = qk - mean, key - mean
    query = [2 * qk * qe, -qe, -(qe * qk.square()).sum(1, keepdim=True)]
    memory = [key * scale, key.square() * scale, scale]
    rows, columns = (torch.cat([t.half() for t in ts], 1) for ts in (query, memory))
    pad = -rows.shape[1] % 8
    rows, columns = F.pad(rows, (0, pad)), F.pad(columns, (0, pad, 0, -len(columns) % 8))
    values = v[0].t().contiguous()
    chunks = rows.split(READ_TOKENS)
    reads = [topk_readout.readout(conv_ops.lin(x, columns, exact=True), values) for x in chunks]
    return torch.cat(reads).t()[None]


def mix(  # noqa: PLR0913, PLR0917 - the readout's tensors
    network: MatAnyone,
    last_pix_feat: torch.Tensor,
    pix_feat: torch.Tensor,
    last_pred_mask: torch.Tensor,
    visual_readout: torch.Tensor,
    last_msk_value: torch.Tensor,
) -> torch.Tensor:
    """`MemoryManager.read` after the affinity readout: the last frame's values where nothing changed."""
    uncert_output = network.pred_uncertainty(
        last_pix_feat, pix_feat, last_pred_mask, visual_readout[:, 0] - last_msk_value[:, 0]
    )
    if uncert_output is None:
        return visual_readout
    uncert_prob = uncert_output["prob"].unsqueeze(1)
    return visual_readout * uncert_prob + last_msk_value * (1 - uncert_prob)


def fuse(  # noqa: PLR0913, PLR0917 - the readout's tensors
    network: MatAnyone,
    pix_feat: torch.Tensor,
    visual_readout: torch.Tensor,
    sensory: torch.Tensor,
    last_mask: torch.Tensor,
    obj_memory: torch.Tensor,
) -> torch.Tensor:
    """The end of `MemoryManager.read` and `read_first_frame`: pixel fusion and object transformer."""
    pixel_readout = network.pixel_fusion(pix_feat, visual_readout, sensory, last_mask)
    return network.readout_query(pixel_readout, obj_memory)[0]


def _fuse_objects(  # noqa: PLR0913, PLR0917 - the readout's tensors
    mem: MemoryManager,
    network: MatAnyone,
    bucket: list[int],
    pix_feat: torch.Tensor,
    visual_readout: torch.Tensor,
    last_mask: torch.Tensor,
) -> dict[int, torch.Tensor]:
    """`fuse` of the objects of a bucket: the readout of each."""
    step = mem.__dict__.get("fuse") or functools.partial(fuse, network)  # the runner's (a CUDA graph on `Kernels`)
    readout = step(
        pix_feat,
        visual_readout,
        mem._get_sensory_by_ids(bucket),  # noqa: SLF001 - upstream's helpers
        mem._get_mask_by_ids(last_mask, bucket),  # noqa: SLF001
        mem._get_object_mem_by_ids(bucket).unsqueeze(2),  # noqa: SLF001
    )
    return {obj: readout[:, i] for i, obj in enumerate(bucket)}


def _read_first_frame(  # noqa: PLR0913, PLR0917 - upstream's signature
    mem: MemoryManager,
    last_msk_value: torch.Tensor,
    pix_feat: torch.Tensor,
    last_mask: torch.Tensor,
    network: MatAnyone,
    uncert_output: Any = None,  # noqa: ANN401, ARG001 - unused upstream
) -> dict[int, torch.Tensor]:
    """`MemoryManager.read_first_frame` without object chunks, through the runner's `fuse`."""
    assert mem.chunk_size < 1  # noqa: S101 - no object chunks
    out = {}
    for bucket in mem.work_mem.buckets.values():
        out |= _fuse_objects(mem, network, bucket, pix_feat, last_msk_value, last_mask)
    return out


def _read(  # noqa: PLR0913, PLR0917 - upstream's signature
    mem: MemoryManager,
    pix_feat: torch.Tensor,
    query_key: torch.Tensor,
    selection: torch.Tensor,
    last_mask: torch.Tensor,
    network: MatAnyone,
    uncert_output: Any,  # noqa: ANN401 - upstream's untyped output dict
    *,  # `InferenceCore.step` passes the four below by keyword
    last_msk_value: torch.Tensor,
    ti: int,  # noqa: ARG001 - unused upstream
    last_pix_feat: torch.Tensor,
    last_pred_mask: torch.Tensor,
) -> dict[int, torch.Tensor]:
    """`MemoryManager.read` (working memory, no object chunks, as configured) with the affinity in query chunks.

    Upstream builds the similarity of every query pixel to every memory token (`[1, N, HW]`, several float16
    temporaries of it, 0.8 GB each at 1080p with six memory frames) before the top-k softmax and the value readout.
    Each query column is independent, so the same ops run over `READ_TOKENS` columns at a time: the readout
    `v @ affinity` of the chunk is the readout's column block, and the full maps never exist.
    """
    assert uncert_output is None and not mem.use_long_term  # noqa: S101, PT018 - the inference config
    assert mem.chunk_size < 1  # noqa: S101 - no object chunks
    h, w = pix_feat.shape[-2:]
    bs = pix_feat.shape[0]
    readout = mem.__dict__.get("affinity_readout", affinity_readout)  # the runner's (an MLX graph on MLX)
    mix_step = mem.__dict__.get("mix") or functools.partial(mix, network)  # likewise
    out = {}
    for bucket_id, bucket in mem.work_mem.buckets.items():
        mk, ms = mem.work_mem.key[bucket_id], mem.work_mem.shrinkage[bucket_id]
        # bs x (objects C) x N, without the helper's copy for one object
        one = len(bucket) == 1
        v = mem.work_mem.value[bucket[0]] if one else mem._get_visual_values_by_ids(bucket).flatten(1, 2)  # noqa: SLF001
        visual_readout = readout(query_key, selection, mk, ms, v, mem.top_k)
        visual_readout = visual_readout.reshape(bs, len(bucket), v.shape[1] // len(bucket), h, w)
        visual_readout = mix_step(last_pix_feat, pix_feat, last_pred_mask, visual_readout, last_msk_value)
        out |= _fuse_objects(mem, network, bucket, pix_feat, visual_readout, last_mask)
    return out


class _Memory(MemoryManager):
    """`MemoryManager` with the chunked readout."""

    read = _read  # ty: ignore[invalid-method-override] - keyword-only where upstream is untyped
    read_first_frame = _read_first_frame
    affinity_readout: Callable[..., torch.Tensor]  # set per instance by the runner, read by `_read`
    mix: Callable[..., torch.Tensor]  # likewise (CUDA graphs on `Kernels`)
    fuse: Callable[..., torch.Tensor]


_FrameFeatures = tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


class _FeatureStore(ImageFeatureStore):
    """Keep the original frame cache while running its tensor stage through the runner."""

    def __init__(self, network: MatAnyone, features: Callable[..., _FrameFeatures]) -> None:
        super().__init__(network)
        self._features = features

    def _encode_feature(self, index: int, image: torch.Tensor, last_feats: Any = None) -> None:  # noqa: ANN401 - upstream
        self._store[index] = self._features(image, last_feats)


class Portable(Runner):
    """Upstream's network and memory in plain PyTorch; float16 = CUDA fp16 autocast with fp32 weights (as upstream)."""

    dtypes = ("float32", "float16")
    Params = Params
    mask = "required"
    video = True
    compiled_methods = ("_frame_features", "_encode_mask", "_segment")

    def __init__(self, ctx: Context) -> None:
        """Build the network (one object) from the checkpoint."""
        super().__init__(ctx)
        self.cfg = _config(CONFIG)
        self.net = MatAnyone(self.cfg, single_object=True)
        load_strict(self.net, ctx.state_dict(), f"{ctx.variant.ref} checkpoint")
        override(self.net, _encode_image, "encode_image")
        self.net.eval().to(ctx.device)
        if ctx.device.type == "cuda" and ctx.dtype == "float16":  # under autocast
            # channels-last weights: cuDNN's fp16 kernels skip the NCHW<->NHWC conversion around each conv
            # (1080p frame 911 -> 871 ms, peak 2274 -> 2090 MB, portable and kernels; RTX 5060 Ti, Windows)
            self.net.to(memory_format=torch.channels_last)

    def networks(self) -> tuple[torch.nn.Module, ...]:
        """The one network (device adaptations, e.g. Apple MPS)."""
        return (self.net,)

    def _autocast(self) -> contextlib.AbstractContextManager[Any]:
        if self.ctx.dtype == "float32":
            return contextlib.nullcontext()
        return torch.autocast(self.ctx.device.type, getattr(torch, self.ctx.dtype))

    def _frame_features(self, image: torch.Tensor, last_feats: Any) -> _FrameFeatures:  # noqa: ANN401 - upstream
        features, pixels = self.net.encode_image(image, last_feats=last_feats)
        key, shrinkage, selection = self.net.transform_key(features[0])
        return features, pixels, key, shrinkage, selection

    def _encode_mask(
        self,
        image: torch.Tensor,
        ms_features: list[torch.Tensor],
        sensory: torch.Tensor,
        masks: torch.Tensor,
        **kwargs: Any,  # noqa: ANN401 - upstream
    ) -> tuple[torch.Tensor, ...]:
        return self.net.encode_mask(image, ms_features, sensory, masks, **kwargs)

    def _segment(
        self,
        ms_image_feat: list[torch.Tensor],
        memory_readout: torch.Tensor,
        sensory: torch.Tensor,
        **kwargs: Any,  # noqa: ANN401 - upstream
    ) -> tuple[torch.Tensor, ...]:
        return self.net.segment(ms_image_feat, memory_readout, sensory, **kwargs)

    def _affinity_readout(  # noqa: PLR0913, PLR0917 - the memory's tensors
        self,
        query_key: torch.Tensor,
        selection: torch.Tensor,
        mk: torch.Tensor,
        ms: torch.Tensor,
        v: torch.Tensor,
        top_k: int,
    ) -> torch.Tensor:
        return affinity_readout(query_key, selection, mk, ms, v, top_k)

    def _mix(self, *tensors: torch.Tensor) -> torch.Tensor:
        return mix(self.net, *tensors)

    def _fuse(self, *tensors: torch.Tensor) -> torch.Tensor:
        return fuse(self.net, *tensors)

    def _alphas(self, frames: Callable[[int], torch.Tensor], n: int, mask: torch.Tensor) -> Iterator[torch.Tensor]:
        """`process_video`'s loop: the alpha `[H, W]` float32 of each frame, in order."""
        p = self.ctx.params
        closed = close_mask(mask, p.dilate, p.erode)
        store = _FeatureStore(self.net, self._frame_features)
        core = InferenceCore(
            self.net,
            cfg=self.cfg,
            device=self.ctx.device,
            image_feature_store=store,
            encode_mask=self._encode_mask,
            segment=self._segment,
        )
        core.memory.__class__ = _Memory  # the chunked readout (a bound method stored on it would be a reference cycle)
        memory = cast("_Memory", core.memory)
        memory.affinity_readout = self._affinity_readout  # the runner holds no reference to the memory
        memory.mix, memory.fuse = self._mix, self._fuse
        first = frames(0)[0]
        # First-frame predictions reset the feature-store index to zero throughout warm-up.
        with self._autocast():
            for ti in range(p.warmup + n):
                image = first if ti <= p.warmup else frames(ti - p.warmup)[0]
                if ti == 0:
                    core.step(image, closed, objects=[1], delete_buffer=False)
                    prob = core.step(image, first_frame_pred=True, delete_buffer=p.warmup == 0)
                else:
                    prob = core.step(image, first_frame_pred=ti <= p.warmup, delete_buffer=ti >= p.warmup)
                if ti >= p.warmup:
                    yield core.output_prob_to_mask(prob).float()

    @host
    def __call__(self, image: torch.Tensor, trimap: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """Alpha `[B, H, W]` of each image as a one-frame video, `trimap` = the mask `[B, 1, H, W]`."""
        assert trimap is not None  # noqa: S101 - mask = "required": the core passes it
        out = [next(iter(self._alphas(lambda _t, x=x: x[None], 1, m[0]))) for x, m in zip(image, trimap, strict=True)]
        return {"alpha": torch.stack(out)}

    @host
    def track(
        self, frames: Callable[[int], torch.Tensor], n_frames: int, size: tuple[int, int], mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Alpha `[T, H, W]` float32 on the CPU, each frame copied as it is done.

        On CUDA through two pinned frames: the whole result in pinned memory (15 GB for a minute of 1080p) could not be
        swapped out.
        """
        out = torch.empty((n_frames, *size), dtype=torch.float32)
        alphas = enumerate(self._alphas(frames, n_frames, mask))
        if self.ctx.device.type != "cuda":
            for t, alpha in alphas:
                out[t].copy_(alpha)
            return {"alpha": out}
        ring = torch.empty((2, *size), dtype=torch.float32, pin_memory=True)
        done = [torch.cuda.Event(), torch.cuda.Event()]
        for t, alpha in alphas:
            if t >= len(done):  # the copy of frame t - 2: finished long ago, its pinned frame is used again
                done[t % 2].synchronize()
                out[t - 2].copy_(ring[t % 2])
            ring[t % 2].copy_(alpha, non_blocking=True)
            done[t % 2].record()
        for t in range(max(0, n_frames - 2), n_frames):
            done[t % 2].synchronize()
            out[t].copy_(ring[t % 2])
        return {"alpha": out}


def _normalize_image(m: MatAnyone, image: torch.Tensor) -> torch.Tensor:
    return image_normalize.normalize(image, m.pixel_mean, m.pixel_std)


def _canonical(x: torch.Tensor) -> torch.Tensor:
    """`x` (4D) with canonical channels-last strides if channels-last (a flattened 5D map's batch stride is not)."""
    if x.is_contiguous(memory_format=torch.channels_last):
        _, c, h, w = x.shape
        x = x.as_strided(x.shape, (c * h * w, 1, w * c, c), x.storage_offset())
    return x


def _area(g: torch.Tensor, factor: int) -> torch.Tensor:
    """Upstream `downsample_groups(g, 1 / factor)` ('area'), as an average pool when `factor` divides the size.

    adaptive_avg_pool2d copies a channels-last input to NCHW first (1080 x 1920 step: 3.7 ms of copies).
    """
    b, k = g.shape[:2]
    x = _canonical(g.flatten(0, 1))
    if x.shape[-2] % factor == 0 and x.shape[-1] % factor == 0:
        x = F.avg_pool2d(x, factor)
    else:
        x = F.interpolate(x, scale_factor=1 / factor, mode="area")
    return x.view(b, k, *x.shape[1:])


def _joined(*maps: torch.Tensor) -> torch.Tensor:
    """The channels of all maps in one, float16 and channels-last, with the zero channels behind that its conv needs."""
    rows, k = [t.half().permute(0, 2, 3, 1) for t in maps], sum(t.shape[1] for t in maps)
    rows.append(rows[0].new_zeros(*rows[0].shape[:3], -k % 8))
    return cudnn_hacc.first_channels(torch.cat(rows, 3).permute(0, 3, 1, 2), k)


def _sensory_update(
    m: SensoryUpdater_fullscale, g: list[torch.Tensor], h: torch.Tensor, logits: torch.Tensor | None = None
) -> torch.Tensor:
    """Upstream `SensoryUpdater_fullscale.forward` with `_area` for the downsampling."""
    fine = _area(g[4], 16)
    if logits is not None:
        # The convolution reads half precision under autocast. Pool with float accumulation,
        # then join the small maps instead of expanding all 16 feature channels to float32.
        fine = torch.cat((fine, _area(logits, 16)), dim=2)
    g = (
        m.g16_conv(g[0])
        + m.g8_conv(_area(g[1], 2))
        + m.g4_conv(_area(g[2], 4))
        + m.g2_conv(_area(g[3], 8))
        + m.g1_conv(fine)
    )
    with torch.autocast(h.device.type, enabled=False):
        values = m.transform(_joined(g.flatten(0, 1), h.flatten(0, 1)).unflatten(0, h.shape[:2]))
        return _recurrent_update(h.float(), values.float())


def _decode_one(  # noqa: PLR0913 - upstream's signature
    m: MaskDecoder,
    ms_image_feat: list[torch.Tensor],
    memory_readout: torch.Tensor,
    sensory: torch.Tensor,
    *,
    chunk_size: int = -1,
    update_sensory: bool = True,
    seg_pass: bool = False,
    last_mask: torch.Tensor | None = None,
    sigmoid_residual: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the one-object CUDA decoder with separate feature and logit maps until pooling."""
    if memory_readout.shape[1] != 1 or any(n % 16 for n in ms_image_feat[-1].shape[-2:]):
        return MaskDecoder.forward(
            m, ms_image_feat, memory_readout, sensory, chunk_size=chunk_size, update_sensory=update_sensory,
            seg_pass=seg_pass, last_mask=last_mask, sigmoid_residual=sigmoid_residual,
        )  # fmt: skip
    f8, f4, f2, f1 = m.decoder_feat_proc(ms_image_feat[1:])
    p8 = m.up_16_8(memory_readout, f8)
    p4 = m.up_8_4(p8, f4)
    p2 = m.up_4_2(p4, f2)
    p1 = m.up_2_1(p2, f1)
    head = m.pred_seg if seg_pass else m.pred_mat
    x = p1.flatten(0, 1)
    shape = (x.shape[0], 1, *x.shape[-2:])
    if _head_kernel_fits(x, last_mask, shape):  # relu + float32 conv + residual in one pass, no float32 copy of p1
        logits = x.new_empty(shape, dtype=torch.float32)
        residual = None if last_mask is None else "sigmoid" if sigmoid_residual else "add"
        head_conv.head3x3(x, head.weight, head.bias, logits, relu=True, last=last_mask, residual=residual)
    else:
        with torch.autocast(p1.device.type, enabled=False):
            logits = head(F.relu(x).float())
            if last_mask is not None:
                logits = last_mask + ((torch.sigmoid(logits) - 0.5) * 2 if sigmoid_residual else logits)
    if update_sensory:
        sensory = m.sensory_update([memory_readout, p8, p4, p2, p1], sensory, logits[:, None])
    return sensory, logits


def _head_kernel_fits(x: torch.Tensor, last_mask: torch.Tensor | None, shape: tuple[int, ...]) -> bool:
    """Whether `head_conv` takes the logit head: dense channels-last fp16 features, a dense float32 residual."""
    return (
        x.dtype == torch.float16
        and x.shape[1] in head_conv.CHANNELS
        and x.is_contiguous(memory_format=torch.channels_last)
        and x.data_ptr() % 16 == 0
        and (last_mask is None or (last_mask.dtype == torch.float32 and last_mask.is_contiguous()
                                   and tuple(last_mask.shape) == shape))
    )  # fmt: skip


def _up_add(x: torch.Tensor, skip: torch.Tensor, *, relu: bool) -> torch.Tensor:
    """`relu?(up2(x) + skip)` of channels-last fp16 maps, `[B K, C, h, w]` and `[B, C, 2 h, 2 w]`, both sums rounded."""
    low, base = x.permute(0, 2, 3, 1), skip.permute(0, 2, 3, 1)
    size, k = (base.shape[1], base.shape[2]), len(low) // len(base)
    out = base.new_empty((len(low), *base.shape[1:]))
    if k == 1:
        seg_up.up_add(low, base, out, size, relu=relu)
    else:
        for i in range(len(low)):
            seg_up.up_add(low[i : i + 1], base[i // k : i // k + 1], out[i : i + 1], size, relu=relu)
    return out.permute(0, 3, 1, 2)


def _upsample_block(
    m: MaskUpsampleBlock, in_g: torch.Tensor, skip: torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]
) -> torch.Tensor:
    """Upstream `MaskUpsampleBlock.forward` with the upsampling in the input's dtype and fewer full-size passes.

    Under autocast, upstream's bilinear upsampling runs in float32 (autocast's policy for it), so the skip sum and the
    ReLU are float32 too and both convs of the block cast that map back to float16 (1080 x 1920: 64 channels). Here the
    float16 map is upsampled in float16 (float accumulation inside) and the skip is added in place, in 4D. The input
    gets canonical channels-last strides (a flattened 5D map's batch stride is not), else the upsampling writes NCHW
    and every later pass is strided. On the golden's clip the alpha's mean |diff| to float32 is 4.97e-5 (portable
    float16: 4.94e-5), p99 0.

    `skip`: the skip map, or that and its product with the weight of the block's 1x1 shortcut (`_feature_transforms`).
    The shortcut and the bilinear step are linear: `down(up(x) + skip) = up(down(x)) + down.weight @ skip`. With the
    product the shortcut runs on the small map and the sum goes through the ReLU in its own pass.
    """
    skip_f, short = skip if isinstance(skip, tuple) else (skip, None)
    b, k = in_g.shape[:2]
    x = _canonical(in_g.flatten(0, 1).contiguous(memory_format=torch.channels_last))
    low, base = x.permute(0, 2, 3, 1), skip_f.permute(0, 2, 3, 1)
    height, width = skip_f.shape[2:]
    if (
        x.is_cuda
        and x.dtype == skip_f.dtype == torch.float16
        and low.is_contiguous()
        and base.is_contiguous()
        and m.scale_factor == 2  # noqa: PLR2004 - one exact 2x bilinear step
        and (height, width) == (2 * x.shape[2], 2 * x.shape[3])
        and x.shape[1] % 2 == 0
    ):
        block = m.out_conv
        if short is None:
            g = _up_add(x, skip_f, relu=False)
            return block(g.view(b, k, *g.shape[1:]), consume_input=True)
        y = module_conv(block.conv1, _up_add(x, skip_f, relu=True), act=conv_ops.RELU)
        shortcut = _up_add(module_conv(cast("GConv2d", block.downsample), x), short, relu=False)
        y = module_conv(block.conv2, y, res=shortcut)
        return y.view(b, k, *y.shape[1:])
    with torch.autocast(x.device.type, enabled=False):
        g = F.interpolate(x, scale_factor=m.scale_factor, mode="bilinear", align_corners=False)
    in_place = k == 1 and skip_f.dtype == g.dtype
    g = g.add_(skip_f) if in_place else skip_f.unsqueeze(1) + g.view(b, k, *g.shape[1:])
    return m.out_conv(g.view(b, k, *g.shape[-3:]), consume_input=True)


def _uncertainty(m: UncertPred, **maps: torch.Tensor) -> torch.Tensor:
    """`UncertPred.forward` without its norms, its input in float16 and with the zero channels its conv needs."""
    maps["last_mask"] = F.interpolate(maps["last_mask"], size=maps["cur_frame_feat"].shape[-2:], mode="area")
    x = _joined(*(maps[k] for k in ("last_frame_feat", "cur_frame_feat", "last_mask", "mem_val_diff")))
    x = module_conv(m.conv1x1_v2, x, act=conv_ops.RELU)
    return m.conv3x3_out(module_conv(m.conv3x3, x, act=conv_ops.RELU))


def _group_conv(m: GConv2d, g: torch.Tensor) -> torch.Tensor:
    y = module_conv(m, g.flatten(0, 1))
    return y.view(*g.shape[:2], *y.shape[1:])


def _group_res_block(m: GroupResBlock, g: torch.Tensor, *, consume_input: bool = False) -> torch.Tensor:
    """`GroupResBlock.forward`, its second ReLU and its sum in the convs' passes."""
    x = g.flatten(0, 1)
    identity = isinstance(m.downsample, torch.nn.Identity)
    shortcut = x if identity else module_conv(cast("GConv2d", m.downsample), x)
    y = module_conv(m.conv1, F.relu(x, inplace=consume_input and not identity), act=conv_ops.RELU)
    y = module_conv(m.conv2, y, res=shortcut)
    return y.view(*g.shape[:2], *y.shape[1:])


def _channel_attention_block(m: CAResBlock, x: torch.Tensor) -> torch.Tensor:
    """`CAResBlock.forward`, its second ReLU in the conv's pass, the attention and the sum in one."""
    y = module_conv(m.conv2, module_conv(m.conv1, F.relu(x), act=conv_ops.RELU))
    w = m.conv(m.pool(y).flatten(2).transpose(1, 2)).transpose(1, 2).unsqueeze(-1).sigmoid()
    return torch.addcmul(m.downsample(x), y, w) if m.residual else y * w


def _pixel_ffn(m: PixelFFN, pixel: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """`PixelFFN.forward`, its map channels-last like the rows."""
    return m.conv(rows.unflatten(1, pixel.shape[-2:]).permute(0, 3, 1, 2)).view(pixel.shape)


def _shortcut(block: MaskUpsampleBlock, proj: torch.nn.Module) -> torch.nn.Conv2d:
    """The 1x1 shortcut of `block` (without its bias) after the 1x1 `proj` of its skip as one 1x1 convolution."""
    down, proj = cast("GConv2d", block.out_conv.downsample), cast("torch.nn.Conv2d", proj)
    weight = down.weight.detach().flatten(1)
    conv = torch.nn.Conv2d(proj.in_channels, len(weight), 1, device=weight.device, dtype=weight.dtype)
    conv.weight.data = (weight @ proj.weight.detach().flatten(1))[..., None, None]
    cast("torch.Tensor", conv.bias).data = weight @ cast("torch.Tensor", proj.bias).detach()
    return conv


def _feature_transforms(
    m: DecoderFeatureProcessor, features: Sequence[torch.Tensor]
) -> list[tuple[torch.Tensor, torch.Tensor | None]]:
    """`DecoderFeatureProcessor.forward`, reused while the encoder features are the same tensors.

    With each map of the two large blocks, what the block's shortcut makes of it (`_shortcut`, `_upsample_block`).

    An image is a one-frame video stepped 11 times over one set of encoder features: the 1 x 1 transforms ran on the
    same maps at every step (Orin Nano 480 x 640: 64 channels at full size among them). The cache lives for one call
    (`Kernels` drops it), where the feature store's maps are not written in place.
    """
    features = list(features)
    cached = m.__dict__.get("_ff_cache")
    if cached is not None and all(r() is f for r, f in zip(cached[0], features, strict=True)):
        return cached[1]
    # the image in the convs' layout once for both of its own
    maps = [*features[:-1], cudnn_hacc.first_channels(cudnn_hacc.pad8(features[-1].half()), features[-1].shape[1])]
    outs = [
        (c(x), None if isinstance(s, torch.nn.Identity) else s(x))
        for x, c, s in zip(maps, m.transforms, cast("torch.nn.ModuleList", m.shortcuts), strict=True)
    ]
    m.__dict__["_ff_cache"] = ([weakref.ref(f) for f in features], outs)
    return outs


_FLOAT32_LAYERS = frozenset({"pred_seg", "pred_mat", "feature_pred", "weights_pred"})
"""Layers upstream runs with autocast off: the logit heads, the object summarizer's heads. The sensory GRUs' transforms
too, but their fused conv sums as exactly as float32: only their input is rounded to float16, not the state."""


def _half_autocast_weights(net: torch.nn.Module) -> None:
    """Store the conv and linear weights autocast casts to float16 on every call as float16 (same values, in place).

    The autocast weight cache only keeps casts of parameters that require grad, so each frame step re-cast every
    weight (Orin Nano 480x640, 8 frames: ~1070 copy kernels, 112 ms). `_FLOAT32_LAYERS` keep float32.
    """
    for name, m in net.named_modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)) and _FLOAT32_LAYERS.isdisjoint(name.split(".")):
            m.half()


_ROUTED = {
    GConv2d: _group_conv,
    GroupResBlock: _group_res_block,
    CAResBlock: _channel_attention_block,
    PixelFFN: _pixel_ffn,
    BasicBlock: cudnn_hacc.resnet_block,
    Bottleneck: cudnn_hacc.resnet_block,
}


class Kernels(Portable):
    """Fused image normalisation; the decoder's upsampling in float16 (`_upsample_block`).

    1080 x 1920 (an image: 11 steps with the warm-up): 1008 -> 741 ms, peak 1671 -> 1479 MiB.
    """

    compiled_methods = ("__call__",)  # keep the kernel checks around the full call
    module = Runner.module
    _GRAPH_PIXELS = 512 * 768  # fixed: cap the one-image inference graph at launch-bound sizes
    _VIDEO_GRAPH_PIXELS = (
        544 * 960
    )  # fixed: a video's (31 steps of 544 x 960: 472 -> 346 ms, 720 x 1280: 424 -> 463 ms)

    def __init__(self, ctx: Context) -> None:
        """Prepare the accelerated inference path on the model device."""
        super().__init__(ctx)
        override(self.net, _normalize_image, "normalize_image")
        for block in self.net.mask_decoder.modules():
            if isinstance(block, MaskUpsampleBlock):
                override(block, _upsample_block)
        override(self.net.mask_decoder.sensory_update, _sensory_update)
        fold_batchnorms(self.net)
        for m in self.net.modules():
            if isinstance(m, UncertPred):
                if ctx.dtype == "float16":
                    override(m, _uncertainty)
                for conv, bn in (("conv1x1_v2", "bn1"), ("conv3x3", "bn2")):
                    fold_bn(getattr(m, conv), getattr(m, bn))
                    setattr(m, bn, torch.nn.Identity())
        if ctx.dtype == "float16":
            decoder = self.net.mask_decoder
            maps = decoder.decoder_feat_proc
            # `up_8_4` has no 1x1 shortcut, the maps of `up_16_8` are too small to gain from it
            shortcuts = _shortcut(decoder.up_4_2, maps.transforms[2]), _shortcut(decoder.up_2_1, maps.transforms[3])
            maps.shortcuts = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity(), *shortcuts])
            _half_autocast_weights(self.net)
            override(decoder, _decode_one)
            cudnn_hacc.load(ctx.device)
            head_conv.load(ctx.device)
            topk_readout.load(ctx.device)
            cudnn_hacc.join_act(self.net.pixel_encoder)
            cudnn_hacc.join_act(self.net.mask_encoder)
            cudnn_hacc.route_convs(self.net.modules(), exact=True)
            for block in self.net.modules():
                forward = _ROUTED.get(base_type(block))
                if forward is not None:
                    override(block, forward)
            override(maps, _feature_transforms)
        self._steps: dict[Hashable, GraphCache] | None = None  # a video's stage graphs (`track`)
        self._graphs = SmallShapeGraphs(
            self._matte,
            pixels=self._GRAPH_PIXELS,
            enabled=ctx.params.cuda_graphs,
            capture_after=2,
            one_shape=True,
            capture_warmup=False,
        )

    def _staged(self, stage: Hashable, forward: Callable[..., Any], *inputs: torch.Tensor) -> Any:  # noqa: ANN401
        """`forward(*inputs)` of a video's frame step, replayed from the stage's CUDA graph once it repeats.

        Each stage sees one input shape per video (the memory readout, whose size grows with the bank, stays eager).
        """
        if self._steps is None:
            return forward(*inputs)
        cache = self._steps.get(stage)
        if cache is None:
            cache = self._steps[stage] = GraphCache(forward, capture_after=2)
        with graph_tile(complete=True):  # every frame step counts as a call, so a video captures within its request
            out = cache.run(tuple((t.dtype, t.shape, t.stride()) for t in inputs), *inputs)
        return forward(*inputs) if out is None else out

    def _drop_maps(self) -> None:
        """Free the maps `_feature_transforms` keeps."""
        self.net.mask_decoder.decoder_feat_proc.__dict__.pop("_ff_cache", None)

    def _frame_features(self, image: torch.Tensor, last_feats: Any) -> _FrameFeatures:  # noqa: ANN401 - upstream
        self._drop_maps()  # the last frame's
        return self._staged("features", functools.partial(super()._frame_features, last_feats=last_feats), image)

    def _encode_mask(
        self,
        image: torch.Tensor,
        ms_features: list[torch.Tensor],
        sensory: torch.Tensor,
        masks: torch.Tensor,
        **kwargs: Any,  # noqa: ANN401 - upstream
    ) -> tuple[torch.Tensor, ...]:
        def forward(image: torch.Tensor, sensory: torch.Tensor, masks: torch.Tensor, *ms: torch.Tensor) -> Any:  # noqa: ANN401
            features: Any = ms[0] if one else list(ms)  # upstream annotates a list; it also takes the one map
            return self.net.encode_mask(image, features, sensory, masks, **kwargs)

        one = isinstance(ms_features, torch.Tensor)  # the memory frames pass the stride-16 map alone
        ms = (ms_features,) if one else ms_features
        return self._staged(("mask", one, *sorted(kwargs.items())), forward, image, sensory, masks, *ms)

    def _segment(
        self,
        ms_image_feat: list[torch.Tensor],
        memory_readout: torch.Tensor,
        sensory: torch.Tensor,
        **kwargs: Any,  # noqa: ANN401 - upstream
    ) -> tuple[torch.Tensor, ...]:
        def forward(memory_readout: torch.Tensor, sensory: torch.Tensor, *ms: torch.Tensor) -> Any:  # noqa: ANN401
            # a capture must not read `_feature_transforms`' maps of an eager call (its warm-up's are the same inputs)
            self._drop_maps()
            return self.net.segment(list(ms), memory_readout, sensory, **kwargs)

        if self._steps is None:
            return super()._segment(ms_image_feat, memory_readout, sensory, **kwargs)
        return self._staged(("segment", *sorted(kwargs.items())), forward, memory_readout, sensory, *ms_image_feat)

    def _affinity_readout(  # noqa: PLR0913, PLR0917 - the memory's tensors
        self,
        query_key: torch.Tensor,
        selection: torch.Tensor,
        mk: torch.Tensor,
        ms: torch.Tensor,
        v: torch.Tensor,
        top_k: int,
    ) -> torch.Tensor:
        if v.dtype == torch.float16 and len(v) == 1 and top_k == topk_readout.K <= v.shape[2]:
            return fused_readout(query_key, selection, mk, ms, v)
        return super()._affinity_readout(query_key, selection, mk, ms, v, top_k)

    def _mix(self, *tensors: torch.Tensor) -> torch.Tensor:
        return self._staged("mix", lambda *t: mix(self.net, *t), *tensors)

    def _fuse(self, *tensors: torch.Tensor) -> torch.Tensor:
        pix_feat, readout, *others = tensors
        # the first frames' values come in another layout: one, so that all frames share a graph
        rows = _canonical(readout.flatten(0, 1).contiguous(memory_format=torch.channels_last))
        inputs = pix_feat, rows.view(readout.shape), *others
        return self._staged("fuse", lambda *t: fuse(self.net, *t), *inputs)

    def _matte(self, image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        try:
            return super().__call__(image, mask)["alpha"]
        finally:
            self._drop_maps()

    @host
    def __call__(self, image: torch.Tensor, trimap: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """Alpha of each image as a one-frame video."""
        assert trimap is not None  # noqa: S101 - mask = "required": the core passes it
        return {"alpha": self._graphs(image, trimap)}

    @host
    def track(
        self, frames: Callable[[int], torch.Tensor], n_frames: int, size: tuple[int, int], mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Compute the video alpha through the stateful inference loop."""
        # A video can replace positional tables read by the one-image graph.
        self.release_graphs()
        small = size[0] * size[1] <= self._VIDEO_GRAPH_PIXELS  # launch-bound; larger frames are GPU-bound (no pools)
        if self.ctx.params.cuda_graphs and self.ctx.device.type == "cuda" and small:
            self._steps = {}
        try:
            return super().track(frames, n_frames, size, mask)
        finally:
            steps, self._steps = self._steps, None
            for cache in (steps or {}).values():
                cache.release()
            self._drop_maps()


def _uncached_encoding(m: PositionalEncoding, tensor: torch.Tensor) -> torch.Tensor:
    """`PositionalEncoding.forward` without its cache (an exported graph computes the encoding itself)."""
    m.cached_penc = None
    try:
        return PositionalEncoding.forward(m, tensor)
    finally:
        m.cached_penc = None


def _conv(m: torch.nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """A `GConv2d` on a 4-D map."""
    return torch.nn.Conv2d.forward(m, x)


def _mlx_block(m: MaskUpsampleBlock, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
    """`MaskUpsampleBlock.forward` for one object in 4-D: upsampling and skip sum as one op (`up2_skip`)."""
    block = m.out_conv
    g = up2_skip(x, skip)
    residual = g if isinstance(block.downsample, torch.nn.Identity) else _conv(block.downsample, g)
    return _conv(block.conv2, F.relu(_conv(block.conv1, F.relu(g)))) + residual


def _mlx_image_block(m: MaskUpsampleBlock, x: torch.Tensor, image: torch.Tensor, proj: torch.nn.Conv2d) -> torch.Tensor:
    """The full-size `MaskUpsampleBlock` (its skip is a 1x1 convolution of the image) without the 64-channel sums.

    Upstream: `g = up(x) + proj(image)`, `conv2(relu(conv1(relu(g)))) + down(g)` with `down` a 1x1 convolution. The
    ReLU input is one `up2_proj` (upsampling, projection and ReLU in one pass). `down` is linear and the bilinear
    weights sum to one, so `down(g) = up(down(x)) + (down . proj)(image)`: `down` runs at half size and its sum is a
    second `up2_proj` with the composed weights. Neither `proj(image)` nor the pre-ReLU `g` (1080p: 64 channels at
    full size each) is ever a buffer.
    """
    block = m.out_conv
    down = cast("torch.nn.Conv2d", block.downsample)  # a 1x1 conv in this block (see above)
    w, b = to_float32(proj.weight.flatten(1)), to_float32(cast("torch.Tensor", proj.bias))
    dw = to_float32(down.weight.flatten(1))
    residual = up2_proj(_conv(down, x), image, dw @ w, dw @ b)
    return _conv(block.conv2, F.relu(_conv(block.conv1, up2_proj(x, image, w, b, relu=True)))) + residual


def _mlx_decode(  # noqa: PLR0913 - upstream's signature
    m: MaskDecoder,
    ms_image_feat: list[torch.Tensor],
    memory_readout: torch.Tensor,
    sensory: torch.Tensor,
    *,
    chunk_size: int = -1,
    update_sensory: bool = True,
    seg_pass: bool = False,
    last_mask: torch.Tensor | None = None,
    sigmoid_residual: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`MaskDecoder.forward` for one object, for the MLX replay: 4-D maps and fused full-size passes.

    The same arithmetic as upstream up to rounding (see `_mlx_image_block`); the sensory update pools the decoder map
    and the logits separately (the area mean of a concatenation is the concatenation of the means), so the 17-channel
    full-size concatenation does not exist. Several objects take upstream's path.
    """
    b, k = memory_readout.shape[:2]
    sizes = [x.shape[-2:] for x in ms_image_feat]
    doubling = all(2 * s[0] == t[0] and 2 * s[1] == t[1] for s, t in itertools.pairwise(sizes))
    if k != 1 or not doubling or sizes[-1][0] % 16 or sizes[-1][1] % 16:
        return MaskDecoder.forward(
            m, ms_image_feat, memory_readout, sensory, chunk_size=chunk_size, update_sensory=update_sensory,
            seg_pass=seg_pass, last_mask=last_mask, sigmoid_residual=sigmoid_residual,
        )  # fmt: skip
    t8, t4, t2, t1 = m.decoder_feat_proc.transforms
    p16 = memory_readout.flatten(0, 1)
    p8 = _mlx_block(m.up_16_8, p16, t8(ms_image_feat[1]))
    p4 = _mlx_block(m.up_8_4, p8, t4(ms_image_feat[2]))
    p2 = _mlx_block(m.up_4_2, p4, t2(ms_image_feat[3]))
    p1 = _mlx_image_block(m.up_2_1, p2, ms_image_feat[4], cast("torch.nn.Conv2d", t1))
    logits = (m.pred_seg if seg_pass else m.pred_mat)(F.relu(to_float32(p1)))
    if last_mask is not None:
        logits = last_mask + ((torch.sigmoid(logits) - 0.5) * 2 if sigmoid_residual else logits)
    if update_sensory:
        u = m.sensory_update
        g = (
            _conv(u.g16_conv, p16)
            + _conv(u.g8_conv, area_pool(p8, 2))
            + _conv(u.g4_conv, area_pool(p4, 4))
            + _conv(u.g2_conv, area_pool(p2, 8))
            + _conv(u.g1_conv, torch.cat([area_pool(p1, 16), area_pool(logits, 16).to(p1.dtype)], 1))
        )
        h = to_float32(sensory)
        values = _conv(u.transform, torch.cat([to_float32(g), h.flatten(0, 1)], 1))
        sensory = _recurrent_update(h, values.view(b, k, *values.shape[1:]))
    return sensory, logits.view(b, k, *logits.shape[-2:])


class _GraphPortable(Portable):
    """`Portable` for the MLX graph arm, which exports its stages as graphs.

    The positional encodings keep no cache (an export's tensor must not outlive it) and the decoder is `_mlx_decode`.
    """

    def __init__(self, ctx: Context) -> None:
        """Build the network, then install the two."""
        super().__init__(ctx)
        for m in self.net.modules():
            if isinstance(m, PositionalEncoding):
                override(m, _uncached_encoding)
        override(self.net.mask_decoder, _mlx_decode)


def _mlx_runner() -> type[Runner]:
    """The MLX runner: the tensor stages as MLX graphs, the frame's multi-scale features kept on MLX between them.

    The stages (frame and mask encoders, readout, fusion, object transformer, decoder) are MLX graphs; the memory bank
    and the loop stay PyTorch on the CPU. The sensory memory enters a float16 replay as float32 (it is updated in
    float32, as upstream under autocast). The loop only hands the encoder's multi-scale features to the decoder, so
    they stay `mx.array`s (1080 x 1920: 0.4 GB per frame, copied to the host and back otherwise).
    """
    ported = mlx_wrap.port(
        _GraphPortable,
        attrs=(),
        methods=(
            "_frame_features",
            "_encode_mask",
            "_segment",
            "_affinity_readout",
            "net.pred_uncertainty",
            "net.pixel_fusion",
            "net.readout_query",
        ),
        prune=True,
        fp32_inputs=("sensory",),
    )

    class Mlx(ported):  # ty: ignore[unsupported-base]
        """The ported runner with the multi-scale features passed from the encoder to the decoder on MLX."""

        def __init__(self, ctx: Context) -> None:
            """Port the stages, then route the features around the host."""
            super().__init__(ctx)
            from fastforks._core.mlx import mx, to_torch  # noqa: PLC0415 - MLX only

            features, segment = self._frame_features, self._segment

            def frame_features(image: torch.Tensor, last_feats: Any) -> Any:  # noqa: ANN401 - upstream
                ms, *rest = features.raw(image, last_feats)
                mx.eval(ms, rest)
                return (ms, *(to_torch(x) for x in rest))

            def decode(ms: Any, memory_readout: torch.Tensor, sensory: torch.Tensor, **kwargs: Any) -> Any:  # noqa: ANN401
                out = segment.raw(ms, memory_readout, sensory, **kwargs)
                return tuple(to_torch(x) if isinstance(x, mx.array) else x for x in out)

            self._frame_features = frame_features
            self._segment = decode

    return Mlx


# MLX: `mlx.RUNNERS` (torch-free)
RUNNERS = {"portable": Portable, "kernels": Kernels}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": _mlx_runner()}
