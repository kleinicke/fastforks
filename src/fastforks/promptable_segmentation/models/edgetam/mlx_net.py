"""EdgeTAM's image encoder on Apple MLX (`device="mlx"`): the RepViT-M1 trunk and SAM 2's folded FPN neck.

The trunk is timm's `repvit_m1` with its parallel branches and BatchNorms folded (`fuse`, then `conv + BN` into one
convolution), written out channels-last with the shared CNN blocks (`libnet.mlx_cnn`: depthwise kernel, pointwise
convolutions as one GEMM, squeeze-excitation gates). The four stage outputs feed `fast.Neck` exactly as in the torch
runner: the deepest level's lateral is upsampled (nearest, 2x) into level 2's, the two shallow levels' laterals are
folded with the decoder's `conv_s1` / `conv_s0`. The prompt side is SAM 2's (`sam2.mlx_heads`).

The builder reads every weight through `mlx_port.tensor` (`mlx_cnn._mx`, `sam2.mlx_net.arr`), so a load replays the
conversion cache without a PyTorch network.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastforks._core.mlx import mx, to_mx, to_torch
from fastforks.promptable_segmentation.models.sam2.mlx_net import Twins, arr
from fastforks.shared import libnet
from fastforks.shared.libnet import mlx_cnn
from fastforks.shared.mlx_skeleton import Node, class_name

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch

    from fastforks.promptable_segmentation.models.sam2.fast import Lin, Neck


def _rep_block(block: Any, dtype: mx.Dtype) -> Callable[[mx.array], mx.array]:  # noqa: ANN401 - a timm `RepViTBlock`
    """A fused block with its 3 x 3 depthwise token mixer on the depthwise kernel."""
    return mlx_cnn._rep_block(block, dtype, dw_kernel=True)  # noqa: SLF001


CHUNK = 4  # ops per compiled function (evaluated asynchronously one after another)


def _stage(stage: Any, dtype: mx.Dtype) -> list[Callable[[mx.array], mx.array]]:  # noqa: ANN401 - a timm `RepVitStage`
    """A fused `RepVitStage` (downsample, then blocks) as compiled functions of `CHUNK` ops on channels-last maps."""
    ops = []
    down = stage.downsample
    if class_name(down) != "Identity":
        ops += [
            _rep_block(down.pre_block, dtype),
            mlx_cnn._conv(down.spatial_downsample, None, dtype, dw_kernel=True),  # noqa: SLF001
            mlx_cnn._conv(down.channel_downsample, None, dtype),  # noqa: SLF001
            mlx_cnn._rep_mlp(down.ffn, dtype),  # noqa: SLF001
        ]
    ops += [_rep_block(block, dtype) for block in stage.blocks]
    return [mx.compile(mlx_cnn._chain(*ops[i : i + CHUNK])) for i in range(0, len(ops), CHUNK)]  # noqa: SLF001


class MlxEncoder:
    """The RepViT trunk and the folded neck of one loaded EdgeTAM on MLX (as `sam2.mlx_net.MlxEncoder`)."""

    def __init__(self, body: Any, neck: Neck, dtype_name: str, twins: Twins | None = None) -> None:  # noqa: ANN401
        """Fold and copy the weights of timm's `FeatureListNet` `body` and the neck."""
        if not isinstance(body, Node):  # a `Node` is the structure as stored: already fused
            libnet.timm().models.repvit.RepVit.fuse(body)  # the trunk's own fuse, on the `FeatureListNet`
        dtype = getattr(mx, dtype_name)
        self.twins, self.dtype = twins, dtype
        self.stem = mlx_cnn._chain(  # noqa: SLF001
            mlx_cnn._conv(body.stem.conv1, None, dtype),  # noqa: SLF001
            mlx_cnn._gelu,  # noqa: SLF001
            mlx_cnn._conv(body.stem.conv2, None, dtype),  # noqa: SLF001
        )
        self.stages = [_stage(getattr(body, f"stages_{i}"), dtype) for i in range(4)]

        def lin(t: Lin) -> Callable[[mx.array], mx.array]:
            w, b = arr(t[0].T, dtype), arr(t[1], dtype)
            return lambda x: mx.addmm(b, x.astype(dtype), w).astype(mx.float32)

        self.top, self.mid, self.s1, self.s0 = lin(neck.top), lin(neck.mid), lin(neck.s1), lin(neck.s0)
        self.no_mem = arr(neck.no_mem, mx.float32)

    def features(self, x: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Normalised `[B, S, S, 3]` -> float32 channels-last `(image_embed, feat_s1, feat_s0)`."""
        x = self.stem(x.astype(self.dtype))
        feats = []
        for stage in self.stages:
            for chunk in stage:
                x = chunk(x)
                mx.async_eval(x)
            feats.append(x)
        f0, f1, f2, f3 = feats
        top = self.top(f3)
        b, h, w, c = top.shape
        up = mx.broadcast_to(top[:, :, None, :, None], (b, h, 2, w, 2, c)).reshape(b, 2 * h, 2 * w, c)
        return self.mid(f2) + up + self.no_mem, self.s1(f1), self.s0(f0)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Normalised NCHW `[B, 3, S, S]` -> float32 NCHW `image_embed`, `feat_s1`, `feat_s0` (as `fast.neck`)."""
        out = self.features(to_mx(image.float().permute(0, 2, 3, 1)))
        mx.eval(*out)
        keys = ("image_embed", "feat_s1", "feat_s0")
        if self.twins is not None:  # views of the channels-last copies; the MLX arrays are found again by them
            return {k: self.twins.tensor(a) for k, a in zip(keys, out, strict=True)}
        return {k: to_torch(a).permute(0, 3, 1, 2).contiguous() for k, a in zip(keys, out, strict=True)}
