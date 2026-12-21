"""RetinaNet R50-FPN with torchvision's state-dict names (inference only, FrozenBatchNorm folded at load).

Layout of torchvision's `retinanet_resnet50_fpn` (v1): ResNet-50 (stride in the 3 x 3 conv of a bottleneck), an FPN
over `layer2` .. `layer4` (P3 .. P5; P6 and P7 are 3 x 3 stride-2 convs, P6 on P5, P7 on `relu(P6)`), and one
classification and one regression head shared by all levels (4 x (3 x 3 conv + ReLU), then a 3 x 3 conv to
`A * classes` / `A * 4` outputs per cell). The forward pass of the whole detector is in `model.py`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.checkpoint import mismatch_details
from fastforks._core.errors import CheckpointMismatchError
from fastforks.shared.bn_fold import fold_conv_bn

if TYPE_CHECKING:
    from .params import Arch

BN_EPS = 1e-5  # fixed: torchvision FrozenBatchNorm2d default
BLOCKS = (3, 4, 6, 3)  # fixed: ResNet-50
FPN_DIM = 256  # fixed: torchvision RetinaNet FPN / head width
ANCHORS = 9  # fixed: 3 sizes x 3 aspect ratios per cell
LEVELS = 5  # fixed: P3 .. P7


def _conv(cin: int, cout: int, k: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(cin, cout, k, stride, k // 2)


class Bottleneck(nn.Module):
    """torchvision `Bottleneck`: 1 x 1, 3 x 3 (strided), 1 x 1, projection shortcut where the shape changes."""

    def __init__(self, cin: int, mid: int, stride: int) -> None:
        """Convs with the folded BatchNorm as biases."""
        super().__init__()
        cout = mid * 4
        self.conv1 = _conv(cin, mid, 1)
        self.conv2 = _conv(mid, mid, 3, stride)
        self.conv3 = _conv(mid, cout, 1)
        self.downsample = nn.Sequential(_conv(cin, cout, 1, stride)) if cin != cout else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`relu(conv3(relu(conv2(relu(conv1(x))))) + shortcut(x))`."""
        y = self.conv3(F.relu(self.conv2(F.relu(self.conv1(x)))))
        return F.relu(y + (x if self.downsample is None else self.downsample(x)))


class Body(nn.Module):
    """The ResNet-50 stem and stages `layer1` .. `layer4`."""

    def __init__(self) -> None:
        """Untrained ResNet-50."""
        super().__init__()
        self.conv1 = _conv(3, 64, 7, 2)
        stages = []
        cin, mid = 64, 64
        for i, n in enumerate(BLOCKS):
            stages.append(
                nn.Sequential(
                    *(Bottleneck(cin if j == 0 else mid * 4, mid, 2 if i > 0 and j == 0 else 1) for j in range(n))
                )
            )
            cin, mid = mid * 4, mid * 2
        self.layer1, self.layer2, self.layer3, self.layer4 = stages

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """The maps of `layer2`, `layer3` and `layer4` (strides 8, 16, 32)."""
        x = F.max_pool2d(F.relu(self.conv1(x)), 3, 2, 1)
        c3 = self.layer2(self.layer1(x))
        c4 = self.layer3(c3)
        return [c3, c4, self.layer4(c4)]


class _P6P7(nn.Module):
    """torchvision `LastLevelP6P7`: the two stride-2 convs."""

    def __init__(self) -> None:
        """Untrained convs."""
        super().__init__()
        self.p6 = _conv(FPN_DIM, FPN_DIM, 3, 2)
        self.p7 = _conv(FPN_DIM, FPN_DIM, 3, 2)


class Fpn(nn.Module):
    """torchvision `FeaturePyramidNetwork` with `LastLevelP6P7(256, 256)`."""

    def __init__(self) -> None:
        """Lateral and output convs of P3 .. P5, the P6 and P7 convs."""
        super().__init__()
        self.inner_blocks = nn.ModuleList(nn.Sequential(_conv(c, FPN_DIM, 1)) for c in (512, 1024, 2048))
        self.layer_blocks = nn.ModuleList(nn.Sequential(_conv(FPN_DIM, FPN_DIM, 3)) for _ in range(3))
        self.extra_blocks = _P6P7()

    def forward(self, c: list[torch.Tensor]) -> list[torch.Tensor]:
        """`[c3, c4, c5]` -> `[p3, p4, p5, p6, p7]`."""
        last = self.inner_blocks[2](c[2])
        outs = [self.layer_blocks[2](last)]
        for i in (1, 0):
            last = self.inner_blocks[i](c[i]) + F.interpolate(last, size=c[i].shape[-2:], mode="nearest")
            outs.insert(0, self.layer_blocks[i](last))
        p6 = self.extra_blocks.p6(outs[-1])  # use_P5: in_channels == out_channels
        return [*outs, p6, self.extra_blocks.p7(F.relu(p6))]


class Backbone(nn.Module):
    """`body` (ResNet) and `fpn`."""

    def __init__(self) -> None:
        """Untrained backbone."""
        super().__init__()
        self.body = Body()
        self.fpn = Fpn()


class _Head(nn.Module):
    """Four 3 x 3 conv + ReLU, then a 3 x 3 conv to `out` channels per cell."""

    def __init__(self, out: int, name: str) -> None:
        """`name`: the output conv's attribute (`cls_logits` / `bbox_reg`)."""
        super().__init__()
        self.conv = nn.Sequential(*(nn.Sequential(_conv(FPN_DIM, FPN_DIM, 3)) for _ in range(4)))
        setattr(self, name, _conv(FPN_DIM, out, 3))
        self._out = name

    def forward(self, x: torch.Tensor, k: int) -> torch.Tensor:
        """`[B, C, H, W]` -> `[B, H * W * A, k]` (anchors of a cell consecutive)."""
        for block in self.conv:
            x = F.relu(block(x))
        y = getattr(self, self._out)(x)
        n, _, h, w = y.shape
        return y.view(n, ANCHORS, k, h, w).permute(0, 3, 4, 1, 2).reshape(n, -1, k)


class Heads(nn.Module):
    """`classification_head` and `regression_head`."""

    def __init__(self, a: Arch) -> None:
        """Heads for `a.num_classes` classes."""
        super().__init__()
        self.classification_head = _Head(ANCHORS * a.num_classes, "cls_logits")
        self.regression_head = _Head(ANCHORS * 4, "bbox_reg")
        self.num_classes = a.num_classes


class RetinaNet(nn.Module):
    """torchvision `RetinaNet` parameters and the dense forward pass (backbone, FPN, heads)."""

    def __init__(self, a: Arch) -> None:
        """Untrained network."""
        super().__init__()
        self.backbone = Backbone()
        self.head = Heads(a)

    def forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor], list[tuple[int, int]]]:
        """Normalised padded `[B, 3, H, W]` -> per level logits `[B, h * w * 9, K]`, deltas `[B, ..., 4]`, `(h, w)`."""
        feats = self.backbone.fpn(self.backbone.body(x))
        k = self.head.num_classes
        return (
            [self.head.classification_head(f, k) for f in feats],
            [self.head.regression_head(f, 4) for f in feats],
            [(f.shape[-2], f.shape[-1]) for f in feats],
        )


def convert(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """DeepForest checkpoint (`model.` prefix, torchvision names) -> this network's: BatchNorm folded into the convs.

    Raises:
        CheckpointMismatchError: a BatchNorm without its conv or with a conv of another channel count.
    """
    sd = {k.removeprefix("model."): v for k, v in sd.items()}
    out: dict[str, torch.Tensor] = {}
    norms = {k.rsplit(".", 1)[0] for k in sd if k.endswith(".running_mean")}
    for k, v in sd.items():
        if k.rsplit(".", 1)[0] in norms or k.endswith(".num_batches_tracked"):
            continue
        out[k] = v
    for bn in norms:
        head, _, tail = bn.rpartition(".")
        conv = f"{head}.{tail.replace('bn', 'conv')}" if tail.startswith("bn") else f"{head}.{int(tail) - 1}"
        g, b, m, v = (sd[f"{bn}.{n}"] for n in ("weight", "bias", "running_mean", "running_var"))
        w = sd.get(f"{conv}.weight")
        if w is None or w.shape[0] != m.shape[0]:
            what = "deepforest checkpoint"
            details = (
                f"the checkpoint has no {conv}.weight (BatchNorm {bn})"
                if w is None
                else mismatch_details((), (), [(f"{conv}.weight", str(list(w.shape)), f"[{m.shape[0]}, ...]")])
            )
            raise CheckpointMismatchError(what, details)
        out[f"{conv}.weight"], out[f"{conv}.bias"] = fold_conv_bn(
            w, None, g, b, m, v, BN_EPS, dtype=torch.float64, dtype_out=w.dtype
        )
    return out
