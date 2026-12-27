"""Google's TFLite files -> the state dicts of `net.py`, as NumPy arrays (no torch: the MLX port reads them too).

The files name no weights, so they are read in the order the graph uses them: every fully connected layer and
convolution with its bias, every LayerNorm's scale and bias, and the constants of the first cross-attentions.
"""

from __future__ import annotations

import mmap
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.errors import CheckpointMismatchError
from fastforks.shared.tflite_parse import parse

from .params import EPS, Params

if TYPE_CHECKING:
    from collections.abc import Iterator

    from fastforks.shared.tflite_parse import Graph, Op

_ADD, _CONV, _DEPTHWISE, _LINEAR, _MUL, _SUB, _MATMUL = 0, 3, 4, 9, 18, 41, 126  # TFLite operator codes
_CAMERA_GRAPH = 1  # fixed: gmr_head's signature `inference_with_camera_to_image`
_MEAN, _STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # fixed: ImageNet (folded into the ViT's patch weights)
_FILE = "the GNM network file"
_BLOCKS = 24  # fixed: architecture (ViT-L)


class _Reader:
    """The graph's weights in execution order."""

    def __init__(self, graph: Graph) -> None:
        self.g = graph
        self.users: dict[int, list[Op]] = {}
        for op in graph.ops:
            for i in op.inputs:
                self.users.setdefault(i, []).append(op)
        self.items = self._walk()
        self.state: dict[str, np.ndarray] = {}

    def _walk(self) -> Iterator[tuple[str, tuple[np.ndarray, ...]]]:
        c = self.g.consts
        for op in self.g.ops:
            constant = [c[i] for i in op.inputs if i in c]
            if op.code == _LINEAR or op.code in (_CONV, _DEPTHWISE):
                yield "linear" if op.code == _LINEAR else "conv", tuple(constant)
            elif op.code == _MATMUL and constant:
                yield "matrix", (constant[0],)
            elif op.code == _SUB and len(constant) == 2:  # noqa: PLR2004 - mean(x^2) - mean(x)^2 of constant queries
                yield "variance", (constant[0] - constant[1],)
            elif op.code == _MUL and constant and constant[0].size > 8 and constant[0].size == constant[0].shape[-1]:  # noqa: PLR2004 - not the camera frequencies
                (scaled,) = self.users[op.outputs[0]]  # (x - mean) * (scale * rstd) + bias
                (shifted,) = self.users[scaled.outputs[0]]
                centred = [c[i] for i in scaled.inputs if i in c]
                bias = next(c[i] for i in shifted.inputs if i in c)
                yield "norm", (constant[0], bias, *centred)
            elif op.code == _ADD and constant and constant[0].ndim >= 3 and constant[0].shape[-2] > 1:  # noqa: PLR2004 - [1, N, D]
                yield "table", (constant[0],)

    def take(self, kind: str) -> tuple[np.ndarray, ...]:
        """The next weights, which must be of `kind`."""
        got, values = next(self.items, ("end", ()))
        if got != kind:
            msg = f"{got} where a {kind} belongs"
            raise CheckpointMismatchError(_FILE, msg)
        return values

    def put(self, name: str, value: np.ndarray, *, scale: float = 1.0) -> None:
        self.state[name] = np.array(value, np.float32) * np.float32(scale)

    def linear(self, name: str, *, scale: float = 1.0) -> None:
        weight, *bias = self.take("linear")
        self.put(f"{name}.weight", weight, scale=scale)
        if bias:
            self.put(f"{name}.bias", bias[0], scale=scale)

    def norm(self, name: str) -> None:
        scale, bias = self.take("norm")
        self.put(f"{name}.weight", scale.reshape(-1))
        self.put(f"{name}.bias", bias.reshape(-1))

    def attention(self, name: str, width: int) -> None:
        """Keys, values, queries (the file's have the softmax scale `width ** -0.5` folded in) and the output."""
        self.linear(f"{name}.k")
        self.linear(f"{name}.v")
        self.linear(f"{name}.q", scale=width**0.5)
        self.linear(f"{name}.out")

    def mlp(self, name: str) -> None:
        self.norm(f"{name}.norm")
        self.linear(f"{name}.fc1")
        self.linear(f"{name}.fc2")

    def self_attention(self, name: str, width: int) -> None:
        self.norm(f"{name}.norm")
        self.attention(f"{name}.attn", width)

    def cross_attention(self, name: str, width: int) -> None:
        self.norm(f"{name}.norm")
        self.norm(f"{name}.norm_context")
        self.attention(f"{name}.attn", width)

    def first(self, name: str, heads: int) -> None:
        """A first cross-attention with projected constant queries `[1, H, N, d]` (GLR)."""
        self.norm(f"{name}.norm")
        self.linear(f"{name}.k")
        self.linear(f"{name}.v")
        (query,) = self.take("matrix")
        self.linear(f"{name}.out")
        (residual,) = self.take("table")
        self.query(name, query.reshape(1, heads, -1, query.shape[-1]), residual)

    def query(self, name: str, query: np.ndarray, residual: np.ndarray) -> None:
        self.put(f"{name}.query", query, scale=query.shape[-1] ** 0.5)
        self.put(f"{name}.residual", residual)

    def conv(self, name: str, *, depthwise: bool = False) -> None:
        weight, bias = self.take("conv")
        self.put(f"{name}.weight", weight.transpose(3, 0, 1, 2) if depthwise else weight.transpose(0, 3, 1, 2))
        self.put(f"{name}.bias", bias)


def _vit(r: _Reader, graph: Graph) -> None:
    """The vendored ViT's state; its patch weights take the ImageNet-normalised image instead of 0..255 pixels."""
    weight, bias = r.take("conv")
    mean, std = (np.array(v, np.float32) * 255 for v in (_MEAN, _STD))
    r.put("vit.patch_embed.proj.weight", (weight * std).transpose(0, 3, 1, 2))
    r.put("vit.patch_embed.proj.bias", bias + (weight * mean).sum((1, 2, 3), dtype=np.float64))
    (table,) = r.take("table")
    dim = table.shape[-1]
    r.put("vit.pos_embed", np.concatenate((np.zeros((1, 1, dim), np.float32), table.reshape(1, -1, dim)), 1))
    prefix = next(v for v in graph.consts.values() if v.shape == (1, 2, dim))  # two tokens, positions included
    r.put("vit.cls_token", prefix[:, :1])
    r.put("vit.register_tokens", prefix[:, 1:])
    r.put("vit.mask_token", np.zeros((1, dim), np.float32))
    for i in range(_BLOCKS):
        b = f"vit.blocks.{i}"
        r.norm(f"{b}.norm1")
        r.attention("a", 64)
        a = r.state
        for part in ("weight", "bias"):
            a[f"{b}.attn.qkv.{part}"] = np.concatenate([a.pop(f"a.{n}.{part}") for n in "qkv"])
            a[f"{b}.attn.proj.{part}"] = a.pop(f"a.out.{part}")
        r.norm(f"{b}.norm2")
        r.linear(f"{b}.mlp.fc1")
        r.linear(f"{b}.mlp.fc2")
    r.norm("vit.norm")


def _conv_encoder(r: _Reader) -> None:
    r.conv("encoder.convs.stem")
    for i in range(16):
        r.conv(f"encoder.convs.stages.{i}.expand")
        r.conv(f"encoder.convs.stages.{i}.depthwise", depthwise=True)
        r.conv(f"encoder.convs.stages.{i}.project")
    (resample,) = r.take("matrix")
    r.take("matrix")  # the same matrix for the other axis
    r.put("encoder.resample", resample)
    for i in range(2):
        r.self_attention(f"encoder.blocks.{i}.0", 24)
        r.mlp(f"encoder.blocks.{i}.1")


def _landmark_decoder(r: _Reader, p: Params) -> None:
    width = p.dim // p.heads
    r.linear("decoder.neck")
    r.first("decoder.tokens", p.heads)
    r.mlp("decoder.tokens_mlp")
    for i in range(2):
        r.self_attention(f"decoder.blocks.{i}.0", width)
        r.mlp(f"decoder.blocks.{i}.1")
    r.first("decoder.landmarks", p.heads)
    r.mlp("decoder.landmarks_mlp")
    for i in range(p.layers + 1):
        if i:
            r.cross_attention(f"decoder.layers.{i - 1}.0", width)
            r.mlp(f"decoder.layers.{i - 1}.1")
        r.norm(f"decoder.norms.{i}")
        r.linear(f"decoder.steps.{i}")
    r.linear("decoder.log_variance")


def _mesh_decoder(r: _Reader, p: Params) -> None:
    width = p.dim // p.heads
    r.linear("decoder.camera.0")
    r.norm("decoder.camera.1")
    r.linear("decoder.camera.3")
    (variance,) = r.take("variance")
    scale, bias, centred = r.take("norm")
    query = centred * (scale / np.sqrt(variance[..., None] + np.float32(EPS))) + bias
    r.norm("decoder.tokens.norm")
    r.linear("decoder.tokens.k")
    r.linear("decoder.tokens.v")
    weight, offset = r.take("linear")
    query = (query @ weight.T + offset).reshape(1, -1, p.heads, width).transpose(0, 2, 1, 3)
    r.linear("decoder.tokens.out")
    r.query("decoder.tokens", query, *r.take("table"))
    r.mlp("decoder.tokens_mlp")
    for i in range(p.layers):
        r.self_attention(f"decoder.layers.{i}.0", width)
        r.cross_attention(f"decoder.layers.{i}.1", width)
        r.mlp(f"decoder.layers.{i}.2")
    r.norm("decoder.norm")
    for head in ("rotations", "translation", "identity", "expression"):
        r.linear(f"decoder.{head}")


def read(path: Path, p: Params) -> dict[str, np.ndarray]:
    """The float32 state dict of `path` (a `model.tflite`) for the network of `p`."""
    with Path(path).open("rb") as f:
        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)  # unmapped with the last view of it
    graph = parse(data, _CAMERA_GRAPH if p.head == "mesh" else 0)
    r = _Reader(graph)
    if p.encoder == "vitl":
        _vit(r, graph)
    else:
        _conv_encoder(r)
    (_landmark_decoder if p.head == "landmarks" else _mesh_decoder)(r, p)
    if (left := next(r.items, None)) is not None:
        msg = f"{left[0]} after the last layer"
        raise CheckpointMismatchError(_FILE, msg)
    return r.state
