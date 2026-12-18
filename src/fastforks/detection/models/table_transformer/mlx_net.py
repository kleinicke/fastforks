"""Table Transformer (ResNet-18 + pre-norm encoder-decoder transformer) on Apple MLX, hand-written: NHWC, the run dtype.

The network of `model.Portable._network`: the normalised image `[1, 3, h, w]` float32 -> (class logits `[1, Q, C + 1]`,
sigmoid boxes `[1, Q, 4]`), both float32. DETR's MLX pieces (`detr.mlx_net`: the stem's max pool, the attention with
the self-attention's queries and keys as one GEMM, the sine position table) with ResNet-18 BasicBlocks (FrozenBatchNorm
folded, the graph translator's conv dispatch) and TATR's pre-norm layers: a norm before each sub-layer, a final norm
after each stack. The class and box heads run in float32 (as the float16 PyTorch runner keeps them).
"""

# ruff: noqa: ANN401 - the network's torch modules

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastforks._core.mlx import mx
from fastforks.detection.models.detr import mlx_net as detr
from fastforks.shared.cspnext import mlx_net as csp
from fastforks.shared.swin_sr import mlx_net as swin

if TYPE_CHECKING:
    from collections.abc import Callable

    Layer = Callable[[mx.array], mx.array]

LAYOUT = "tatr-v1"
SOURCES = (Path(__file__), Path(__file__).with_name("net.py"), Path(detr.__file__), Path(csp.__file__))
GRAPH = detr.GRAPH
SIZES = 8  # feature map sizes whose positional encodings are kept


def _block(blk: Any, dtype: mx.Dtype) -> Layer:
    """The torchvision `BasicBlock`: `relu(conv2(relu(conv1 x)) + shortcut x)`."""
    c1, c2 = (csp.conv(getattr(blk, n), dtype, GRAPH) for n in ("conv1", "conv2"))
    down = None if blk.downsample is None else csp.conv(blk.downsample[0], dtype, GRAPH)

    def apply(x: mx.array) -> mx.array:
        return detr._relu(c2(detr._relu(c1(x))) + (x if down is None else down(x)))  # noqa: SLF001 - shared helper

    return apply


class Network:
    """`TableTransformer.forward`: normalised `[1, 3, h, w]` float32 -> (logits, boxes) float32."""

    def __init__(self, net: Any, dtype: str) -> None:
        """The arrays of `net` (float32, or the meta skeleton on a cache hit) in `dtype`."""
        dt = getattr(mx, dtype)
        self.dtype = dt
        bb = net.backbone
        c1 = csp.conv(bb.conv1, dt, GRAPH)
        self.stem = csp.stepped(lambda x: detr.max_pool(detr._relu(c1(x.transpose(0, 2, 3, 1).astype(dt)))))  # noqa: SLF001
        self.backbone = csp.stepped(
            self._stages([_block(b, dt) for s in (bb.layer1, bb.layer2, bb.layer3, bb.layer4) for b in s])
        )
        self.proj = csp.conv(net.input_proj, dt, GRAPH)
        tr = net.transformer
        self.d = int(net.query_embed.weight.shape[1])
        heads = int(tr.decoder.layers[0].self_attn.heads)
        att = detr._Attention  # noqa: SLF001 - shared with DETR
        norm, ffn = detr._norm, detr._ffn  # noqa: SLF001
        self.enc = [
            (att(e.self_attn, dt, heads, fused_qk=True), norm(e.norm1, dt), ffn(e, dt), norm(e.norm2, dt))
            for e in tr.encoder.layers
        ]
        self.enc_norm = norm(tr.encoder.norm, dt)
        self.dec = [
            (
                att(d.self_attn, dt, heads, fused_qk=True),
                att(d.multihead_attn, dt, heads, fused_qk=False),
                norm(d.norm1, dt),
                norm(d.norm2, dt),
                ffn(d, dt),
                norm(d.norm3, dt),
            )
            for d in tr.decoder.layers
        ]
        self.qpos = swin.arr(net.query_embed.weight, dt)
        self.final = norm(tr.decoder.norm, dt)
        self.cls = swin.linear(net.class_embed, mx.float32)
        self.box = [swin.linear(layer, mx.float32) for layer in net.bbox_embed.layers]
        self.pos: dict[tuple[int, int], mx.array] = {}
        self.encode = csp.stepped(self._encoder)
        self.head = csp.stepped(self._decoder)

    @staticmethod
    def _stages(blocks: list[Layer]) -> Layer:
        def apply(x: mx.array) -> mx.array:
            for b in blocks:
                x = b(x)
            return x

        return apply

    def _encoder(self, y: mx.array, pos: mx.array) -> mx.array:
        """ResNet features `[1, h, w, 512]` -> the normed encoder memory `[1, h w, d]`."""
        src = self.proj(y)
        mem = src.reshape(src.shape[0], -1, self.d)
        for att, n1, ffn, n2 in self.enc:
            h = n1(mem)
            mem = mem + att.self_attn(h + pos, h)
            mem = mem + ffn(n2(mem))
        return self.enc_norm(mem)

    def _decoder(self, mem: mx.array, pos: mx.array) -> tuple[mx.array, mx.array]:
        """The encoder's memory `[1, h w, d]` -> (logits, boxes)."""
        b = mem.shape[0]
        qpos = mx.broadcast_to(self.qpos[None], (b, *self.qpos.shape))
        out = mx.zeros_like(qpos)
        kpos = mem + pos
        for sa, ca, n1, n2, ffn, n3 in self.dec:
            h = n1(out)
            out = out + sa.self_attn(h + qpos, h)
            out = out + ca.cross(n2(out) + qpos, kpos, mem)
            out = out + ffn(n3(out))
        out = self.final(out).astype(mx.float32)
        logits = swin.dense(out, *self.cls)
        y = out
        for i, (w, bias) in enumerate(self.box):
            y = swin.dense(y, w, bias)
            if i < len(self.box) - 1:
                y = detr._relu(y)  # noqa: SLF001
        return logits, mx.sigmoid(y)

    def _pos(self, h: int, w: int) -> mx.array:
        p = self.pos.get((h, w))
        if p is None:
            p = mx.array(detr.sine_position(h, w, self.d)).astype(self.dtype)[None]
            mx.eval(p)
            if len(self.pos) >= SIZES:
                self.pos.clear()
            self.pos[h, w] = p
        return p

    def forward(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """The network on `[1, 3, h, w]` float32 (the steps)."""
        y = self.backbone(self.stem(x))
        pos = self._pos(y.shape[1], y.shape[2])
        return self.head(self.encode(y, pos), pos)

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """`forward` with its steps, evaluated."""
        csp.options(GRAPH)
        out = csp.steps(self.forward, x)
        mx.eval(out)
        return out


def network(net: Any, dtype: str) -> Network:
    """The MLX network of a `TableTransformer` (float32 or meta skeleton) in `dtype`."""
    return Network(net, dtype)
