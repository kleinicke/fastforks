"""The MLX runner of an nnU-Net family: every fold network of every part runs on MLX.

A 3D U-Net with 3x3x3 kernels, plain or residual encoder (`mlx_net.supported`: TotalSegmentator's), is
`mlx_net.MlxUNet`, written in `mlx.core` operations, its parameters converted once into the conversion cache
(`fastforks._core.mlx.converted`): no PyTorch network is built. Any other network is an exported graph
(`fastforks.shared.mlx_graph.MlxModule`).

The input resampling stays PyTorch (CPU). With one fold network, no mirroring and argmax labels (TotalSegmentator),
the sliding window runs on MLX channels-last (`MlxPredictor`): the windows' logits are weighted, summed and decided
there; an `MlxUNet`'s logits that nnU-Net resamples trilinearly back to the volume's grid (TotalSegmentator 3) are
interpolated and decided in one Metal kernel (`mlx_net.trilinear_argmax`) as the depth planes complete. Otherwise
`Predictor` calls `net(window)` window by window.
"""

from __future__ import annotations

import dataclasses
import itertools
from bisect import bisect_right
from functools import cache
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch

from fastforks.shared import mlx_wrap
from fastforks.volume import _resample
from fastforks.volume._nnunet import Predictor, _depth_slices, _labels_dtype, gaussian, sliding_steps

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from fastforks.volume._nnunet import Plan
    from fastforks.volume._runner import Context, Runner


_PLANES = 32  # resampled depth planes per kernel dispatch (bounds a command buffer's time)
_SUMMED = 64  # logit depth planes weighted and added at once (bounds the float32 transients)


def _pieces(physical: slice, local: slice) -> Iterator[tuple[slice, slice]]:
    """`(physical, local)` of `_depth_slices` in pieces of at most `_SUMMED` planes."""
    for i in range(0, local.stop - local.start, _SUMMED):
        n = min(_SUMMED, local.stop - local.start - i)
        yield slice(physical.start + i, physical.start + i + n), slice(local.start + i, local.start + i + n)


class MlxPredictor(Predictor):
    """`Predictor` whose argmax over the heads runs on the GPU (the CPU argmax of 100+ heads is a second per part)."""

    def decide(self, logits: torch.Tensor, c0: int = 0, seg: torch.Tensor | None = None) -> torch.Tensor:
        """`Predictor.decide`; without regions the argmax runs on MLX."""
        if self.plan.regions is not None:
            return super().decide(logits, c0, seg)
        from fastforks._core.mlx import mx, to_mx  # noqa: PLC0415 - MLX only

        dtype = _labels_dtype(self.plan.n_labels)
        idx = mx.argmax(to_mx(logits), axis=0).astype(mx.uint8 if dtype == torch.uint8 else mx.int16)
        mx.eval(idx)
        return torch.from_numpy(np.array(idx))

    def _accumulate(self, x: torch.Tensor, *, full: bool) -> torch.Tensor:
        """`Predictor._accumulate` with the windows, their weighted logit sums and the argmax on MLX, channels-last.

        Only for one `MlxUNet` without mirroring and argmax labels (the rest: `Predictor`'s loop). The rounding is
        `Predictor`'s: each window's logits (run dtype) times the float16 Gaussian, added to the float16 sums and
        rounded. The sums are `[patch depth, H, W, heads]`, so a window's logits are added without a transpose and the
        argmax reads the heads contiguously; one window per network call (two only raise the peak).
        """
        from fastforks._core.mlx import mx, to_mx  # noqa: PLC0415 - MLX only
        from fastforks.volume.mlx_net import MlxUNet  # noqa: PLC0415 - MLX only

        if full or not self._one_plain_net():
            return super()._accumulate(x, full=full)
        net = self.nets[0]
        if not isinstance(net, MlxUNet):
            return self._accumulate_graph(x, net) if _is_graph(net) else super()._accumulate(x, full=full)
        p = self.plan
        k0, k1, k2 = p.patch_size
        self._gauss = gaussian(p.patch_size, x.device)
        g = to_mx(self._gauss)[..., None]
        steps = sliding_steps(x.shape[1:], p.patch_size, self.step)
        d, h, w = x.shape[1:]
        dtype = _labels_dtype(p.n_labels)
        xm = mx.contiguous(to_mx(x).transpose(1, 2, 3, 0).astype(net.dtype))  # [D, H, W, C]
        acc = mx.zeros((k0, h, w, p.n_outputs), dtype=mx.float16)
        labels = torch.empty((d, h, w), dtype=dtype)
        for i, a in enumerate(steps[0]):
            for b in steps[1]:
                for c in steps[2]:
                    ys, xs = slice(b, b + k1), slice(c, c + k2)
                    y = net.logits(xm[None, a : a + k0, ys, xs])[0] * g  # [*patch, heads]
                    for physical, local in _depth_slices(a, k0, k0):
                        acc[physical, ys, xs] = (acc[physical, ys, xs] + y[local]).astype(mx.float16)
                    mx.eval(acc)
                    del y
            end = steps[0][i + 1] if i + 1 < len(steps[0]) else d
            for physical, local in _depth_slices(a, end - a, k0):
                idx = mx.argmax(acc[physical], axis=-1).astype(mx.uint8 if dtype == torch.uint8 else mx.int16)
                if i + 1 < len(steps[0]):
                    acc[physical] = mx.zeros((1,), dtype=mx.float16)
                mx.eval(idx, acc)
                labels[a + local.start : a + local.stop] = torch.from_numpy(np.array(idx))
        return labels

    def _one_plain_net(self) -> bool:
        """One fold network called as `net(x)` (kernels runners replace `forward`), no mirroring, argmax labels."""
        from fastforks.volume._nnunet_runner import Portable  # noqa: PLC0415 - import cycle

        plain = self.forward is None or getattr(self.forward, "__func__", None) is Portable._forward_patch  # noqa: SLF001
        return plain and len(self.nets) == 1 and not self.mirror_axes and self.plan.regions is None

    def _segment(  # noqa: PLR0913 - `Predictor._segment`
        self,
        x: torch.Tensor,
        keep: Sequence[slice],
        shape: Sequence[int],
        current: Sequence[float],
        new: Sequence[float],
        *,
        full: bool,
    ) -> torch.Tensor:
        """`Predictor._segment`; trilinearly resampled logits of one `MlxUNet` (plain forward) stay on MLX."""
        from fastforks.volume.mlx_net import MlxUNet  # noqa: PLC0415 - MLX only

        fn, kw = self.plan.resample_logits
        if (
            full
            and self.plan.dims == 3  # noqa: PLR2004
            and self._one_plain_net()
            and isinstance(self.nets[0], MlxUNet)
            and fn == "resample_torch_fornnunet"
            and not kw.get("is_seg")
            and _resample.lowres_axis(current, new, kw.get("force_separate_z")) is None
        ):
            return self._resampled(x, keep, shape)
        return super()._segment(x, keep, shape, current, new, full=full)

    def _resampled(self, x: torch.Tensor, keep: Sequence[slice], shape: Sequence[int]) -> torch.Tensor:
        """Labels on `shape` of the logits trilinearly resampled from the `keep` part of the padded grid.

        nnU-Net's rounding: float16 sums of the float32 weighted logits, divided by the float16 weight sums. Sums are
        kept for one window depth; the resampled planes are decided as soon as both their source planes are complete.
        """
        from fastforks._core.mlx import mx, to_mx  # noqa: PLC0415 - MLX only
        from fastforks.volume import mlx_net  # noqa: PLC0415 - MLX only

        p = self.plan
        k0, k1, k2 = p.patch_size
        net = cast("mlx_net.MlxUNet", self.nets[0])
        g = to_mx(gaussian(p.patch_size, x.device))
        steps = sliding_steps(x.shape[1:], p.patch_size, self.step)
        d, h, w = x.shape[1:]
        zk, yk, xk = (slice(*s.indices(n)[:2]) for s, n in zip(keep, (d, h, w), strict=True))
        z, ty, tx = (mlx_net.linear_table(s.stop - s.start, n) for s, n in zip((zk, yk, xk), shape, strict=True))
        right = z[0][:, 1].tolist()  # the higher source plane of every target plane
        xm = mx.contiguous(to_mx(x).transpose(1, 2, 3, 0).astype(net.dtype))  # [D, H, W, C]
        sums = _Sums((k0, h, w), p.n_outputs)
        dtype = _labels_dtype(p.n_labels)
        labels = torch.empty(tuple(shape), dtype=dtype)
        previous, done = None, 0
        for i, a in enumerate(steps[0]):
            for b, c in itertools.product(steps[1], steps[2]):
                y = net.features(xm[None, a : a + k0, b : b + k1, c : c + k2])[0]
                mx.eval(y)
                # the head runs per few planes of the window: its logits are never held for the whole patch
                sums.add(lambda s, y=y: net.head(y[s]), g, a, slice(b, b + k1), slice(c, c + k2))
                del y
            last = i + 1 == len(steps[0])
            end = d if last else steps[0][i + 1]
            source, first = sums.means(a, end, (zk, yk, xk), previous, clear=not last)
            if source is None:
                continue
            complete = min(end, zk.stop) - zk.start  # source planes finished so far
            ready = bisect_right(right, complete - 1) if complete < zk.stop - zk.start else shape[0]
            for lo in range(done, ready, _PLANES):
                hi = min(lo + _PLANES, ready)
                idx = mlx_net.trilinear_argmax(source, (z[0][lo:hi] - first, z[1][lo:hi]), ty, tx)
                mx.eval(idx)
                labels[lo:hi] = torch.from_numpy(np.array(idx)).to(dtype)
            done = ready
            if done == shape[0]:
                break
            previous = mx.contiguous(source[-1:])
            mx.eval(previous)
            del source
        return labels

    def _accumulate_graph(self, x: torch.Tensor, net: Any) -> torch.Tensor:  # noqa: ANN401 - an `MlxModule`
        """`_accumulate` for an exported-graph network (graph switch): windows batched on the CPU, logits NCDHW."""
        from fastforks._core.mlx import mx, to_mx  # noqa: PLC0415 - MLX only

        p = self.plan
        k0, k1, k2 = p.patch_size
        self._gauss = gaussian(p.patch_size, x.device)
        g = to_mx(self._gauss)
        steps = sliding_steps(x.shape[1:], p.patch_size, self.step)
        d, h, w = x.shape[1:]
        dtype = _labels_dtype(p.n_labels)
        acc = mx.zeros((p.n_outputs, k0, h, w), dtype=mx.float16)
        labels = torch.empty((d, h, w), dtype=dtype)
        for i, a in enumerate(steps[0]):
            starts = [(a, b, c) for b in steps[1] for c in steps[2]]
            for j in range(0, len(starts), self.batch):
                chunk = starts[j : j + self.batch]
                batch = torch.stack([x[:, a0 : a0 + k0, b : b + k1, c : c + k2] for a0, b, c in chunk])
                y = net.raw(batch.to(dtype=self.dtype or batch.dtype)) * g  # [B, heads, *patch] float32
                for n, (a0, b, c) in enumerate(chunk):
                    ys, xs = slice(b, b + k1), slice(c, c + k2)
                    for physical, local in _depth_slices(a0, k0, k0):
                        acc[:, physical, ys, xs] = (acc[:, physical, ys, xs] + y[n, :, local]).astype(mx.float16)
                mx.eval(acc)
                del y
            end = steps[0][i + 1] if i + 1 < len(steps[0]) else d
            for physical, local in _depth_slices(a, end - a, k0):
                idx = mx.argmax(acc[:, physical], axis=0).astype(mx.uint8 if dtype == torch.uint8 else mx.int16)
                if i + 1 < len(steps[0]):
                    acc[:, physical] = mx.zeros((1,), dtype=mx.float16)
                mx.eval(idx, acc)
                labels[a + local.start : a + local.stop] = torch.from_numpy(np.array(idx))
        return labels


class _Sums:
    """The float16 weighted logit sums and weight sums of one window depth, a ring over the volume's depth planes."""

    def __init__(self, size: tuple[int, int, int], heads: int) -> None:
        from fastforks._core.mlx import mx  # noqa: PLC0415 - MLX only

        self.depth = size[0]
        self.logits = mx.zeros((*size, heads), dtype=mx.float16)
        self.weight = mx.zeros(size, dtype=mx.float16)

    def add(self, part: Callable[[slice], Any], g: Any, a: int, ys: slice, xs: slice) -> None:  # noqa: ANN401 - MLX
        """Add the window at depth `a`: `part(depths)` its logits (run dtype), `g` the Gaussian."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - MLX only

        for physical, local in _depth_slices(a, self.depth, self.depth):
            for ring, z in _pieces(physical, local):
                self.logits[ring, ys, xs] = _weighted_add()(self.logits[ring, ys, xs], part(z), g[z, ..., None])
                self.weight[ring, ys, xs] = (self.weight[ring, ys, xs] + g[z]).astype(mx.float16)
                mx.eval(self.logits, self.weight)

    def means(
        self,
        a: int,
        end: int,
        keep: tuple[slice, slice, slice],
        previous: Any,  # noqa: ANN401 - an MLX array or None
        *,
        clear: bool,
    ) -> tuple[Any, int]:
        """The finished planes `[a, end)` within `keep` as float16 means, after the plane `previous`.

        Returns `(means or None, index of their first plane within keep)`; `clear`: reset the planes for reuse, else
        (the last window depth) free the sums.
        """
        from fastforks._core.mlx import mx  # noqa: PLC0415 - MLX only

        zk, yk, xk = keep
        start, stop = max(a, zk.start), min(end, zk.stop)
        held = 0 if previous is None else 1
        first = start - zk.start - held
        out: Any = None
        if start < stop:
            size = (held + stop - start, yk.stop - yk.start, xk.stop - xk.start, self.logits.shape[-1])
            out = mx.zeros(size, dtype=mx.float16)
            if previous is not None:
                out[:1] = previous
        for physical, local in _depth_slices(a, end - a, self.depth):
            for ring, z in _pieces(physical, local):
                z0, z1 = max(a + z.start, zk.start), min(a + z.stop, zk.stop)
                if z0 < z1:
                    r = slice(ring.start + z0 - a - z.start, ring.start + z1 - a - z.start)
                    mean = self.logits[r, yk, xk].astype(mx.float32) / self.weight[r, yk, xk, None].astype(mx.float32)
                    out[z0 - zk.start - first : z1 - zk.start - first] = mean.astype(mx.float16)
                    mx.eval(out)
            if clear:
                self.logits[physical] = mx.zeros((1,), dtype=mx.float16)
                self.weight[physical] = mx.zeros((1,), dtype=mx.float16)
                mx.eval(self.logits, self.weight)
        if not clear:
            self.logits = self.weight = mx.array(0.0)
        return out, first


@cache
def _weighted_add() -> Callable[..., Any]:
    """`float16(sums + float32(logits) * weights)` in one fused kernel: no float32 copies of the logits are held.

    Unfused, the float32 logits, their product and sum were 1.5 GB for 64 planes of a 128 x 128 window, 118 heads.
    """
    from fastforks._core.mlx import mx  # noqa: PLC0415 - MLX only

    return mx.compile(lambda s, y, g: (s + y.astype(mx.float32) * g).astype(mx.float16))


def _is_graph(net: Any) -> bool:  # noqa: ANN401 - an MlxUNet, an MlxModule or a torch module
    from fastforks.shared.mlx_graph import MlxModule  # noqa: PLC0415 - MLX only

    return isinstance(net, MlxModule)


def port(portable: type[Runner], *, hand: bool = True) -> type[Runner]:
    """`portable` with its fold networks on MLX; `hand=False`: every network an exported graph (graph switch)."""

    class Graph(portable):  # ty: ignore[unsupported-base]
        """The runner whose fold networks are `MlxUNet`s (or `MlxModule`s)."""

        def __init__(self, ctx: Context) -> None:
            """Build the runner with MLX networks, then replace each exported network by its MLX graph."""
            from fastforks.shared.mlx_graph import MlxModule  # noqa: PLC0415 - MLX only (imports mlx)

            super().__init__(ctx)
            dtype = mlx_wrap.run_dtype(ctx)
            kernels = ctx.mode == "kernels"
            self.parts = [
                MlxPredictor(**{f.name: getattr(part, f.name) for f in dataclasses.fields(part) if f.init})
                for part in self.parts
            ]
            for part in self.parts:
                part.nets = [  # ty: ignore[invalid-assignment]
                    net
                    if not isinstance(net, torch.nn.Module)
                    else MlxModule(net, dtype, kernels=kernels, release=True)
                    for net in part.nets
                ]

        def _net(self, index: int, plan: Plan, channels: int) -> Any:  # noqa: ANN401 - an MlxUNet or a torch module
            """`MlxUNet` from the conversion cache where it runs the plan, else the PyTorch network (exported later)."""
            from fastforks._core.mlx import converted  # noqa: PLC0415 - MLX only
            from fastforks.volume import mlx_net  # noqa: PLC0415 - MLX only
            from fastforks.volume._nnunet import UNet  # noqa: PLC0415 - import cycle

            if not hand or not mlx_net.supported(plan):
                return super()._net(index, plan, channels)

            def build() -> dict[str, Any]:
                return mlx_net.params(UNet.state_dict_of(self._network_state(index), plan.dims), plan)

            dtype = mlx_wrap.run_dtype(self.ctx)
            arrays = converted(self.ctx, mlx_net.LAYOUT, build, weights=index, dtype=dtype, fp32=mlx_net.fp32)
            return mlx_net.MlxUNet(arrays, plan, dtype)

    Graph.__name__ = Graph.__qualname__ = f"Graph{portable.__name__}"
    # A window's transients (Winograd bands, the 128^3 x 32 maps) are fresh zero-filled allocations past the cache:
    # Dataset291 ran 420 ms per window at the base 128 MB, 350 ms at 2 GB (the cap at 16 GB), 255 ms unlimited.
    # The coarse variants run one small window: a bigger cache only slowed their first call (2.9 s against 0.5 s).
    # v3's residual-encoder 3 mm model: 3.1 GB footprint at 256 MB against 4.8 at 2 GB, the same time per call.
    coarse = dict.fromkeys(
        (
            "totalsegmentator-total-3mm",
            "totalsegmentator-total-6mm",
            "totalsegmentator-v3-total-3mm",
            "totalsegmentator-v3-total-small-3mm",
        ),
        256,
    )
    return cast("type[Runner]", mlx_wrap.port(Graph, attrs=(), cache_mb={"": 2048, **coarse} if hand else 0))
