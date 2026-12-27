"""MVSAnywhere on Apple MLX, written in `mlx.core` operations: `MlxMvsAnywhere(sd, dtype).scene(...)`.

The maths of upstream `MVSAnywhereInference.forward` (eval mode: one reference, the other views as sources), built from
the state dict (own names, `model.own_state`) and run without torch:

- the views are resized to the network size (antialiased bilinear, ImageNet statistics) and the ResNet matching encoder
  (7 x 7 stem with its batch norm folded, max pool and BlurPool, two basic blocks, 1 x 1 and replicate-padded 3 x 3
  convs with instance norms in float32) gives 16 features at 1/4 once per view and scene;
- the camera geometry (relative poses, rays, pose distances, the heuristic depth range) on the host in float64 / float32
  as upstream; the depth planes and the range refinement (quantiles of the previous depth by `mx.sort`) stay on the
  GPU, so a call has no host sync before its outputs;
- the cost volume of 64 log-spaced planes as one Metal kernel per pixel and plane (warp, the 46-32-32-2 MLP in float32,
  softmax over the views): the plain-PyTorch graph of the same maths ran 270 ms per volume at 448 x 672;
- the image DINOv2 ViT-B (`mlx_vit.Stepped`, LayerScale folded, the position table resized on the host) at 6 layers
  (final norm over all tokens, class token included), the cost-volume patch embedding (BasicBlocks, the projections
  and transposed convolutions of the image features as matmuls), the cost-volume ViT-B with the four fuser layers
  adding the image features, the DPT head with its depth and sky tails (the final 1 x 1 convs in float32);
- depth and sky are upsampled back to the input size (bilinear); the mask is "not sky".

The caller passes `[N, 3, H, W]` float32 views in `[0, 1]`; the maps come back as `mx.array`s.

float32 islands in a float16 load (resident float16 / float32 about 0.51x: the islands are a few MB), against the
torch CPU float32 net at 237 x 331, 3 views, relative max error (float16 net as shipped / island in float16):

- the matching features and the instance-norm statistics: depth range 5.3e-4 / 2.2e-3 (matching output rounded to
  float16) and 1.8e-3 (float16 statistics; with a large offset the float16 sums overflow, see
  `tests/test_mvsanywhere_mlx.py`); the depth range feeds all 64 planes, so its error moves every depth;
- the cost-volume kernel, its MLP weights and per-pixel / per-view terms: float32 by construction (the matching
  features it reads are float32; its time is the same in float16 loads);
- the final 1 x 1 depth and sky heads: 1.10e-2 / 1.04e-2 on depth (indistinguishable, a 32-to-1 matmul: kept float32
  as it costs nothing);
- the position-table pieces (`pos.cls` / `pos.grid`, 8.5 MB): stored float32 so any grid size is resized once on the
  host, then cast to the run dtype in the table cache (no float16 rounding of the interpolation).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import metal_kernel, mx
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared import mlx_flow as mf
from fastforks.shared.cspnext.mlx_net import stepped, steps
from fastforks.shared.depth_anything_v2 import mlx_sd as sdh
from fastforks.shared.mlx_resize import antialias
from fastforks.shared.mlx_vit import Stepped, dinov2_table, patches

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from fastforks.shared.mlx_flow import Conv

__all__ = ["LAYOUT", "SOURCES", "MlxMvsAnywhere", "network_size"]

LAYOUT = "mvsanywhere-mlx-1"
SOURCES = (Path(__file__), Path(mf.__file__), Path(sdh.__file__))

IMG_LAYERS = (1, 3, 5, 6, 9, 12)  # 1-based image-encoder blocks (upstream 0-based 0, 2, 4, 5, 8, 11)
CV_LAYERS = (2, 5, 8, 11)  # 0-based cost-volume ViT blocks whose input takes a fuser and whose output is a decoder map
PLANES = 64  # upstream matching_num_depth_bins
MATCH = 4  # matching features at 1/4 of the network size
SAME_PLACE = 0.01  # a source this close to the reference, of the largest distance, does not set the depth range
MULTIPLE = 16  # the network size is a multiple of the ViT stride (16 after the 14/16 resize)
PATCH = 14
VIT_DEPTH, VIT_HEADS, VIT_EPS = 12, 12, 1e-6
MAX_SOURCES = 128  # the cost-volume kernel keeps the per-view terms of all sources in threadgroup memory
MIN_SOURCE_SLOTS = 8  # smallest threadgroup-memory bucket of the kernel: up to 8 sources share one pipeline
STEM_VIEWS = 4  # views per matching-encoder step (instance norms are per image: the chunks are exact)
TABLES = 16  # host tables kept (several per size, least recently used dropped)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet statistics
_REFINE = (0.05, 0.95, 0.75, 1.25)  # upstream refine_depth_range quantiles and margins
_SKY = 0.5  # upstream sky threshold of depth_masked

NH = 32  # hidden width of the cost-volume MLP
NDYN = 23  # view- and depth-dependent layer-1 inputs (warped features 16, mask, depth, dot, angle, source ray 3)
MLP_FLOATS = NH * NDYN + NH + NH * NH + NH + 2 * NH + 2
TG = 128  # threads per threadgroup (pixels of one plane)

# layer-1 inputs of the MLP (upstream order): warped 0..15, current 16..31, mask 32, depth 33, plane depth 34, dot 35,
# angle 36, current ray 37..39, source ray 40..42, pose 43..45
_DYN = [*range(16), 32, 33, 35, 36, 40, 41, 42]
_DEPTH_COL = 34
_PIXEL_COLS, _RAY_COLS, _POSE_COLS = slice(16, 32), slice(37, 40), slice(43, 46)

_CV = metal_kernel(
    name="mvsa_cv_fused",
    input_names=["ray", "A", "cur", "src", "geo", "Bk", "planes", "rng", "wt"],
    output_names=["out"],
    source="""
        // wt: w1 [NH][NDYN], w1pn [NH], w2 [NH][NH], b2 [NH], w3 [2][NH], b3 [2] (the CUDA kernel's MlpWeights)
        threadgroup float sw[MLPF];
        threadgroup float sgeo[KMAX * 16];
        threadgroup float sB[KMAX * NH];
        // KMAX is a bucket (a template count compiles a pipeline per number of sources); one source stays constant
        const int K = KMAX == 1 ? 1 : src_shape[0];
        uint tid = thread_position_in_threadgroup.x;
        for (uint i = tid; i < MLPF; i += TGS) sw[i] = wt[i];
        for (uint i = tid; i < K * 16; i += TGS) sgeo[i] = geo[i];
        for (uint i = tid; i < K * NH; i += TGS) sB[i] = Bk[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int HH = src_shape[1], WW = src_shape[2];  // not template values: those compile a kernel per image size
        const int hw = HH * WW;
        const int p = thread_position_in_grid.x;
        if (p >= hw) return;
        const int di = thread_position_in_grid.y;
        const threadgroup float* w1 = sw;
        const threadgroup float* w1pn = sw + NH * NDYN;
        const threadgroup float* w2 = w1pn + NH;
        const threadgroup float* b2 = w2 + NH * NH;
        const threadgroup float* w3 = b2 + NH;
        const threadgroup float* b3 = w3 + 2 * NH;
        const float d = planes[di];
        const float mn = rng[0], mxd = rng[1];
        const float rx = ray[p], ry = ray[hw + p], rz = ray[2 * hw + p];
        const float cn = max(sqrt(rx * rx + ry * ry + rz * rz), 1e-12f);
        const float cx = rx / cn, cy = ry / cn, cz = rz / cn;
        float cf[16];
        for (int i = 0; i < 16; i++) cf[i] = cur[i * hw + p];
        const float pn = (d - mn) / mxd;
        const float wx = d * rx, wy = d * ry, wz = d * rz;
        float a1[NH];
        for (int j = 0; j < NH; j++) a1[j] = A[j * hw + p] + w1pn[j] * pn;
        float m = -INFINITY, s = 0.f, acc = 0.f;
        for (int k = 0; k < K; k++) {
            const threadgroup float* g = sgeo + k * 16;
            const float X = g[0] * wx + g[1] * wy + g[2] * wz + g[3];
            const float Y = g[4] * wx + g[5] * wy + g[6] * wz + g[7];
            const float Z = g[8] * wx + g[9] * wy + g[10] * wz + g[11];
            const float zd = Z + 1e-8f;
            const float sc = fabs(Z) > 1e-8f ? 1.f / zd : 1.f;
            const float px = X * sc, py = Y * sc;
            const float maskf = zd > 0.f ? 1.f : 0.f;
            const float u = 2.f * px / float(WW) - 1.f, v = 2.f * py / float(HH) - 1.f;
            float ix = ((u + 1.f) * float(WW) - 1.f) * 0.5f, iy = ((v + 1.f) * float(HH) - 1.f) * 0.5f;
            ix = min(max(ix, -4.f), float(WW) + 4.f);  // NaN-free; far outside reads zeros anyway
            iy = min(max(iy, -4.f), float(HH) + 4.f);
            const float fx0 = floor(ix), fy0 = floor(iy);
            const int x0 = int(fx0), y0 = int(fy0);
            const float ax = ix - fx0, ay = iy - fy0;
            float wf[16];
            for (int i = 0; i < 16; i++) wf[i] = 0.f;
            const device vec<T, 4>* sk = (const device vec<T, 4>*)(src) + size_t(k) * hw * 4;
            for (int c = 0; c < 4; c++) {
                const int xx = x0 + (c & 1), yy = y0 + (c >> 1);
                if (xx < 0 || xx >= WW || yy < 0 || yy >= HH) continue;
                const float bw = ((c & 1) ? ax : 1.f - ax) * ((c >> 1) ? ay : 1.f - ay);
                const device vec<T, 4>* q = sk + (size_t(yy) * WW + xx) * 4;
                for (int i = 0; i < 4; i++) {
                    const float4 t4 = float4(q[i]);
                    wf[4 * i] += bw * t4.x;
                    wf[4 * i + 1] += bw * t4.y;
                    wf[4 * i + 2] += bw * t4.z;
                    wf[4 * i + 3] += bw * t4.w;
                }
            }
            float dot = 0.f;
            for (int i = 0; i < 16; i++) dot += wf[i] * cf[i];
            dot *= maskf;
            const float dn = (zd - mn) / mxd;
            float sx = wx - g[12], sy = wy - g[13], sz = wz - g[14];
            const float sn = max(sqrt(sx * sx + sy * sy + sz * sz), 1e-12f);
            sx /= sn; sy /= sn; sz /= sn;
            const float ang = cx * sx + cy * sy + cz * sz;
            float in[NDYN];
            for (int i = 0; i < 16; i++) in[i] = wf[i];
            in[16] = maskf; in[17] = dn; in[18] = dot; in[19] = ang; in[20] = sx; in[21] = sy; in[22] = sz;
            float h1[NH];
            for (int j = 0; j < NH; j++) {
                float t = a1[j] + sB[k * NH + j];
                for (int i = 0; i < NDYN; i++) t += w1[j * NDYN + i] * in[i];
                h1[j] = max(t, 0.01f * t);
            }
            float o0 = b3[0], o1 = b3[1];
            for (int j = 0; j < NH; j++) {
                float t = b2[j];
                for (int i = 0; i < NH; i++) t += w2[j * NH + i] * h1[i];
                t = max(t, 0.01f * t);
                o0 += w3[j] * t;
                o1 += w3[NH + j] * t;
            }
            const float mnew = max(m, o1);
            const float sc_old = exp(m - mnew), e = exp(o1 - mnew);
            s = s * sc_old + e;
            acc = acc * sc_old + e * o0;
            m = mnew;
        }
        out[size_t(di) * hw + p] = acc / s;
    """,
)


def _source_slots(k: int) -> int:
    """The kernel's threadgroup slots for `k` sources: 1, else the next power of two from `MIN_SOURCE_SLOTS`."""
    return 1 if k == 1 else max(MIN_SOURCE_SLOTS, 1 << (k - 1).bit_length())


def network_size(h: int, w: int, long_side: int) -> tuple[int, int]:
    """Network input size for an `h x w` image: long side `long_side`, both sides multiples of 16."""
    s = long_side / max(h, w)
    return (max(MULTIPLE, round(h * s / MULTIPLE) * MULTIPLE), max(MULTIPLE, round(w * s / MULTIPLE) * MULTIPLE))


# host geometry (upstream's float32 / float64 maths in NumPy) ----------------------------------------------------


@dataclass
class Geometry:
    """Depth-range-independent cost-volume inputs at the matching resolution (float32, host)."""

    proj: np.ndarray  # [K, 3, 4] source projection of reference-camera points (K_src @ src_T_cur)
    ray: np.ndarray  # [3, hw] reference rays (z = 1)
    cray: np.ndarray  # [3, hw] unit reference rays
    pose: np.ndarray  # [K, 3] normalised pose distance, rotation, normalised translation
    cams: np.ndarray  # [K, 3] source camera centres in the reference frame
    rng: np.ndarray  # [2] upstream heuristic depth range


def network_intrinsics(k: np.ndarray, size: Sequence[int], net: Sequence[int]) -> np.ndarray:
    """OpenCV intrinsics `[N, 3, 3]` of `size` images -> MVSAnywhere's corner-origin pixels (`+0.5`) at `net`."""
    k = k.astype(np.float32)
    k[:, :2, 2] += np.float32(0.5)  # MVSAnywhere's pixel grid: corners at integers
    k[:, 0] *= np.float32(net[1] / size[1])
    k[:, 1] *= np.float32(net[0] / size[0])
    return k


def _unit_max(x: np.ndarray) -> np.ndarray:
    return x / (np.float32(1) if (x == 0).all() else x.max())


def geometry(k: np.ndarray, c2w: np.ndarray, h: int, w: int) -> Geometry:
    """Cost-volume geometry from network-size intrinsics `[N, 3, 3]` and poses `[N, 4, 4]` (reference first)."""
    f32 = np.float32
    km = np.tile(np.eye(4, dtype=f32), (k.shape[0], 1, 1))
    km[:, :3, :3] = k
    km[:, :2] /= MATCH
    c = c2w.astype(np.float64)  # relative poses first: independent of the world origin, then float32
    inv = np.linalg.inv(c)
    src_t_cur = (inv[1:] @ c[0]).astype(f32)
    cur_t_src = (inv[0] @ c[1:]).astype(f32)
    y, x = np.divmod(np.arange(h * w), w)
    pix = np.stack([x + 0.5, y + 0.5, np.ones(h * w)])
    ray = (np.linalg.inv(km[0].astype(np.float64))[:3, :3] @ pix).astype(f32)
    cray = ray / np.maximum(np.sqrt((ray * ray).sum(0)), f32(1e-12))
    # upstream `pose_distance` (float32): rotation angle from the trace, translation length, their combination
    rot = cur_t_src[:, :3, :3]
    trace = rot[:, 0, 0] + rot[:, 1, 1] + rot[:, 2, 2]
    r = np.sqrt(f32(2) * (f32(1) - np.minimum(trace, f32(3)) / f32(3)))
    tm = np.sqrt((cur_t_src[:, :3, 3] ** 2).sum(-1))
    fp = np.sqrt(tm**2 + r**2)
    dist = np.sqrt((src_t_cur[:, :3, 3] ** 2).sum(-1))
    fx_over_w = km[1, 0, 0] / f32(w)  # upstream get_heuristic_depth_range: first source's fx at the image size
    return Geometry(
        proj=(km[1:] @ src_t_cur)[:, :3],
        ray=ray,
        cray=cray,
        pose=np.stack([_unit_max(fp), r, _unit_max(tm)], 1).astype(f32),
        cams=cur_t_src[:, :3, 3],
        rng=np.array(
            [dist[dist >= f32(SAME_PLACE) * dist.max()].min() * fx_over_w, dist.max() * fx_over_w / f32(0.01)], f32
        ),
    )


def _ramp() -> np.ndarray:
    """`torch.linspace(0, 1, PLANES)` in float32 (its two-sided evaluation)."""
    f32 = np.float32
    step = f32(1) / f32(PLANES - 1)
    i = np.arange(PLANES)
    return np.where(i < PLANES // 2, f32(i) * step, f32(1) - step * f32(PLANES - 1 - i)).astype(f32)


def _quantile_ranks(n: int) -> list[tuple[int, int, np.float32]]:
    """`torch.quantile`'s (below, above, weight) of the two refinement quantiles of `n` sorted values."""
    out = []
    for q in _REFINE[:2]:
        rank = np.float32(q) * np.float32(n - 1)
        below = int(rank)
        out.append((below, int(np.ceil(rank)), np.float32(rank - np.float32(below))))
    return out


def _lerp(start: mx.array, end: mx.array, weight: np.float32) -> mx.array:
    """`torch.lerp(start, end, weight)` (the form that is exact at both ends)."""
    d = end - start
    return start + float(weight) * d if weight < 0.5 else end - d * float(np.float32(1) - weight)  # noqa: PLR2004


def _refine(depth: mx.array, rng: mx.array) -> mx.array:
    """Upstream `refine_depth_range` of the previous depth `[1, H, W, 1]` and range `[2]` (all on the GPU, lazy)."""
    f32 = mx.float32
    mn, hi = rng[0], rng[1]
    flat = depth.reshape(-1)
    n = flat.size
    edge, _, shrink, grow = _REFINE
    frac_max = (flat > hi * 0.95).sum().astype(f32) / n
    frac_min = (flat < mn * 1.05).sum().astype(f32) / n
    ordered = mx.sort(flat)
    (b0, a0, w0), (b1, a1, w1) = _quantile_ranks(n)
    q0 = _lerp(ordered[b0], ordered[a0], w0)
    q1 = _lerp(ordered[b1], ordered[a1], w1)
    new_min = mx.where(frac_min > edge, mn * 0.5, mx.maximum(mn, q0 * shrink))
    new_max = mx.where(frac_max > edge, hi * 2.0, mx.minimum(hi, q1 * grow))
    return mx.stack([new_min, new_max])


def _log_depth(logit: mx.array, rng: mx.array) -> mx.array:
    return mx.log(rng[0]) + mx.log(rng[1] / rng[0]) * mx.sigmoid(logit)


# layers --------------------------------------------------------------------------------------------------------


def _leaky(x: mx.array) -> mx.array:
    """`LeakyReLU(0.2)`."""
    return mx.maximum(x, 0.2 * x)


def _edge(x: mx.array) -> mx.array:
    """Replicate padding by 1 of NHWC maps (`padding_mode="replicate"`)."""
    return mx.pad(x, [(0, 0), (1, 1), (1, 1), (0, 0)], mode="edge")


def _maxpool(x: mx.array) -> mx.array:
    """`MaxPool2d(2, stride 1)` of NHWC maps."""
    return mx.maximum(mx.maximum(x[:, :-1, :-1], x[:, 1:, :-1]), mx.maximum(x[:, :-1, 1:], x[:, 1:, 1:]))


def _blur_axis(x: mx.array, axis: int) -> mx.array:
    """The `[1, 3, 3, 1] / 8` filter at stride 2 along one axis of the reflect-padded map."""
    n = (x.shape[axis] - 4) // 2 + 1

    def tap(o: int) -> mx.array:
        idx: list[slice] = [slice(None)] * 4
        idx[axis] = slice(o, o + 2 * n - 1, 2)
        return x[tuple(idx)]

    return (tap(0) + tap(3) + 3 * (tap(1) + tap(2))) * 0.125


def _blurpool(x: mx.array) -> mx.array:
    """antialiased-cnns' `BlurPool(filt_size=4, stride=2)`: reflection pad (1, 2, 1, 2), the separable binomial filter.

    Its `filt` buffer is the constant `[1, 3, 3, 1] x [1, 3, 3, 1] / 64` for every channel (not read).
    """
    x = mx.pad(x, [(0, 0), (1, 2), (1, 2), (0, 0)], mode="reflect")
    return _blur_axis(_blur_axis(x, 1), 2)


class _Basic:
    """torchvision's `BasicBlock` (stride 1, ReLU, batch norms folded)."""

    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype) -> None:
        """Convert `p.*`."""
        self.c1 = mf.conv(sd, f"{p}.conv1", dt, bn=f"{p}.bn1")
        self.c2 = mf.conv(sd, f"{p}.conv2", dt, bn=f"{p}.bn2")

    def __call__(self, x: mx.array) -> mx.array:
        """`relu(bn2(conv2(relu(bn1(conv1(x))))) + x)`."""
        return mf.relu(self.c2(mf.relu(self.c1(x))) + x)


class _Matching:
    """`ResnetMatchingEncoder`: normalised views `[n, H, W, 3]` -> matching features `[n, H/4, W/4, 16]` (float32)."""

    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype) -> None:
        """Convert `p.net.*`."""
        n = f"{p}.net"
        self.stem = mf.conv(sd, f"{n}.0", dt, stride=2, bn=f"{n}.1")
        self.blocks = [_Basic(sd, f"{n}.4.{i}", dt) for i in (0, 1)]
        self.c5 = mf.conv(sd, f"{n}.5", dt)
        self.c8 = mf.conv(sd, f"{n}.8", dt, padding=0)

    def __call__(self, x: mx.array) -> mx.array:
        """The features (the last instance norm in float32 and kept there: the cost-volume kernel reads float32)."""
        x = _blurpool(_maxpool(mf.relu(self.stem(x))))
        for b in self.blocks:
            x = b(x)
        x = _leaky(mf.instance_norm(self.c5(x)))
        return mf.instance_norm(self.c8(_edge(x)).astype(mx.float32))


def _dense(sd: Mapping[str, Any], name: str, dt: mx.Dtype) -> tuple[mx.array, mx.array]:
    """The `Linear` `name` as an `[in, out]` weight and its bias."""
    o, i = (int(n) for n in sd[f"{name}.weight"].shape)
    return (
        mf.put((i, o), dt, lambda: mf.np64(sd[f"{name}.weight"]).T),
        mf.put((o,), dt, lambda: mf.np64(sd[f"{name}.bias"])),
    )


class _Block:
    """The cost-volume patch embedding's `BasicBlock` (no norm, biased convs, LeakyReLU(0.2), 1 x 1 / 3 x 3 skip)."""

    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype, stride: int = 1) -> None:
        """Convert `p.*`."""
        self.c1 = mf.conv(sd, f"{p}.conv1", dt, stride=stride)
        self.c2 = mf.conv(sd, f"{p}.conv2", dt)
        has = f"{p}.downsample.0.weight" in sd
        self.down = mf.conv(sd, f"{p}.downsample.0", dt, stride=stride) if has else None

    def __call__(self, x: mx.array) -> mx.array:
        """`leaky(conv2(leaky(conv1(x))) + skip(x))`."""
        y = self.c2(_leaky(self.c1(x)))
        return _leaky(y + (x if self.down is None else self.down(x)))


def _upsampled(sd: Mapping[str, Any], p: str, i: int, dt: mx.Dtype) -> tuple[mx.array, mx.array, int]:
    """Projection `i` (1 x 1) and the transposed conv (kernel = stride) after it as one matmul and its pixel shuffle."""
    w1, wd = f"{p}.projects.{i}.weight", f"{p}.resize_layers.{i}.weight"
    k_in = int(sd[w1].shape[1])
    o, k = int(sd[wd].shape[1]), int(sd[wd].shape[2])

    def weight() -> np.ndarray:
        return np.einsum("ci,coab->iabo", mf.np64(sd[w1])[:, :, 0, 0], mf.np64(sd[wd])).reshape(k_in, -1)

    def bias() -> np.ndarray:
        b = np.einsum("c,coab->abo", mf.np64(sd[f"{p}.projects.{i}.bias"]), mf.np64(sd[wd]))
        return (b + mf.np64(sd[f"{p}.resize_layers.{i}.bias"])).reshape(-1)

    return mf.put((k_in, k * k * o), dt, weight), mf.put((k * k * o,), dt, bias), k


class _PatchEmbed:
    """`CostVolumePatchEmbed`: the cost volume `[1, 4 ph, 4 pw, 64]` and 2 image-feature levels -> `[1, ph pw, 768]`."""

    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype) -> None:
        """Convert `p.*`."""
        self.ds = [_Block(sd, f"{p}.convs.ds_conv_{i}", dt, 1 if i == 0 else 2) for i in range(3)]
        self.conv = [[_Block(sd, f"{p}.convs.conv_{i}.{j}", dt) for j in (0, 1)] for i in (0, 1)]
        self.up = [_upsampled(sd, p, i, dt) for i in (0, 1)]

    def __call__(self, cv: mx.array, feats: Sequence[mx.array]) -> mx.array:
        """`feats`: the normalised tokens `[1, 1 + ph pw, 768]` of the first two image layers."""
        x = cv
        for i in range(3):
            x = self.ds[i](x)
            if i < 2:  # noqa: PLR2004 - the two upsampled image-feature levels
                w, b, k = self.up[i]
                n, h, wd, _ = x.shape
                t = feats[i][:, 1:]
                y = mx.addmm(b, t.reshape(-1, t.shape[-1]), w)
                y = y.reshape(n, h // k, wd // k, k, k, -1).transpose(0, 1, 3, 2, 4, 5).reshape(n, h, wd, -1)
                x = mx.concatenate([x, y], axis=-1)
                for blk in self.conv[i]:
                    x = blk(x)
        return x.reshape(x.shape[0], -1, x.shape[-1])


class _Alias(Mapping[str, Any]):
    """A state dict with some key prefixes answered by others (the head's depth conv under another name)."""

    def __init__(self, sd: Mapping[str, Any], alias: Mapping[str, str]) -> None:
        """`alias`: key prefix -> the prefix of `sd` that answers it."""
        self.sd, self.alias = sd, alias

    def __getitem__(self, key: str) -> Any:  # noqa: ANN401 - a tensor
        for prefix, target in self.alias.items():
            if key.startswith(prefix):
                return self.sd[target + key[len(prefix) :]]
        return self.sd[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.sd)

    def __len__(self) -> int:
        return len(self.sd)


class _Tail:
    """One scale-0 head after the fusion: conv 3 x 3, bilinear x2, conv 3 x 3, ReLU, 1 x 1 to one channel (float32)."""

    def __init__(self, sd: Mapping[str, Any], name: str, dt: mx.Dtype, first: Conv | None = None) -> None:
        """Convert `name.{0, 2, 4}` (`first`: the conv 0, already converted)."""
        self.c0 = first or mf.conv(sd, f"{name}.0", dt)
        self.c2 = mf.conv(sd, f"{name}.2", dt)
        self.w = mf.put((32, 1), mx.float32, lambda: mf.np64(sd[f"{name}.4.weight"])[:, :, 0, 0].T)
        self.b = mf.put((1,), mx.float32, lambda: mf.np64(sd[f"{name}.4.bias"]))

    def __call__(self, path: mx.array) -> mx.array:
        """The logits `[1, 16 ph, 16 pw, 1]` of the fused path `[1, 8 ph, 8 pw, 128]`."""
        x = self.c0(path)
        x = mf.relu(self.c2(sdh.bilinear(x, 2 * x.shape[1], 2 * x.shape[2], align=True)))
        n, h, w, k = x.shape
        return mx.addmm(self.b, x.astype(mx.float32).reshape(-1, k), self.w).reshape(n, h, w, 1)


class _Dpt:
    """The DPT head (`mlx_sd.fusion`) over the 4 cost-volume ViT maps, with the depth tail and the sky tail."""

    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype) -> None:
        """Convert `p.*`; the head's `output_conv1` is the depth tail's first conv (`output_convs.0.0`)."""
        alias = _Alias(sd, {f"{p}.scratch.output_conv1": f"{p}.output_convs.0.0"})
        self.p = sdh.head(alias, p, dt, depth=False)
        first = mf.Conv(self.p.pop("head.out1.weight"), self.p.pop("head.out1.bias"), 1, 1)
        self.depth = _Tail(sd, f"{p}.output_convs.0", dt, first)
        self.sky = _Tail(sd, f"{p}.sky_convs.0", dt)

    def __call__(self, feats: list[mx.array], ph: int, pw: int, *, sky: bool) -> tuple[mx.array, mx.array | None]:
        """Depth logits and (with `sky`) sky logits, `[1, 16 ph, 16 pw, 1]` float32."""
        path = sdh.fusion(self.p, feats, ph, pw)
        return self.depth(path), self.sky(path) if sky else None


class MlxMvsAnywhere:
    """MVSAnywhere from the state dict `sd` (own names) in `dtype` (the name); `scene`: the views of one scene."""

    def __init__(self, sd: Mapping[str, Any], dtype: str) -> None:
        """Convert the weights (through the conversion cache, `mlx_port.recorded`)."""
        dt = self.dtype = mf.DTYPES[dtype]
        f32 = mx.float32
        self.matching = stepped(_Matching(sd, "matching", dt))
        self.vit = sdh.vit(sd, "vit", dt, table=False)
        self.vit_blocks = Stepped(self.vit, VIT_DEPTH, VIT_HEADS, VIT_EPS)
        # the cost-volume ViT: its patch embedding and final norm are never used (the tokens come from the patch
        # embedding module and the maps are not normed); its position table is added without a patch bias
        self.cv = sdh.blocks(sd, "cv_vit.blocks", dt)
        c = int(sd["cv_vit.cls_token"].shape[-1])
        n = int(sd["cv_vit.pos_embed"].shape[1])
        self.cv["pos.cls"] = mf.put(
            (1, c), f32, lambda: mf.np64(sd["cv_vit.pos_embed"])[0, :1] + mf.np64(sd["cv_vit.cls_token"])[0]
        )
        self.cv["pos.grid"] = mf.put((n - 1, c), f32, lambda: mf.np64(sd["cv_vit.pos_embed"])[0, 1:])
        self.cv_blocks = Stepped(self.cv, VIT_DEPTH, VIT_HEADS, VIT_EPS)
        self.fusers = [_dense(sd, f"cv_fusers.{j}.0", dt) for j in range(len(CV_LAYERS))]
        self.patch_embed = stepped(_PatchEmbed(sd, "cv_patch_embed", dt))
        dpt = _Dpt(sd, "dpt", dt)
        self.decode = stepped(lambda feats, ph, pw: dpt(feats, ph, pw, sky=False)[0])
        self.decode_sky = stepped(lambda feats, ph, pw: dpt(feats, ph, pw, sky=True))
        # the cost-volume MLP (float32 islands: the kernel and its per-pixel / per-view GEMMs run in float32)
        self.wt = mf.put(
            (MLP_FLOATS,),
            f32,
            lambda: np.concatenate(
                [
                    mf.np64(sd["mlp.net.0.weight"])[:, _DYN].reshape(-1),
                    mf.np64(sd["mlp.net.0.weight"])[:, _DEPTH_COL],
                    mf.np64(sd["mlp.net.2.weight"]).reshape(-1),
                    mf.np64(sd["mlp.net.2.bias"]),
                    mf.np64(sd["mlp.net.4.weight"]).reshape(-1),
                    mf.np64(sd["mlp.net.4.bias"]),
                ]
            ),
        )
        self.w_pix = mf.put((NH, 16), f32, lambda: mf.np64(sd["mlp.net.0.weight"])[:, _PIXEL_COLS])
        self.w_ray = mf.put((NH, 3), f32, lambda: mf.np64(sd["mlp.net.0.weight"])[:, _RAY_COLS])
        self.w_pose = mf.put((3, NH), f32, lambda: mf.np64(sd["mlp.net.0.weight"])[:, _POSE_COLS].T)
        self.b1 = mf.put((NH, 1), f32, lambda: mf.np64(sd["mlp.net.0.bias"])[:, None])
        self.ramp = mx.array(_ramp())
        self.mean = mx.array(MEAN, f32).reshape(1, 3, 1, 1)
        self.std = mx.array(STD, f32).reshape(1, 3, 1, 1)
        self._tables: OrderedDict[tuple[Any, ...], Any] = OrderedDict()

    # host tables (cached per size, least recently used dropped) -------------------------------------------------

    def _cached(self, key: tuple[Any, ...], make: Callable[[], Any]) -> Any:  # noqa: ANN401 - arrays or tuples of them
        if (t := self._tables.get(key)) is None:
            t = self._tables[key] = make()
            while len(self._tables) > TABLES:
                self._tables.popitem(last=False)
        else:
            self._tables.move_to_end(key)
        return t

    def _table(self, which: str, ph: int, pw: int) -> mx.array:
        """`[1 + ph pw, C]` in the run dtype: the class token + its position, the patch positions (+ the patch bias)."""

        def make() -> mx.array:
            p = self.vit if which == "vit" else self.cv
            bias = np.array(p["pos.bias"]) if which == "vit" else np.zeros(p["pos.cls"].shape[-1], np.float32)
            t = dinov2_table(np.array(p["pos.cls"]), np.array(p["pos.grid"]), bias, ph, pw)
            return mx.array(t.astype(np.float32)).astype(self.dtype)

        return self._cached((which, ph, pw), make)

    # steps -----------------------------------------------------------------------------------------------------

    def _prepare(self, images: mx.array, long_side: int) -> tuple[mx.array, mx.array]:
        """`[N, 3, H, W]` views -> the normalised network-size views (float32 NCHW) and their matching features."""
        hn, wn = network_size(images.shape[-2], images.shape[-1], long_side)
        x = antialias(images, (hn, wn), "bilinear", MEAN, STD)
        feats = [
            self.matching(x[i : i + STEM_VIEWS].transpose(0, 2, 3, 1).astype(self.dtype))
            for i in range(0, x.shape[0], STEM_VIEWS)
        ]
        m = mx.concatenate(feats) if len(feats) > 1 else feats[0]
        mx.eval(x, m)
        return x, m

    def _encode_image(self, x: mx.array) -> list[mx.array]:
        """The reference image `[1, 3, hn, wn]` -> the normalised tokens `[1, 1 + ph pw, 768]` of `IMG_LAYERS`."""
        hn, wn = x.shape[-2:]
        ph, pw = hn // MULTIPLE, wn // MULTIPLE
        x = sdh.bilinear(x.transpose(0, 2, 3, 1), PATCH * ph, PATCH * pw, align=False)  # the 14/16 resize
        table = self._table("vit", ph, pw)
        t = patches(x.transpose(0, 3, 1, 2).astype(self.dtype), PATCH) @ self.vit["patch.weight"] + table[1:]
        t = mx.concatenate([table[None, :1], t], axis=1)
        _, hs = self.vit_blocks(t, None, layers=IMG_LAYERS)
        out = [auto_layer_norm(t, self.vit["norm.weight"], self.vit["norm.bias"], VIT_EPS) for t in hs]
        mx.eval(out)
        return out

    def _cost_volume(  # noqa: PLR0913, PLR0917 - the kernel's inputs
        self, curf: mx.array, a: mx.array, src: mx.array, geo: mx.array, bk: mx.array, ray: mx.array, rng: mx.array
    ) -> mx.array:
        """The cost volume `[1, h, w, 64]` of the reference features `curf` `[16, hw]` and the sources `src`."""
        k, h, w, _ = src.shape
        hw = h * w
        planes = mx.exp(mx.log(rng[0]) + mx.log(rng[1] / rng[0]) * self.ramp)
        out = _CV(
            inputs=[ray, a, curf, src, geo, bk, planes, rng, self.wt],
            template=[
                ("T", mx.float32),
                ("KMAX", _source_slots(k)),
                ("NH", NH),
                ("NDYN", NDYN),
                ("MLPF", MLP_FLOATS),
                ("TGS", TG),
            ],
            grid=(-(-hw // TG) * TG, PLANES, 1),
            threadgroup=(TG, 1, 1),
            output_shapes=[(PLANES, hw)],
            output_dtypes=[mx.float32],
        )[0]
        return out.T.reshape(1, h, w, PLANES)

    def _cv_encoder(self, cv: mx.array, normed: list[mx.array], ph: int, pw: int) -> list[mx.array]:
        """Upstream `ViTCVEncoder.forward`: the `CV_LAYERS` patch tokens (not normed); fusers add features."""
        t = self.patch_embed(cv.astype(self.dtype), normed[:2])
        table = self._table("cv", ph, pw)
        t = mx.concatenate([table[:1][None], t + table[1:]], axis=1)
        out: list[mx.array] = []
        prev = None
        for i in range(CV_LAYERS[-1] + 1):
            if i in CV_LAYERS:
                w, b = self.fusers[CV_LAYERS.index(i)]
                t = t + mf.relu(mx.addmm(b, normed[2 + CV_LAYERS.index(i)][0], w))[None]
            t = self.cv_blocks.fn(t, self.cv_blocks.weights[i])
            mx.async_eval(t)
            if prev is not None:
                mx.eval(prev)
            prev = t
            if i in CV_LAYERS:
                out.append(t[:, 1:])
        return out

    def _predict(  # noqa: PLR0913, PLR0917 - the prepared scene and the cameras
        self,
        x: mx.array,
        m: mx.array,
        size: tuple[int, int],
        k: np.ndarray,
        c2w: np.ndarray,
        depth_range: np.ndarray | None,
        refinement_steps: int,
    ) -> dict[str, mx.array]:
        """Prepared reference `x` `[1, 3, hn, wn]`, matching features `m` of all views (reference first) -> the maps."""
        hn, wn = x.shape[-2:]
        h, w = m.shape[1:3]
        ph, pw = hn // MULTIPLE, wn // MULTIPLE
        sources = m.shape[0] - 1
        if sources > MAX_SOURCES:
            msg = f"MVSAnywhere on MLX takes at most {MAX_SOURCES} source views, got {sources}"
            raise ValueError(msg)
        g = geometry(network_intrinsics(k, size, (hn, wn)), c2w, h, w)
        f32 = mx.float32
        rng = mx.array(g.rng if depth_range is None else depth_range)
        # the per-pixel and per-view layer-1 terms of the MLP (the kernel adds the per-sample ones)
        curf = mx.contiguous(m[0].reshape(h * w, 16).T)
        a = self.w_pix @ curf + self.w_ray @ mx.array(g.cray) + self.b1
        bk = mx.array(g.pose) @ self.w_pose
        geo = mx.array(np.concatenate([g.proj.reshape(-1, 12), g.cams, np.zeros((sources, 1), np.float32)], 1))
        ray = mx.array(g.ray)
        src = mx.contiguous(m[1:])
        normed = self._encode_image(x)
        for _ in range(refinement_steps):
            cv = self._cost_volume(curf, a, src, geo, bk, ray, rng)
            logit = self.decode(self._cv_encoder(cv, normed, ph, pw), ph, pw)
            rng = _refine(mx.exp(_log_depth(logit, rng)), rng)
        cv = self._cost_volume(curf, a, src, geo, bk, ray, rng)
        logit, sky_l = self.decode_sky(self._cv_encoder(cv, normed, ph, pw), ph, pw)
        depth = sdh.bilinear(mx.exp(_log_depth(logit, rng)).astype(f32), *size, align=False)[..., 0]
        sky = sdh.bilinear(mx.sigmoid(sky_l), *size, align=False)[..., 0]
        out = {"depth": depth, "mask": sky < _SKY, "sky": sky, "depth_range": rng[None]}
        mx.eval(out)
        return out

    def scene(  # noqa: PLR0913 - the views, cameras and options
        self,
        images: mx.array,
        k: np.ndarray,
        c2w: np.ndarray,
        depth_range: np.ndarray | None,
        *,
        long_side: int,
        refinement_steps: int,
    ) -> Callable[[Sequence[int] | None], dict[str, mx.array]]:
        """The matching features of every view once; the returned function predicts one reference's maps.

        `images` `[N, 3, H, W]` float32 in `[0, 1]`, `k` `[N, 3, 3]`, `c2w` `[N, 4, 4]` (numpy), `depth_range` `[2]`
        or None. Its argument is the view order (the reference first) or None for the given order; the maps come
        back evaluated: depth `[1, H, W]`, mask (not sky), sky probability, the depth range used `[1, 2]`.
        """
        mf.options(half_wino_f32=False)
        size = (int(images.shape[-2]), int(images.shape[-1]))
        x, m = steps(self._prepare, images, long_side)

        def predict(order: Sequence[int] | None) -> dict[str, mx.array]:
            xo, mo, ko, co = x[:1], m, k, c2w
            if order is not None:
                idx = mx.array(list(order))
                xo, mo, ko, co = x[idx[:1]], m[idx], k[list(order)], c2w[list(order)]
            rng = None if depth_range is None else np.asarray(depth_range, np.float32).reshape(-1)[:2]
            return steps(self._predict, xo, mo, size, ko, co, rng, refinement_steps)

        return predict
