// fastbb: NHWC instance norm for fp16 / bf16, from the fastbb package (Apache-2.0), and the window attention, Restormer
// and RoPE kernels below. Nothing here depends on the input size.
#include <cuda_fp16.h>
#include <stdint.h>

// ------------------------------------------------------------------------------------------------ instance norm NHWC
// x [N, HW, C] (channels-last), C % 8 == 0. Stats in one read: per block, sums of (x - a) and (x - a)^2 around the block's
// first value a (no cancellation) -> (mean, M2); blocks merged in a fixed order with Chan's formula (in_stats_final)
// -> st[N, C, 2] = (mean, rstd). Deterministic, no atomics. Apply: y = (x - mean) * rstd (* w + b) (relu) -> same layout, in place allowed.
#include <cuda_bf16.h>
template <typename T> __device__ __forceinline__ float2 to_f2(uint32_t v);
template <> __device__ __forceinline__ float2 to_f2<__half>(uint32_t v) { return __half22float2(*reinterpret_cast<__half2*>(&v)); }
template <> __device__ __forceinline__ float2 to_f2<__nv_bfloat16>(uint32_t v) { return __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v)); }
template <typename T> __device__ __forceinline__ uint32_t from_f2(float a, float b);
template <> __device__ __forceinline__ uint32_t from_f2<__half>(float a, float b) { __half2 h = __floats2half2_rn(a, b); return *reinterpret_cast<uint32_t*>(&h); }
template <> __device__ __forceinline__ uint32_t from_f2<__nv_bfloat16>(float a, float b) { __nv_bfloat162 h = __floats2bfloat162_rn(a, b); return *reinterpret_cast<uint32_t*>(&h); }

// merge (nb, mb, qb) into (na, ma, qa): Chan et al. (count, mean, sum of squared deviations)
__device__ __forceinline__ void chan_merge(float& na, float& ma, float& qa, float nb, float mb, float qb) {
    const float n = na + nb;
    if (nb == 0.f) return;
    const float d = mb - ma, f = nb / n;
    ma += d * f;
    qa += qb + d * d * na * f;
    na = n;
}

// grid (blocks over HW, N), 256 threads; thread t: channel group g = t % G (G = C/8), row r0 = t / G, rows step 256/G.
// Sums of (x - a) and (x - a)^2 around a = the block's first row (a value of the same channel, so no cancellation), reduced
// in shared memory in a fixed order -> partial [N, gridDim.x, C, 2] = per block (mean, M2); the block's count is
// min(rpb, HW - blockIdx.x * rpb).
template <typename T>
__device__ void in_stats_impl(const T* __restrict__ x, float* __restrict__ partial, int HW, int C, int rows_per_block) {
    extern __shared__ float sh[];  // [256][16] partial sums
    const int G = C >> 3, t = threadIdx.x, n = blockIdx.y;
    const int R = 256 / G;  // rows in flight per iteration (G <= 256)
    const int g = t % G, r0 = t / G;
    const int beg = blockIdx.x * rows_per_block, end = min(HW, beg + rows_per_block);
    if (beg >= end) return;  // empty tail block (in_stats_final skips it)
    const T* xn = x + (size_t)n * HW * C + g * 8;
    float a[8], s[8], q[8];
    {
        uint4 v = *reinterpret_cast<const uint4*>(xn + (size_t)beg * C);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; i++) { float2 f = to_f2<T>(w[i]); a[2 * i] = f.x; a[2 * i + 1] = f.y; }
    }
#pragma unroll
    for (int i = 0; i < 8; i++) s[i] = q[i] = 0.f;
    if (r0 < R) {
        for (int r = beg + r0; r < end; r += R) {
            uint4 v = *reinterpret_cast<const uint4*>(xn + (size_t)r * C);
            uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                float2 f = to_f2<T>(w[i]);
                const float dx = f.x - a[2 * i], dy = f.y - a[2 * i + 1];
                s[2 * i] += dx; s[2 * i + 1] += dy;
                q[2 * i] = fmaf(dx, dx, q[2 * i]); q[2 * i + 1] = fmaf(dy, dy, q[2 * i + 1]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; i++) { sh[t * 16 + i] = s[i]; sh[t * 16 + 8 + i] = q[i]; }
    __syncthreads();
    if (t < G) {  // thread g sums the R partials of its group
        float sa[16];
#pragma unroll
        for (int i = 0; i < 16; i++) sa[i] = 0.f;
        for (int r = 0; r < R; r++) {
            const float* p = sh + (r * G + t) * 16;
#pragma unroll
            for (int i = 0; i < 16; i++) sa[i] += p[i];
        }
        const float inv = 1.f / (float)(end - beg);
        float* o = partial + (((size_t)n * gridDim.x + blockIdx.x) * C + t * 8) * 2;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const float m = sa[i] * inv;
            o[2 * i] = a[i] + m;
            o[2 * i + 1] = fmaxf(sa[8 + i] - sa[i] * m, 0.f);
        }
    }
}

// one warp per (n, c): lane l merges blocks l, l + 32, ... in order, then a fixed shuffle tree -> st[n, c] = (mean, rstd)
// nc32 / nc16 (optional, batch 1): the same statistics in fastbb.normconv's layout, fp32 [2, C] (rstd; mean) and fp16 [2, C]
// (rstd; -mean * rstd)
extern "C" __global__ void __launch_bounds__(256) in_stats_final(const float* __restrict__ partial, float* __restrict__ st, int N,
                                                                 int nb, int HW, int C, int rpb, float eps,
                                                                 float* __restrict__ nc32, __half* __restrict__ nc16) {
    const int i = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= N * C) return;
    const int n = i / C, c = i % C;
    float na = 0.f, ma = 0.f, qa = 0.f;
    for (int b = lane; b < nb; b += 32) {
        const int cnt = min(rpb, HW - b * rpb);
        if (cnt <= 0) break;
        const float* p = partial + (((size_t)n * nb + b) * C + c) * 2;
        chan_merge(na, ma, qa, (float)cnt, p[0], p[1]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float nb2 = __shfl_down_sync(0xffffffffu, na, o), mb = __shfl_down_sync(0xffffffffu, ma, o),
                    qb = __shfl_down_sync(0xffffffffu, qa, o);
        if (lane < o) chan_merge(na, ma, qa, nb2, mb, qb);
    }
    if (lane == 0) {
        const float rstd = rsqrtf(qa / (float)HW + eps);
        st[2 * i] = ma;
        st[2 * i + 1] = rstd;
        if (nc32) {
            nc32[i] = rstd; nc32[C + i] = ma;
            nc16[i] = __float2half(rstd); nc16[C + i] = __float2half(-ma * rstd);
        }
    }
}

// grid-stride over N*HW*C/8 vectors
template <typename T>
__device__ void in_apply_impl(const T* __restrict__ x, T* __restrict__ y, const float* __restrict__ st, const float* __restrict__ w,
                              const float* __restrict__ b, const T* __restrict__ res, int N, int HW, int C, float eps, int relu) {
    const int G = C >> 3;
    const size_t total = (size_t)N * HW * G;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const int g = (int)(i % G);
        const int n = (int)(i / ((size_t)HW * G));
        uint4 v = reinterpret_cast<const uint4*>(x)[i];
        uint32_t u[4] = {v.x, v.y, v.z, v.w};
        uint4 rv = make_uint4(0, 0, 0, 0);
        if (relu == 2) rv = reinterpret_cast<const uint4*>(res)[i];
        const uint32_t ru[4] = {rv.x, rv.y, rv.z, rv.w};
        const float* sp = st + ((size_t)n * C + g * 8) * 2;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            float2 f = to_f2<T>(u[k]);
            float2 fr = to_f2<T>(ru[k]);
            float r[2] = {f.x, f.y}, rr[2] = {fr.x, fr.y};
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int c = 2 * k + j;
                r[j] = (r[j] - sp[2 * c]) * sp[2 * c + 1];
                if (w) r[j] = r[j] * w[g * 8 + c] + b[g * 8 + c];
                if (relu) r[j] = fmaxf(r[j], 0.f);
                if (relu == 2) r[j] = fmaxf(r[j] + rr[j], 0.f);  // RAFT ResidualBlock tail: relu(res + relu(norm(y)))
            }
            u[k] = from_f2<T>(r[0], r[1]);
        }
        reinterpret_cast<uint4*>(y)[i] = make_uint4(u[0], u[1], u[2], u[3]);
    }
}
extern "C" __global__ void __launch_bounds__(256) in_stats_h(const __half* x, float* partial, int HW, int C, int rpb) { in_stats_impl<__half>(x, partial, HW, C, rpb); }
extern "C" __global__ void __launch_bounds__(256) in_stats_b(const __nv_bfloat16* x, float* partial, int HW, int C, int rpb) { in_stats_impl<__nv_bfloat16>(x, partial, HW, C, rpb); }
extern "C" __global__ void __launch_bounds__(256) in_apply_h(const __half* x, __half* y, const float* st, const float* w, const float* b, const __half* res, int N, int HW, int C, float eps, int relu) { in_apply_impl<__half>(x, y, st, w, b, res, N, HW, C, eps, relu); }
extern "C" __global__ void __launch_bounds__(256) in_apply_b(const __nv_bfloat16* x, __nv_bfloat16* y, const float* st, const float* w, const float* b, const __nv_bfloat16* res, int N, int HW, int C, float eps, int relu) { in_apply_impl<__nv_bfloat16>(x, y, st, w, b, res, N, HW, C, eps, relu); }

// ------------------------------------------------------------------------------------------------ window attention + RPE
// NMRF / BridgeDepth WindowAttention (Swin-style windows of ws x ws cells x n candidates = T tokens, head_dim 32) with
// relative-position embeddings on q, k and v, from our NMRF fork (nmrf_kernels.cu win_rpe_attn). Same math as upstream:
//   logit_ij = q_i . k_j + q_i . Ek[r(ci,cj)] + k_j . Eq[r(ci,cj)] + mask[w % nW][i][j]      (q, Eq scaled)
//   out_i    = sum_j softmax_j(logit_ij) * (v_j + Ev[r(ci,cj)])
// with r = (hi - hj + ws - 1) * (2 ws - 1) + (wi - wj + ws - 1) (Swin relative_position_index), cell c = token / n.
// fp16 in / out, fp32 math. Tokens are read straight from the packed qkv projection and written in place of the output
// (no window partition / cyclic shift copies): token i of window w = (b, wy, wx) is grid cell
//   ((wy * ws + cy + shift) % Hc, (wx * ws + cx + shift) % Wc) of image b, candidate i % n  (cell (cy, cx) = i / n),
// row ((b * Hc + y) * Wc + x) * n + cand of qkv [rows, ld_in] (q | k | v at columns h*32, C + h*32, 2C + h*32) and of
// out [rows, ld_out] (column h*32). Hc = Wc = ws, shift 0 gives windows stored one after another (row w * T + i).
// One CTA per (wpc windows, head), looping over `wloop` such groups (the head's embedding table is loaded once); one
// thread per query token; K, V and the table in shared memory, read as half2. mask: fp32 [nW, T, T] or null.
#define WRA_D2 16
extern "C" __global__ void win_rpe_attn(const __half* __restrict__ qkv, int ld_in, int C, const __half* __restrict__ table,
                                        int tstride, const float* __restrict__ mask, int nW, int heads, int T, int ws, int n,
                                        int Hc, int Wc, int shift, float scale, __half* __restrict__ out, int ld_out,
                                        int nwin, int wpc, int wloop) {
    extern __shared__ __half2 wra_smem[];
    const int R = (2 * ws - 1) * (2 * ws - 1);
    __half2* se = wra_smem;              // [R, 3 * D2]: Eq | Ek | Ev of this head
    __half2* sk = se + R * 3 * WRA_D2;   // [wpc, T, D2]
    __half2* sv = sk + wpc * T * WRA_D2; // [wpc, T, D2]
    const int h = blockIdx.y;
    for (int x = threadIdx.x; x < R * 3 * WRA_D2; x += blockDim.x) {
        int r = x / (3 * WRA_D2), c = x - r * 3 * WRA_D2;
        se[x] = reinterpret_cast<const __half2*>(table + (long long)r * tstride + h * 96)[c];
    }
    const int nwy = Hc / ws, nwx = Wc / ws;
    const int ld_in2 = ld_in / 2, ld_out2 = ld_out / 2, coff2 = C / 2, hoff2 = h * WRA_D2;
    auto row_of = [&](int w, int i) -> long long {
        int b = w / (nwy * nwx), r = w - b * nwy * nwx;
        int wy = r / nwx, wx = r - wy * nwx;
        int cell = i / n, cand = i - cell * n;
        int cy = cell / ws, cx = cell - cy * ws;
        int y = wy * ws + cy + shift, x = wx * ws + cx + shift;
        if (y >= Hc) y -= Hc;
        if (x >= Wc) x -= Wc;
        return (((long long)b * Hc + y) * Wc + x) * n + cand;
    };
    const __half2* qkv2 = reinterpret_cast<const __half2*>(qkv);
    for (int it = 0; it < wloop; ++it) {
        const int w0 = (blockIdx.x * wloop + it) * wpc;
        if (w0 >= nwin) break;
        if (it > 0) __syncthreads();  // previous group's K / V reads are done
        for (int x = threadIdx.x; x < wpc * T * WRA_D2; x += blockDim.x) {
            int wl = x / (T * WRA_D2), rem = x - wl * T * WRA_D2;
            int j = rem / WRA_D2, e = rem - j * WRA_D2;
            int w = w0 + wl;
            if (w < nwin) {
                long long base = row_of(w, j) * ld_in2 + hoff2 + e;
                sk[x] = qkv2[base + coff2];
                sv[x] = qkv2[base + 2 * coff2];
            }
        }
        __syncthreads();
        const int wl = threadIdx.x / T, i = threadIdx.x - wl * T;
        const int w = w0 + wl;
        if (wl >= wpc || w >= nwin) continue;
        const long long row = row_of(w, i);
        float2 qi[WRA_D2];
#pragma unroll
        for (int e = 0; e < WRA_D2; ++e) {
            float2 t = __half22float2(qkv2[row * ld_in2 + hoff2 + e]);
            qi[e] = make_float2(t.x * scale, t.y * scale);
        }
        const int ci = i / n, hi = ci / ws, wi = ci - hi * ws;
        const float* mrow = mask ? mask + ((long long)(w % nW) * T + i) * T : nullptr;
        const __half2* kw = sk + wl * T * WRA_D2;
        const __half2* vw = sv + wl * T * WRA_D2;
        float m = -INFINITY, s = 0.f;
        float2 acc[WRA_D2];
#pragma unroll
        for (int e = 0; e < WRA_D2; ++e) acc[e] = make_float2(0.f, 0.f);
        for (int j = 0; j < T; ++j) {
            float l = mrow ? mrow[j] : 0.f;
            if (l == -INFINITY) continue;
            const int cj = j / n, hj = cj / ws, wj = cj - hj * ws;
            const int r = (hi - hj + ws - 1) * (2 * ws - 1) + (wi - wj + ws - 1);
            const __half2* eq = se + r * 3 * WRA_D2;
            const __half2* ek = eq + WRA_D2;
            const __half2* kj = kw + j * WRA_D2;
            float a = 0.f, b = 0.f;
#pragma unroll
            for (int e = 0; e < WRA_D2; ++e) {
                float2 kv = __half22float2(kj[e]);
                float2 kk = __half22float2(ek[e]);
                float2 qq = __half22float2(eq[e]);
                a += qi[e].x * (kv.x + kk.x) + qi[e].y * (kv.y + kk.y);
                b += kv.x * qq.x + kv.y * qq.y;
            }
            l += a + b * scale;
            float mn = fmaxf(m, l);
            float c = __expf(m - mn), p = __expf(l - mn);
            s = s * c + p;
            const __half2* ev = eq + 2 * WRA_D2;
            const __half2* vj = vw + j * WRA_D2;
#pragma unroll
            for (int e = 0; e < WRA_D2; ++e) {
                float2 vv = __half22float2(vj[e]);
                float2 ee = __half22float2(ev[e]);
                acc[e].x = acc[e].x * c + p * (vv.x + ee.x);
                acc[e].y = acc[e].y * c + p * (vv.y + ee.y);
            }
            m = mn;
        }
        const float inv = 1.f / s;
        __half2* o = reinterpret_cast<__half2*>(out) + row * ld_out2 + hoff2;
#pragma unroll
        for (int e = 0; e < WRA_D2; ++e) o[e] = __floats2half2_rn(acc[e].x * inv, acc[e].y * inv);
    }
}

// ------------------------------------------------------------------------------------------------ Restormer blocks (NHWC)
// From fastbb.normconv / fastbb.fused (exp 006, used by our DLNR fork's Restormer extractor).
// Restormer GDFN core: depthwise 3x3 (stride 1, zero pad 1) over 2h channels + GELU(erf) gate
//   y[n, p, c] = gelu(dw(x)[c]) * dw(x)[c + h],  x [N, H, W, 2h] NHWC fp16, w fp32 [9][2h], bias fp32 [2h] or null
// one thread = V channels (h % V == 0) x TW = 4 consecutive output pixels of a row; consecutive threads = consecutive
// channel groups (coalesced); fp32 math. Launch ceil(N * H * ceil(W / 4) * h / V / 128) blocks of 128.
template <int V, int TW>
__device__ __forceinline__ void dwgate_impl(const __half* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                                            __half* __restrict__ y, int N, int H, int W, int h) {
    int hg = h / V, Wt = (W + TW - 1) / TW;
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    long long total = (long long)N * H * Wt * hg;
    if (i >= total) return;
    int c = V * (int)(i % hg);
    long long t = i / hg;
    int x0 = (int)(t % Wt) * TW;
    t /= Wt;
    int yh = (int)(t % H);
    long long n = t / H;
    int C2 = 2 * h;
    float wa[9][V], wb[9][V];
#pragma unroll
    for (int k = 0; k < 9; ++k)
#pragma unroll
        for (int v = 0; v < V; ++v) { wa[k][v] = __ldg(w + k * C2 + c + v); wb[k][v] = __ldg(w + k * C2 + c + h + v); }
    float acc_a[TW][V], acc_b[TW][V];
#pragma unroll
    for (int j = 0; j < TW; ++j)
#pragma unroll
        for (int v = 0; v < V; ++v) {
            acc_a[j][v] = b ? __ldg(b + c + v) : 0.f;
            acc_b[j][v] = b ? __ldg(b + c + h + v) : 0.f;
        }
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        int yy = yh + r - 1;
        if (yy < 0 || yy >= H) continue;
        const __half* row = x + ((n * H + yy) * W) * (long long)C2;
#pragma unroll
        for (int q = 0; q < TW + 2; ++q) {
            int xx = x0 + q - 1;
            if (xx < 0 || xx >= W) continue;
            float va[V], vb[V];
            if (V == 4) {
                uint2 ra = *reinterpret_cast<const uint2*>(row + (long long)xx * C2 + c);
                uint2 rb = *reinterpret_cast<const uint2*>(row + (long long)xx * C2 + c + h);
                const __half* ha = reinterpret_cast<const __half*>(&ra);
                const __half* hb = reinterpret_cast<const __half*>(&rb);
#pragma unroll
                for (int v = 0; v < V; ++v) { va[v] = __half2float(ha[v]); vb[v] = __half2float(hb[v]); }
            } else if (V == 2) {
                float2 fa = __half22float2(*reinterpret_cast<const __half2*>(row + (long long)xx * C2 + c));
                float2 fb = __half22float2(*reinterpret_cast<const __half2*>(row + (long long)xx * C2 + c + h));
                va[0] = fa.x; va[V - 1] = fa.y; vb[0] = fb.x; vb[V - 1] = fb.y;
            } else {
                va[0] = __half2float(row[(long long)xx * C2 + c]);
                vb[0] = __half2float(row[(long long)xx * C2 + c + h]);
            }
#pragma unroll
            for (int j = 0; j < TW; ++j) {
                int s = q - j;  // tap column of output x0 + j
                if (s < 0 || s > 2) continue;
#pragma unroll
                for (int v = 0; v < V; ++v) {
                    acc_a[j][v] += va[v] * wa[r * 3 + s][v];
                    acc_b[j][v] += vb[v] * wb[r * 3 + s][v];
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < TW; ++j) {
        if (x0 + j >= W) break;
        long long po = ((n * H + yh) * W + x0 + j) * (long long)h + c;
        float o[V];
#pragma unroll
        for (int v = 0; v < V; ++v) {
            float a = acc_a[j][v];
            o[v] = 0.5f * a * (1.f + erff(a * 0.70710678118654752f)) * acc_b[j][v];
        }
        if (V == 4) {
            __align__(8) __half o4[4];
#pragma unroll
            for (int v = 0; v < V; ++v) o4[v] = __float2half(o[v]);
            *reinterpret_cast<uint2*>(y + po) = *reinterpret_cast<const uint2*>(o4);
        } else if (V == 2) {
            *reinterpret_cast<__half2*>(y + po) = __floats2half2_rn(o[0], o[V - 1]);
        } else {
            y[po] = __float2half(o[0]);
        }
    }
}
#define DWG_K(V) extern "C" __global__ void __launch_bounds__(128) dwgate_v##V(const __half* x, const float* w, \
    const float* b, __half* y, int N, int H, int W, int h) { dwgate_impl<V, 4>(x, w, b, y, N, H, W, h); }
DWG_K(1)
DWG_K(2)
DWG_K(4)
#undef DWG_K

// DINOv3 RoPE, in place on q and k of a packed qkv buffer [B, N, 3, H, 64] fp16 (patch tokens only; the first P tokens
// = cls + registers are not rotated). cs: fp32 table [N - P, 2, 32] = cos | sin (dims j and j + 32 share an angle).
// qs: factor applied to q of every token (the softmax scale 2^-3: exact in fp16; call the attention with scale 1).
// out[j] = x[j] c - x[j + 32] s, out[j + 32] = x[j + 32] c + x[j] s (= x cos + rotate_half(x) sin), in fp32.
extern "C" __global__ void __launch_bounds__(256) rope_qk_h(__half* qkv, const float* cs, int N, int P, int H, int total, float qs) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        int jj = i & 15;  // 16 half2 pairs per half row
        int r = i >> 4;
        int h = r % H; r /= H;
        int t = r & 1; r >>= 1;  // 0 = q, 1 = k
        int n = r % N; int b = r / N; int np = n - P;
        long long base = ((((long long)b * N + n) * 3 + t) * H + h) * 64;
        __half2* p1 = reinterpret_cast<__half2*>(qkv + base) + jj;
        __half2* p2 = reinterpret_cast<__half2*>(qkv + base + 32) + jj;
        float2 x1 = __half22float2(*p1), x2 = __half22float2(*p2);
        if (np < 0) {
            if (t == 0) { *p1 = __floats2half2_rn(x1.x * qs, x1.y * qs); *p2 = __floats2half2_rn(x2.x * qs, x2.y * qs); }
            continue;
        }
        float2 c = *(reinterpret_cast<const float2*>(cs + (long long)np * 64) + jj);
        float2 s = *(reinterpret_cast<const float2*>(cs + (long long)np * 64 + 32) + jj);
        float m = t ? 1.f : qs;
        *p1 = __floats2half2_rn((x1.x * c.x - x2.x * s.x) * m, (x1.y * c.y - x2.y * s.y) * m);
        *p2 = __floats2half2_rn((x2.x * c.x + x1.x * s.x) * m, (x2.y * c.y + x1.y * s.y) * m);
    }
}
