// MVSAnywhere's kernels for AMD GPUs: the cost volume's MLP on the matrix instructions of RDNA 3 (`../hip/wmma.h`), 16 samples at a
// time.
#include "mvsanywhere_kernels.cu"
#include "wmma.h"

#define CONSTANT const __attribute__((address_space(4)))  // read by scalar loads where the index is that of the whole wave

constexpr int DEPTHS = 8;  // planes of a wave (`_AMD_PLANES` in __init__.py)

// Both halves of a row of 16: the lower lanes have its values 0-7, the upper ones 8-15.
DEVICE Half16 both(Half8 own) {
    typedef unsigned Uint4 __attribute__((vector_size(16)));
    Uint4 other = __builtin_bit_cast(Uint4, own);
#pragma unroll
    for (int i = 0; i < 4; ++i) other[i] = opposite(other[i]);
    const Half8 got = __builtin_bit_cast(Half8, other), low = in_upper(got, own), high = in_upper(own, got);
    return __builtin_shufflevector(low, high, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}
DEVICE Half16 leaky(Float8 v) {
    Half8 h;
#pragma unroll
    for (int e = 0; e < 8; ++e) h[e] = (_Float16)lrelu(v[e]);
    return all(h);
}

// `mvsa_cv_fused`, a wave for 16 pixels (lane & 15) and DEPTHS planes. Fp16 factors, fp32 sums. A lane has every other of the
// 32 hidden values of its pixel, 16 j + 2 e + upper(), and the opposite lane the rest; a sample's features are split 8 and 8.
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(32, 32))) void mvsa_cv_amd(
    const float* ray, const float* A, const float* cur, const __half* src, const float* geo, const float* Bk, const float* planes,
    const float* range, float* out, int K, int h, int w, const MlpWeights)
{
    // the weights in the kernel's arguments, behind 9 pointers and 3 ints: indexed by the lane, a copy would go to scratch memory
    CONSTANT MlpWeights* wt = (CONSTANT MlpWeights*)((CONSTANT char*)__builtin_amdgcn_kernarg_segment_ptr() + 9 * 8 + 3 * 4);
    CONSTANT float *geos = (CONSTANT float*)geo, *views = (CONSTANT float*)Bk, *depths = (CONSTANT float*)planes;
    const int lane = threadIdx.x & 15, up = upper() ? 1 : 0, hw = h * w;
    const int pixel = blockIdx.x * 16 + lane, p = min(pixel, hw - 1);
    const float mn = ((CONSTANT float*)range)[0], mx = ((CONSTANT float*)range)[1];

    Half16 w1[2][2], w2[2][2];  // row `lane` of the 16 x 16 tiles
    float w3[2][2][8], a[2][8], cf[8];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            w1[j][0][i] = (_Float16)wt->w1[(16 * j + lane) * NDYN + i];
            w1[j][1][i] = i < NDYN - 16 ? (_Float16)wt->w1[(16 * j + lane) * NDYN + 16 + min(i, NDYN - 17)] : (_Float16)0;
            w2[j][0][i] = (_Float16)wt->w2[(16 * j + lane) * NH + i];
            w2[j][1][i] = (_Float16)wt->w2[(16 * j + lane) * NH + 16 + i];
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int row = 16 * j + 2 * e;
            w3[0][j][e] = in_upper((float)wt->w3[row + 1], (float)wt->w3[row]);
            w3[1][j][e] = in_upper((float)wt->w3[NH + row + 1], (float)wt->w3[NH + row]);
            a[j][e] = A[(row + up) * hw + p];
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) cf[i] = cur[(8 * up + i) * hw + p];
    const float rx = ray[p], ry = ray[hw + p], rz = ray[2 * hw + p];
    const float cn = fmaxf(sqrtf(rx * rx + ry * ry + rz * rz), 1e-12f), cx = rx / cn, cy = ry / cn, cz = rz / cn;

    for (int n = 0; n < DEPTHS; ++n) {
        const int di = blockIdx.y * DEPTHS + n;
        const float d = depths[di], pn = (d - mn) / mx, wx = d * rx, wy = d * ry, wz = d * rz;
        float m = -1e30f, s = 0.f, acc = 0.f;
        for (int k = 0; k < K; ++k) {
            CONSTANT float *g = geos + k * 16, *b = views + k * NH;
            const float X = g[0] * wx + g[1] * wy + g[2] * wz + g[3], Y = g[4] * wx + g[5] * wy + g[6] * wz + g[7];
            const float Z = g[8] * wx + g[9] * wy + g[10] * wz + g[11], zd = Z + 1e-8f;
            const float sc = fabsf(Z) > 1e-8f ? 1.f / zd : 1.f, mask = zd > 0.f ? 1.f : 0.f;
            // the position in the map, as grid_sample has it for uv = 2 pix / size - 1; far outside: zeros
            const float ix = fminf(fmaxf(X * sc - 0.5f, -4.f), (float)w + 4.f), iy = fminf(fmaxf(Y * sc - 0.5f, -4.f), (float)h + 4.f);
            const float fx = floorf(ix), fy = floorf(iy), ax = ix - fx, ay = iy - fy;
            const int x0 = (int)fx, y0 = (int)fy;
            const Global view = (Global)src + (size_t)k * hw * 16 + 8 * up;
            float wf[8] = {};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int xx = x0 + (c & 1), yy = y0 + (c >> 1);
                const bool in = xx >= 0 && xx < w && yy >= 0 && yy < h;
                const float bw = in ? ((c & 1) ? ax : 1.f - ax) * ((c >> 1) ? ay : 1.f - ay) : 0.f;
                const Aligned8 v = *(GLOBAL Aligned8*)(view + (min(max(yy, 0), h - 1) * w + min(max(xx, 0), w - 1)) * 16);
#pragma unroll
                for (int i = 0; i < 8; ++i) wf[i] = fmaf(bw, (float)v[i], wf[i]);
            }
            float dot = 0.f;
            Half8 own;
#pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(wf[i], cf[i], dot), own[i] = (_Float16)wf[i];
            dot = (dot + opposite(dot)) * mask;
            float sx = wx - g[12], sy = wy - g[13], sz = wz - g[14];
            const float sn = 1.f / fmaxf(sqrtf(sx * sx + sy * sy + sz * sz), 1e-12f);
            sx *= sn, sy *= sn, sz *= sn;
            Half16 in0 = both(own), in1 = {};
            in1[0] = (_Float16)mask, in1[1] = (_Float16)((zd - mn) / mx), in1[2] = (_Float16)dot;
            in1[3] = (_Float16)(cx * sx + cy * sy + cz * sz), in1[4] = (_Float16)sx, in1[5] = (_Float16)sy, in1[6] = (_Float16)sz;
            Half16 hidden[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                Float8 t;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = 16 * j + 2 * e;
                    t[e] = a[j][e] + in_upper(wt->w1pn[row + 1] * pn + b[row + 1], wt->w1pn[row] * pn + b[row]);
                }
                hidden[j] = leaky(multiply(w1[j][1], in1, multiply(w1[j][0], in0, t)));
            }
            float o0 = 0.f, o1 = 0.f;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                Float8 t;
#pragma unroll
                for (int e = 0; e < 8; ++e) t[e] = in_upper((float)wt->b2[16 * j + 2 * e + 1], (float)wt->b2[16 * j + 2 * e]);
                t = multiply(w2[j][1], hidden[1], multiply(w2[j][0], hidden[0], t));
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float v = lrelu(t[e]);
                    o0 = fmaf(w3[0][j][e], v, o0), o1 = fmaf(w3[1][j][e], v, o1);
                }
            }
            o0 += opposite(o0) + wt->b3[0], o1 += opposite(o1) + wt->b3[1];
            const float top = fmaxf(m, o1), old = __expf(m - top), e = __expf(o1 - top);
            s = s * old + e, acc = acc * old + e * o0, m = top;
        }
        if (!up && pixel < hw) out[(size_t)di * hw + p] = acc / s;
    }
}
