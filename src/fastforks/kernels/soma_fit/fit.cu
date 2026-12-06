// SOMA identity fit (gem-x-body): every inner joint's best-fit rotation in float64.
//
// cov:    one block per (joint m, person b): gathers the joint's near vertices, subtracts the joint centre in float32
//         (as `cuda.GpuFitter.rotations`), and sums target (x) origin in float64. No [rows, N, 3, 3] intermediate.
// kabsch: one thread per row: `cuda._best_rotation` after the product sum (plane-normal term, flatness regulariser,
//         SVD, sign-corrected polar factor). The SVD is a one-sided (Hestenes) Jacobi in float64; only u1, u2 and V
//         are used: R = u1 v1^T + u2 v2^T + det(V) (u1 x u2) v3^T equals U diag(1, 1, det(U V^T)) V^T.

#include <cstdint>

namespace {

constexpr double kPlane = 1e-9;  // soma_fit._PLANE
constexpr int kThreads = 256;

__device__ inline void cross(const double* a, const double* b, double* c) {
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}

__device__ inline double norm3(const double* a) { return sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); }

__device__ inline double det3(const double* h) {  // row-major 3x3
    return h[0] * (h[4] * h[8] - h[5] * h[7]) - h[1] * (h[3] * h[8] - h[5] * h[6]) + h[2] * (h[3] * h[7] - h[4] * h[6]);
}

}  // namespace

// h [B*M, 9] f64 (row b*M + m), t01 [B*M, 6] f64: the first two target vectors (0 past the count).
// mesh [B, V, 3] f32, centre [B, M, 3] f32, near [M, N] i64, origin [M, N, 3] f64, count [M] i64.
extern "C" __global__ void __launch_bounds__(kThreads) cov(
    double* __restrict__ h, double* __restrict__ t01, const float* __restrict__ mesh, const float* __restrict__ centre,
    const int64_t* __restrict__ near, const double* __restrict__ origin, const int64_t* __restrict__ count, int verts,
    int joints, int width) {
    const int m = blockIdx.x, b = blockIdx.y, row = b * joints + m;
    const int n_real = static_cast<int>(count[m]);
    const float* c = centre + (static_cast<int64_t>(b) * joints + m) * 3;
    const float cx = c[0], cy = c[1], cz = c[2];
    const float* mb = mesh + static_cast<int64_t>(b) * verts * 3;
    double acc[9];
#pragma unroll
    for (int k = 0; k < 9; ++k) acc[k] = 0.0;
    for (int n = threadIdx.x; n < n_real; n += kThreads) {
        const int64_t v = near[static_cast<int64_t>(m) * width + n];
        const float* p = mb + v * 3;
        const double t[3] = {static_cast<double>(p[0] - cx), static_cast<double>(p[1] - cy),
                             static_cast<double>(p[2] - cz)};
        const double* o = origin + (static_cast<int64_t>(m) * width + n) * 3;
        const double o0 = o[0], o1 = o[1], o2 = o[2];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            acc[i * 3 + 0] += t[i] * o0;
            acc[i * 3 + 1] += t[i] * o1;
            acc[i * 3 + 2] += t[i] * o2;
        }
        if (n < 2) {
#pragma unroll
            for (int i = 0; i < 3; ++i) t01[row * 6 + n * 3 + i] = t[i];
        }
    }
    if (threadIdx.x < 2 && threadIdx.x >= n_real) {
#pragma unroll
        for (int i = 0; i < 3; ++i) t01[row * 6 + threadIdx.x * 3 + i] = 0.0;
    }
#pragma unroll
    for (int k = 0; k < 9; ++k) {
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) acc[k] += __shfl_down_sync(0xffffffffu, acc[k], s);
    }
    __shared__ double part[kThreads / 32][9];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) {
#pragma unroll
        for (int k = 0; k < 9; ++k) part[warp][k] = acc[k];
    }
    __syncthreads();
    if (threadIdx.x < 9) {
        double s = 0.0;
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) s += part[w][threadIdx.x];
        h[static_cast<int64_t>(row) * 9 + threadIdx.x] = s;
    }
}

// out [rows, 3, 3] f64. h [rows, 9] f64, or null: then h = sum_n t[r, n] (x) o[r, n] over `width` pairs.
// t: rows of `tstride` doubles; o: rows of `ostride` doubles, row r % operiod; count: row r % cperiod (i64).
// planes: add the plane-normal term of the first two pairs (`cuda._best_rotation` with N > 1).
extern "C" __global__ void kabsch(
    double* __restrict__ out, const double* __restrict__ hin, const double* __restrict__ t,
    const double* __restrict__ o, const int64_t* __restrict__ count, int tstride, int ostride, int operiod,
    int cperiod, int width, int planes, int rows) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const double* tr = t + static_cast<int64_t>(r) * tstride;
    const double* orow = o + static_cast<int64_t>(r % operiod) * ostride;
    double h[9];
    if (hin != nullptr) {
#pragma unroll
        for (int k = 0; k < 9; ++k) h[k] = hin[static_cast<int64_t>(r) * 9 + k];
    } else {
#pragma unroll
        for (int k = 0; k < 9; ++k) h[k] = 0.0;
        for (int n = 0; n < width; ++n) {
#pragma unroll
            for (int i = 0; i < 3; ++i)
#pragma unroll
                for (int j = 0; j < 3; ++j) h[i * 3 + j] += tr[n * 3 + i] * orow[n * 3 + j];
        }
    }
    if (planes) {
        double nt[3], no[3];
        cross(tr, tr + 3, nt);
        cross(orow, orow + 3, no);
        const double lt = norm3(nt), lo = norm3(no);
        if (lt > kPlane && lo > kPlane && count[r % cperiod] > 1) {
            const double sa = norm3(tr) / (lt + 1e-8), sb = norm3(orow) / (lo + 1e-8);
#pragma unroll
            for (int i = 0; i < 3; ++i)
#pragma unroll
                for (int j = 0; j < 3; ++j) h[i * 3 + j] += (nt[i] * sa) * (no[j] * sb);
        }
    }
    double size = 0.0;
#pragma unroll
    for (int i = 0; i < 3; ++i) size = fmax(size, fabs(h[i * 3]) + fabs(h[i * 3 + 1]) + fabs(h[i * 3 + 2]));
    size = fmax(size, 1e-8);
    const double flat = fmin(fmax((1e-6 - fabs(det3(h)) / (size * size * size)) / 1e-6, 0.0), 1.0);
    const double ridge = 0.05 * flat * size;
    h[0] += ridge;
    h[4] += ridge;
    h[8] += ridge;

    // One-sided Jacobi: rotate the columns of A = h until orthogonal; A V = U S.
    double a[3][3], v[3][3];  // a[col][row], v[col][row]
#pragma unroll
    for (int j = 0; j < 3; ++j)
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            a[j][i] = h[i * 3 + j];
            v[j][i] = i == j ? 1.0 : 0.0;
        }
    constexpr double kEps = 2.220446049250313e-16;
    for (int sweep = 0; sweep < 40; ++sweep) {
        bool rotated = false;
#pragma unroll
        for (int pair = 0; pair < 3; ++pair) {
            const int p = pair == 2 ? 1 : 0, q = pair == 0 ? 1 : 2;
            double alpha = 0.0, beta = 0.0, gamma = 0.0;
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                alpha += a[p][i] * a[p][i];
                beta += a[q][i] * a[q][i];
                gamma += a[p][i] * a[q][i];
            }
            if (fabs(gamma) <= kEps * sqrt(alpha * beta) || gamma == 0.0) continue;
            rotated = true;
            const double zeta = (beta - alpha) / (2.0 * gamma);
            const double tan = (zeta >= 0.0 ? 1.0 : -1.0) / (fabs(zeta) + sqrt(1.0 + zeta * zeta));
            const double cs = 1.0 / sqrt(1.0 + tan * tan), sn = cs * tan;
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                const double ap = a[p][i], aq = a[q][i];
                a[p][i] = cs * ap - sn * aq;
                a[q][i] = sn * ap + cs * aq;
                const double vp = v[p][i], vq = v[q][i];
                v[p][i] = cs * vp - sn * vq;
                v[q][i] = sn * vp + cs * vq;
            }
        }
        if (!rotated) break;
    }
    double sigma[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) sigma[j] = norm3(a[j]);
    int k0 = 0, k1 = 1, k2 = 2;  // columns by singular value, descending
    if (sigma[k0] < sigma[k1]) { const int s = k0; k0 = k1; k1 = s; }
    if (sigma[k1] < sigma[k2]) { const int s = k1; k1 = k2; k2 = s; }
    if (sigma[k0] < sigma[k1]) { const int s = k0; k0 = k1; k1 = s; }
    double u1[3], u2[3], u3[3];
    const double i1 = 1.0 / fmax(sigma[k0], 1e-300), i2 = 1.0 / fmax(sigma[k1], 1e-300);
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        u1[i] = a[k0][i] * i1;
        u2[i] = a[k1][i] * i2;
    }
    cross(u1, u2, u3);
    // det V of the reordered columns: det of the Jacobi V (+1, a product of rotations) times the permutation's sign
    const double vdet = (v[k0][0] * (v[k1][1] * v[k2][2] - v[k1][2] * v[k2][1]) -
                         v[k0][1] * (v[k1][0] * v[k2][2] - v[k1][2] * v[k2][0]) +
                         v[k0][2] * (v[k1][0] * v[k2][1] - v[k1][1] * v[k2][0])) >= 0.0 ? 1.0 : -1.0;
    double* res = out + static_cast<int64_t>(r) * 9;
#pragma unroll
    for (int i = 0; i < 3; ++i)
#pragma unroll
        for (int j = 0; j < 3; ++j)
            res[i * 3 + j] = u1[i] * v[k0][j] + u2[i] * v[k1][j] + vdet * u3[i] * v[k2][j];
}
