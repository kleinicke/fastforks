// `sparse_conv.cu` for AMD GPUs: the convolutions on the matrix instructions of RDNA 3 (`../hip/wmma.h`), the other kernels as there.
#include "sparse_conv.cu"
#include "wmma.h"

namespace {

// The conv of `subm_conv` with w [C_out, 27, C_in] as stored: a lane reads one filter's and one voxel's 16 channels. A block has GM x GN
// waves of MM x 16 voxels and NN x 16 filters each. It gathers a tap's voxels and filters to shared memory, for all its waves, four
// steps of 16 channels at a time, and skips the taps that none of its voxels has. All sums are fp32.
template <int MM, int NN, int GM, int GN>
DEVICE void gather_conv(const half* x, const int* nbr, const int* perm, const half* w, const half* bias, const half* res, half* out,
                        const long long* z, int N, int Cin, int Cout, int act, int H, int W) {
    constexpr int TM = 16 * MM * GM, TN = 16 * NN * GN, Threads = 32 * GM * GN, Stages = 4, Stage = (TM + TN) * 32;
    static_assert(TM + TN <= Threads, "a thread brings one voxel or one filter");
    __shared__ __align__(16) char smem[Stages * (TM + TN) * 32];  // [stage][voxel, then filter][16 channels]
    __shared__ int row[NTAP][TM];                                 // the voxels' neighbours, -1 for none
    __shared__ unsigned any;                                      // the taps that one of them has
    const int t = threadIdx.x, lane = t & 15, own = t / 32, n0 = blockIdx.y * TN;
    const auto voxel = [&](int r) { return r < N ? (perm ? perm[r] : r) : -1; };
    const bool voxels = t < TM, brings = t < TM + TN;
    const int vox = voxels ? voxel(blockIdx.x * TM + t) : -1;

    // The neighbours: from the table, or on the grid level as `grid_nbr` finds them
    unsigned mine = 0;
    if (voxels) {
        int to[NTAP];
#pragma unroll
        for (int v = 0; v < NTAP; ++v) to[v] = -1;
        if (vox >= 0 && z) {
            const int i = vox / W % H, j = vox % W;
            const long long here = z[vox];
#pragma unroll
            for (int k = 0; k < 9; ++k) {
                const int di = k / 3 - 1, dj = k % 3 - 1, s = vox + di * W + dj;
                const bool in = (unsigned)(i + di) < (unsigned)H && (unsigned)(j + dj) < (unsigned)W;
                const long long d = z[in ? s : vox] - here;
#pragma unroll
                for (int e = 0; e < 3; ++e) to[k * 3 + e] = in && d == e - 1 ? s : -1;
            }
        } else if (vox >= 0) {
#pragma unroll
            for (int v = 0; v < NTAP; ++v) to[v] = nbr[(long long)v * N + vox];
        }
#pragma unroll
        for (int v = 0; v < NTAP; ++v) row[v][t] = to[v], mine |= to[v] >= 0 ? 1u << v : 0u;
    }
    if (t == 0) any = 0;
    sync_shared();
    mine = warp_or(mine);
    if ((t & 31) == 0) atomicOr(&any, mine);
    sync_shared();

    Float8 acc[MM * NN];
#pragma unroll
    for (int i = 0; i < MM * NN; ++i) acc[i] = Float8{};
    const int mx = own % GM * 16 * MM, nx = own / GM * 16 * NN, f = n0 + t - TM;
    const char *from_x = smem + (mx + lane) * 32, *from_w = smem + (TM + nx + lane) * 32;
    const int steps = Cin / 16;
    unsigned left = any;
    Half16 next[Stages];
    Global at = (Global)(const half*)zeros;
    int step = 0, c = 0;
    // The next `Stages` steps: of the tap at hand, then of the next one that a voxel of the block has
    auto open = [&]() {
        const int v = __ffs(left) - 1;
        left &= left - 1;
        c = 0;
        if (voxels) {
            const int r = row[v][t];
            step = r >= 0 ? 16 : 0, at = r >= 0 ? (Global)x + (long long)r * Cin : (Global)(const half*)zeros;
        } else if (brings) {
            step = 16, at = (Global)w + ((long long)f * NTAP + v) * Cin;
        }
    };
    int todo = __popc(left) * steps;
    auto fetch = [&](int count) {
#pragma unroll
        for (int q = 0; q < Stages; ++q)
            if (q < count) {
                if (c == steps) open();
                next[q] = load(at, false);
                at += step, ++c;
            }
    };
    if (todo) open();
    fetch(todo);
    for (; todo > 0; todo -= Stages) {
        const int now = todo < Stages ? todo : Stages;
#pragma unroll
        for (int q = 0; q < Stages; ++q)
            if (q < now && brings) *(SHARED Half16*)(smem + q * Stage + t * 32) = next[q];
        fetch(todo - Stages);  // arrives during the products
        sync_shared();
        for (int q = 0; q < now; ++q) {
            Half16 a[NN], b[MM];
#pragma unroll
            for (int j = 0; j < NN; ++j) a[j] = *(const SHARED Half16*)(from_w + q * Stage + j * 512);
#pragma unroll
            for (int i = 0; i < MM; ++i) b[i] = *(const SHARED Half16*)(from_x + q * Stage + i * 512);
#pragma unroll
            for (int i = 0; i < MM; ++i)
#pragma unroll
                for (int j = 0; j < NN; ++j) acc[i * NN + j] = multiply(a[j], b[i], acc[i * NN + j]);
        }
        sync_shared();
    }
    int i = 0, j = 0;
#pragma clang loop unroll(disable)
    for (int piece = 0; piece < MM * NN; ++piece) {
        const int r = voxel(blockIdx.x * TM + mx + i * 16 + lane), col = n0 + nx + j * 16 + (upper() ? 8 : 0);
        float v[8];
        eight(acc[0], v);
        if (r >= 0 && col < Cout) {
            const Aligned8 b = *(GLOBAL Aligned8*)(bias + col);
            const Aligned8 more = res ? *(GLOBAL Aligned8*)(res + (long long)r * Cout + col) : Aligned8{};
            Aligned8 h;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float s = v[e] + (float)b[e] + (float)more[e];
                h[e] = (_Float16)(act ? s / (1.f + __expf(-s)) : s);
            }
            *(Aligned8*)(out + (long long)r * Cout + col) = h;
        }
#pragma unroll
        for (int k = 1; k < MM * NN; ++k) acc[k - 1] = acc[k];
        if (++j == NN) j = 0, ++i;
    }
}

}  // namespace

// gather_n{TN}: blocks of 64 voxels x TN filters, C_in % 16 == 0, C_out % TN == 0
#define GATHER(name, MM, NN, GM, GN)                                                                                        \
    extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(32 * GM * GN, 32 * GM * GN))) void                     \
        name(const half* x, const int* nbr, const int* perm, const half* w, const half* bias, const half* res,              \
             half* out, const long long* z, int N, int Cin, int Cout, int act, int H, int W) {                              \
        gather_conv<MM, NN, GM, GN>(x, nbr, perm, w, bias, res, out, z, N, Cin, Cout, act, H, W);                           \
    }
GATHER(gather_n32, 1, 2, 4, 1)
GATHER(gather_n64, 2, 2, 2, 2)
