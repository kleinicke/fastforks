// `fvm_conv.cu` for AMD GPUs, with the transforms of large 3 x 3 convs (`Winograd` in `hip/fused_conv.h`).
#include "fvm_conv.cu"

struct Tiles {  // see `fvm_tiles`
    const Hf* x;
    Hf* y;
    int D, H, W, C, T, O, stride, pt, ph, pw, dh, dw, down, across, first, tiles;
};

// A tile's 4 channels per thread, 8 tiles and 64 channels per block. `Filters`: x is a weight [tiles, T, 3, 3, C].
template <bool Filters>
__global__ __attribute__((amdgpu_flat_work_group_size(128, 128))) void tiles_kernel(Tiles const p) {
    const int total = p.T * p.C, wide = (total + 63) / 64, t = threadIdx.x, tile = blockIdx.x / wide * 8 + t / 16, k = blockIdx.x % wide * 64 + t % 16 * 4;
    if (tile >= p.tiles || k >= (total + 15) / 16 * 16) return;
    constexpr int N = Filters ? 3 : 6;
    const int tap = k / p.C, c = k - tap * p.C, row = p.first + tile / p.across, image = row / p.down, plane = image % p.O * p.stride - p.pt + tap;
    const int h = Winograd::pixel(row - image * p.down, p.dh, 0) - p.ph, v = Winograd::pixel(tile % p.across, p.dw, 0) - p.pw;
    const bool some = k < total && (Filters || (unsigned)plane < (unsigned)p.D);  // zeros after the last channel
    const Hf* from = p.x + (Filters ? ((long long)tile * p.T + tap) * 9 : (((long long)(image / p.O) * p.D + plane) * p.H + h) * p.W + v) * p.C + c;
    const long long down = (Filters ? 3ll : (long long)p.dh * p.W) * p.C, right = (Filters ? 1ll : p.dw) * p.C;
    Winograd::V part[6][6];  // [column of the tile][point of its rows]
#pragma unroll
    for (int j = 0; j < N; ++j) {
        Winograd::V m[6];
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const bool in = some && (Filters || ((unsigned)(h + i * p.dh) < (unsigned)p.H && (unsigned)(v + j * p.dw) < (unsigned)p.W));
            m[i] = Winograd::load(in ? from + i * down + j * right : (const Hf*)zeros);
        }
        if (Filters) Winograd::taps(m);
        else Winograd::tile(m);
#pragma unroll
        for (int i = 0; i < 6; ++i) part[j][i] = m[i];
    }
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        Winograd::V m[6];
#pragma unroll
        for (int j = 0; j < N; ++j) m[j] = part[j][i];
        if (Filters) Winograd::taps(m);
        else Winograd::tile(m);
#pragma unroll
        for (int j = 0; j < 6; ++j) Winograd::put(p.y + Winograd::at(tile, k, total, i, j), m[j]);
    }
}

// The tiles of `winograd_kernel`, y [tiles, 6, T * C, 6] in the order of `Winograd::at`, tiles and channels rounded up to 16; C % 8 == 0.
// g: D, H, W, C, T, O, stride, padding (3), dilation (2), P, Q: of the N * O outputs [P, Q] of a conv of x [N, D, H, W, C] with a filter
// of T x 3 x 3 the `count` rows of tiles from `first` on, all outputs' in a row; an output's T planes give T * C channels. `filters`:
// of its weight x [count, T, 3, 3, C].
extern "C" int fvm_tiles(const void* x, void* y, const int* g, int filters, int first, int count, cudaStream_t st) {
    const int across = filters ? 1 : Winograd::tiles(g[13], g[11]), tiles = count * across, blocks = (tiles + 7) / 8 * ((g[4] * g[3] + 63) / 64);
    if (g[3] % 8 || uintptr_t(x) % 16) return 1;
    if (tiles < 1) return 0;
    const Tiles p{(const Hf*)x, (Hf*)y, g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8], g[9], g[10], g[11],
                  filters ? count : Winograd::tiles(g[12], g[10]), across, first, tiles};
    if (filters) tiles_kernel<true><<<blocks, 128, 0, st>>>(p);
    else tiles_kernel<false><<<blocks, 128, 0, st>>>(p);
    return cudaGetLastError() == cudaSuccess ? 0 : 3;
}
