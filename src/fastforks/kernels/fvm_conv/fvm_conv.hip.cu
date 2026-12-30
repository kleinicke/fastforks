// `fvm_conv.cu` for AMD GPUs, with the transforms of large 3 x 3 convs (`Winograd` in `hip/fused_conv.h`).
#include "fvm_conv.cu"

struct Tiles {  // see `fvm_tiles`
    const Hf* x;
    Hf* y;
    int H, W, C, wide, ph, pw, dh, dw, down, across, first, tiles;
};

// A tile's 4 channels per thread, 8 tiles and 64 channels per block. `Filters`: x is a weight [tiles, T, 3, 3, C].
template <bool Filters>
__global__ __attribute__((amdgpu_flat_work_group_size(128, 128))) void tiles_kernel(Tiles const p, int total) {
    const int t = threadIdx.x, per = Winograd::up16(p.tiles), at = blockIdx.y * 8 + t / 16, stack = at / per, tile = at - stack * per;
    const int k = blockIdx.x * 64 + t % 16 * 4, tap = k / p.wide, c = k - tap * p.wide;
    if (tile >= p.tiles || k >= total) return;
    constexpr int N = Filters ? 3 : 6;
    const int row = p.first + tile / p.across, image = row / p.down;
    const int h = Winograd::pixel(row - image * p.down, p.dh, 0) - p.ph, v = Winograd::pixel(tile % p.across, p.dw, 0) - p.pw;
    const Hf* from = p.x + (Filters ? ((long long)tile * (total / p.wide) + tap) * 9 : ((long long)(stack + image) * p.H + h) * p.W + v) * p.C + c;
    const long long down = (Filters ? 3ll : (long long)p.dh * p.W) * p.C, right = (Filters ? 1ll : p.dw) * p.C;
    Winograd::V part[6][6];  // [column of the tile][point of its rows]
#pragma unroll
    for (int j = 0; j < N; ++j) {
        Winograd::V m[6];
#pragma unroll
        for (int i = 0; i < N; ++i) {  // zeros after the last channel
            const bool in = c < p.C && (Filters || ((unsigned)(h + i * p.dh) < (unsigned)p.H && (unsigned)(v + j * p.dw) < (unsigned)p.W));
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
        for (int j = 0; j < 6; ++j) Winograd::put(p.y + Winograd::at(at, k, total, i, j), m[j]);
    }
}

// The tiles of `winograd_kernel` in the order of `Winograd::at`, C % 8 == 0. g: planes, H, W, C, T, padding (2), dilation (2), P, Q. Of the
// outputs [P, Q] of a 3 x 3 conv of x [.., H, W, C] the `count` rows of tiles from `first` on, all images' in a row; with `planes` > 1 of
// each of these. `filters`: of its weight x [count, T, 3, 3, C], a tap's channels after the other's.
extern "C" int fvm_tiles(const void* x, void* y, const int* g, int filters, int first, int count, cudaStream_t st) {
    if (g[3] % 8 || uintptr_t(x) % 16) return 1;
    const int across = filters ? 1 : Winograd::tiles(g[10], g[8]), tiles = count * across, wide = Winograd::up16(g[3]), total = filters ? g[4] * wide : wide;
    if (tiles < 1) return 0;
    const Tiles p{(const Hf*)x, (Hf*)y, g[1], g[2], g[3], wide, g[5], g[6], g[7], g[8], filters ? count : Winograd::tiles(g[9], g[7]), across, first, tiles};
    const dim3 blocks((total + 63) / 64, (filters ? 1 : g[0]) * Winograd::up16(tiles) / 8);
    if (filters) tiles_kernel<true><<<blocks, 128, 0, st>>>(p, total);
    else tiles_kernel<false><<<blocks, 128, 0, st>>>(p, total);
    return cudaGetLastError() == cudaSuccess ? 0 : 3;
}
