// `fvm_conv.cu` for AMD GPUs, with the layout change that MIOpen's Winograd convolutions need: they are channels-first.
#include "fvm_conv.cu"

struct Planes {  // see `fvm_to_planes`
    const Hf* x;
    Hf* y;
    int D, C, HW, T, O, stride, pad, first, edge;
};

// 8 pixels of 8 channels per thread, 64 x 64 per block.
__global__ __attribute__((amdgpu_flat_work_group_size(64, 64))) void to_planes_kernel(Planes const p) {
    const int size = p.HW + 2 * p.edge, total = p.T * p.C, high = (size + 63) / 64, wide = (total + 63) / 64, b = blockIdx.x, map = b / (high * wide);
    const int q = b % (high * wide) / wide * 64 + threadIdx.x / 8 * 8, k = b % wide * 64 + threadIdx.x % 8 * 8;
    const int count = min(8, size - q), tap = k / p.C, c = k % p.C, at = p.first + map;
    if (k >= total || count <= 0) return;
    const int plane = at % p.O * p.stride - p.pad + tap;
    Hf* to = p.y + ((long long)map * total + k) * size + q;
    const int pixel = q - p.edge;
    const bool in = unsigned(plane) < unsigned(p.D) & unsigned(pixel) < unsigned(p.HW);
    const Hf* from = p.x + (((long long)(at / p.O) * p.D + (in ? plane : 0)) * p.HW + (in ? pixel : 0)) * p.C + c;
    if (count < 8) {
        for (int i = 0; i < count; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) to[(long long)j * size + i] = in ? from[(long long)i * p.C + j] : Hf(0.f);
        return;
    }
    Square s;
#pragma unroll
    for (int i = 0; i < 8; ++i) s.load(i, from + (long long)i * p.C);
    s.turn();
    if (!in) s = Square{};
#pragma unroll
    for (int j = 0; j < 8; ++j) s.store(j, to + (long long)j * size);
}

// Maps `first` ... `first` + `count` - 1 of the N * O outputs' inputs, channels-first: y [count, T, C, HW] with y[n * O + o, t] =
// x[n, o * stride - pad + t], zeros outside; x [N, D, HW, C] fp16, C % 8 == 0. `edge`: that many
// zeros before and after each of y's maps (a multiple of 8, if any). A 3-D conv is a 2-D one of its T planes' channels.
extern "C" int fvm_to_planes(const void* x, void* y, int D, int C, int HW, int T, int O, int stride, int pad, int first, int count,
                             int edge, cudaStream_t st) {
    if (C % 8 || uintptr_t(x) % 16 || edge % 8) return 1;
    if (count * (long long)HW < 1) return 0;
    const Planes p{(const Hf*)x, (Hf*)y, D, C, HW, T, O, stride, pad, first, edge};
    to_planes_kernel<<<count * ((HW + 2 * edge + 63) / 64) * ((T * C + 63) / 64), 64, 0, st>>>(p);
    return cudaGetLastError() == cudaSuccess ? 0 : 3;
}

struct Tiles {  // see `fvm_tiles`
    const Hf* x;
    Hf* y;
    int D, H, W, C, T, O, stride, pt, ph, pw, down, across, first, tiles;
};

// A tile's 4 channels per thread, 8 tiles and 64 channels per block. `Filters`: x is a weight [tiles, T, 3, 3, C].
template <bool Filters>
__global__ __attribute__((amdgpu_flat_work_group_size(128, 128))) void tiles_kernel(Tiles const p) {
    const int total = p.T * p.C, wide = (total + 63) / 64, t = threadIdx.x, tile = blockIdx.x / wide * 8 + t / 16, k = blockIdx.x % wide * 64 + t % 16 * 4;
    if (tile >= p.tiles || k >= total) return;
    constexpr int N = Filters ? 3 : 6;
    const int tap = k / p.C, c = k - tap * p.C, row = p.first + tile / p.across, image = row / p.down;
    const int h = (row - image * p.down) * 4 - p.ph, v = tile % p.across * 4 - p.pw, plane = image % p.O * p.stride - p.pt + tap;
    const bool some = Filters || (unsigned)plane < (unsigned)p.D;
    const Hf* from = p.x + (Filters ? ((long long)tile * p.T + tap) * 9 : (((long long)(image / p.O) * p.D + plane) * p.H + h) * p.W + v) * p.C + c;
    Winograd4::V part[6][6];  // [column of the tile][point of its rows]
#pragma unroll
    for (int j = 0; j < N; ++j) {
        Winograd4::V m[6];
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const bool in = Filters || (some & (unsigned)(h + i) < (unsigned)p.H & (unsigned)(v + j) < (unsigned)p.W);
            m[i] = Winograd4::load(in ? from + ((long long)i * (Filters ? 3 : p.W) + j) * p.C : (const Hf*)zeros);
        }
        if (Filters) Winograd4::taps(m);
        else Winograd4::tile(m);
#pragma unroll
        for (int i = 0; i < 6; ++i) part[j][i] = m[i];
    }
    Hf* to = p.y + (long long)tile * total + k;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        Winograd4::V m[6];
#pragma unroll
        for (int j = 0; j < N; ++j) m[j] = part[j][i];
        if (Filters) Winograd4::taps(m);
        else Winograd4::tile(m);
#pragma unroll
        for (int j = 0; j < 6; ++j) Winograd4::put(to + (long long)(i * 6 + j) * p.tiles * total, m[j]);
    }
}

// The tiles of `Winograd4` as matrices, y [36, tiles, T * C] fp16, C % 8 == 0. g: D, H, W, C, T, O, stride, padding (3), P, Q: of the N * O
// outputs [P, Q] of a conv of x [N, D, H, W, C] with a filter of T x 3 x 3 the `count` rows of tiles from `first` on, all outputs' in a
// row; an output's T planes give T * C channels. `filters`: of its weight x [count, T, 3, 3, C].
extern "C" int fvm_tiles(const void* x, void* y, const int* g, int filters, int first, int count, cudaStream_t st) {
    const int across = filters ? 1 : (g[11] + 3) / 4, tiles = count * across, blocks = (tiles + 7) / 8 * ((g[4] * g[3] + 63) / 64);
    if (g[3] % 8 || uintptr_t(x) % 16) return 1;
    if (tiles < 1) return 0;
    const Tiles p{(const Hf*)x, (Hf*)y, g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8], g[9], filters ? count : (g[10] + 3) / 4, across, first, tiles};
    if (filters) tiles_kernel<true><<<blocks, 128, 0, st>>>(p);
    else tiles_kernel<false><<<blocks, 128, 0, st>>>(p);
    return cudaGetLastError() == cudaSuccess ? 0 : 3;
}
