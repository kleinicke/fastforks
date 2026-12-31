// `fvm_conv.cu` for AMD GPUs, with the transforms of large 3 x 3 convs (`Winograd` in `hip/fused_conv.h`).
#include "fvm_conv.cu"

enum TilesOf { IMAGES, FILTERS, VOLUMES };
struct Tiles {  // see `fvm_tiles`
    const Hf* x;
    Hf* y;
    int H, W, C, wide, ph, pw, dh, dw, down, across, first, tiles;
    Volume from;  // VOLUMES: what is read instead of x, `planes` of each image from plane `start` on
    int start, planes;
};

// Where a position of a tile is in a source of a volume: its voxel is the sum of a row's part and a column's part.
struct Source {
    const Hf* x;
    const float2* scale;
    float slope;
    int C, up[3], H, W, z;
    long long plane;
    DEVICE Source(Volume const& v, int c, int H, int W, int image, int z) : H(H), W(W), z(z) {
        const int s = c >= v.C[0], own = c - s * v.C[0];
        C = v.C[s], x = v.x[s] + own, slope = v.slope[s], scale = v.scale[s] ? v.scale[s] + (long long)image * C + own : nullptr;
#pragma unroll
        for (int i = 0; i < 3; ++i) up[i] = s ? 0 : v.up[i];
        plane = ((long long)image * v.D[s] + z) >> up[0];
    }
    DEVICE long long row(int y) const {
        const int cell = (z & ((1 << up[0]) - 1)) << up[1] | (y & ((1 << up[1]) - 1));
        return (((plane * (H >> up[1]) + (y >> up[1])) * (W >> up[2]) << (up[0] + up[1] + up[2])) + (cell << up[2])) * C;
    }
    DEVICE long long column(int x) const { return (((long long)(x >> up[2]) << (up[0] + up[1] + up[2])) + (x & ((1 << up[2]) - 1))) * C; }
};

// A tile's 4 channels per thread, 8 tiles and 64 channels per block. FILTERS: x is a weight [tiles, T, 3, 3, C].
template <TilesOf Of>
__global__ __attribute__((amdgpu_flat_work_group_size(128, 128))) void tiles_kernel(Tiles const p, int total) {
    const int t = threadIdx.x, per = Winograd::up16(p.tiles), at = BLOCK_Y((total + 63) / 64) * 8 + t / 16, stack = at / per, tile = at - stack * per;
    const int k = BLOCK_X((total + 63) / 64) * 64 + t % 16 * 4, tap = k / p.wide, c = k - tap * p.wide;
    if (tile >= p.tiles || k >= total) return;
    constexpr int N = Of == FILTERS ? 3 : 6;
    const int row = p.first + tile / p.across, image = row / p.down;
    const int h = Winograd::pixel(row - image * p.down, p.dh, 0) - p.ph, v = Winograd::pixel(tile % p.across, p.dw, 0) - p.pw;
    const Hf* from = p.x + (Of == FILTERS ? ((long long)tile * (total / p.wide) + tap) * 9 : ((long long)(stack + image) * p.H + h) * p.W + v) * p.C + c;
    long long down[N], right[N];
    Winograd::V scale[2] = {1.f, 0.f};
    float slope = 1.f;
#pragma unroll
    for (int i = 0; i < N; ++i) down[i] = i * (Of == FILTERS ? 3ll : (long long)p.dh * p.W) * p.C, right[i] = i * (Of == FILTERS ? 1ll : p.dw) * p.C;
    if (Of == VOLUMES) {
        const int n = stack / p.planes;
        const Source s(p.from, c, p.H, p.W, n, p.start + stack - n * p.planes);
        from = s.x, slope = s.slope;
#pragma unroll
        for (int i = 0; i < N; ++i) down[i] = s.row(h + i), right[i] = s.column(v + i);
        if (s.scale && c < p.C) {
            const float4* a = (const float4*)s.scale;
            const float4 b = a[0], d = a[1];
            scale[0] = Winograd::V{b.x, b.z, d.x, d.z}, scale[1] = Winograd::V{b.y, b.w, d.y, d.w};
        }
    }
    Winograd::V part[6][6];  // [column of the tile][point of its rows]
#pragma unroll
    for (int j = 0; j < N; ++j) {
        Winograd::V m[6];
#pragma unroll
        for (int i = 0; i < N; ++i) {  // zeros after the last channel
            const bool in = c < p.C && (Of == FILTERS || ((unsigned)(h + i * p.dh) < (unsigned)p.H && (unsigned)(v + j * p.dw) < (unsigned)p.W));
            m[i] = Winograd::load(in ? from + down[i] + right[j] : (const Hf*)zeros);
            if (Of == VOLUMES) {
                const Winograd::V y = m[i] * scale[0] + scale[1], z = y * slope;
#pragma unroll
                for (int l = 0; l < 4; ++l) m[i][l] = in ? fmaxf(y[l], z[l]) : 0.f;
            }
        }
        if (Of == FILTERS) Winograd::taps(m);
        else Winograd::tile(m);
#pragma unroll
        for (int i = 0; i < 6; ++i) part[j][i] = m[i];
    }
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        Winograd::V m[6];
#pragma unroll
        for (int j = 0; j < N; ++j) m[j] = part[j][i];
        if (Of == FILTERS) Winograd::taps(m);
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
    const dim3 blocks = GRID((total + 63) / 64, (filters ? 1 : g[0]) * Winograd::up16(tiles) / 8);
    if (filters) tiles_kernel<FILTERS><<<blocks, 128, 0, st>>>(p, total);
    else tiles_kernel<IMAGES><<<blocks, 128, 0, st>>>(p, total);
    return cudaGetLastError() == cudaSuccess ? 0 : 3;
}

// `BrickConv` by tiles: the `count` rows of tiles from `first` on of all output planes, with `taps`, the weight's `fvm_tiles`. They go through
// `tiles`: of each image the planes `start` ... `start + planes - 1`, all that the outputs read. `run`: of the moments, the first of these rows.
extern "C" int fvm_volume_conv(const void* args, void* tiles, const void* taps, int start, int planes, int first, int count, int run, cudaStream_t st) {
    BrickConv const& a = *(const BrickConv*)args;
    const uintptr_t at = uintptr_t(a.x.x[0]) | uintptr_t(a.x.x[1]) | uintptr_t(a.bias) | uintptr_t(a.scale) | uintptr_t(a.shift) | uintptr_t(a.res) | uintptr_t(a.y);
    if (a.x.C[0] % 8 || a.x.C[1] % 8 || a.K % 8 || at % 16 || (a.after && !a.res) || (a.moments && (a.act || a.res || a.bias))) return 1;
    const int across = Winograd::tiles(a.W, 1), wide = Winograd::up16(a.C);
    if (count * across * a.N * a.O < 1) return 0;
    const Tiles t{nullptr, (Hf*)tiles, a.H, a.W, a.C, wide, 1, 1, 1, 1, Winograd::tiles(a.H, 1), across, first, count * across, a.x, start, planes};
    tiles_kernel<VOLUMES><<<GRID((wide + 63) / 64, a.N * planes * Winograd::up16(t.tiles) / 8), 128, 0, st>>>(t, wide);
    Conv p = conv2d(tiles, taps, a.N, a.H, a.W, (first << 12 | count) << 3, a.K, 3, 3, 1, 1, 1, 1, a.bias, a.scale, a.shift);
    p.D = planes, p.T = 3, p.pt = 1 + start - a.first, p.O = a.O;
    const EpiArgs e{a.res, a.y, a.act, a.after ? AFTER : 0, a.K};
    return a.moments ? winograd<MOMENTS>(p, e, a.C, {a.moments, a.runs, run}, st) : winograd<PLANES>(p, e, a.C, {}, st);
}
