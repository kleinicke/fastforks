#include <cuda_fp16.h>
#include <stdint.h>

// CoTracker3's 8 x 8 border-clamped feature windows (`cotracker_corr.gather`, same output), 8 channels (16 bytes)
// per thread.
extern "C" __global__ void gather8(const half* feature, const int64_t* frames, const float* coords, half* out,
        float* fraction, int t, int h, int w, int channels, int64_t count) {
    const int c8 = channels / 8;
    for (int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x; i < count; i += int64_t(gridDim.x) * blockDim.x) {
        const int c = int(i % c8);
        const int64_t p = i / c8;
        const int y = int(p % 8), x = int((p / 8) % 8);
        const int64_t k = p / 64;
        const float cx = coords[2 * k], cy = coords[2 * k + 1];
        const float x0 = floorf(cx), y0 = floorf(cy);
        if (!(x || y || c)) {
            fraction[2 * k] = cx - x0;
            fraction[2 * k + 1] = cy - y0;
        }
        const int sx = int(fminf(fmaxf(x0 + x - 3, 0.f), float(w - 1)));
        const int sy = int(fminf(fmaxf(y0 + y - 3, 0.f), float(h - 1)));
        int64_t f = frames[k];
        f = f < 0 ? f + t : f;
        const uint4* src = reinterpret_cast<const uint4*>(feature + ((f * h + sy) * w + sx) * channels) + c;
        reinterpret_cast<uint4*>(out)[i] = __ldg(src);
    }
}
