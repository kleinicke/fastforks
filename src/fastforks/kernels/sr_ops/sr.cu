#include <cuda_fp16.h>
#include <stdint.h>

// A contiguous NHWC tensor or a channel slice of a larger packed NHWC buffer.
extern "C" __global__ void bias_activation(half* x, const half* bias, const half* prelu,
        int channels, int pitch, int64_t count) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += int64_t(gridDim.x) * blockDim.x) {
        int c = i % channels;
        int64_t address = (i / channels) * pitch + c;
        half value = __hadd_rn(x[address], bias[c]);
        if (float(value) < 0)
            value = prelu ? __hmul_rn(value, prelu[c]) : __float2half_rn(float(value) * .2f);
        x[address] = value;
    }
}

// bias_activation with eight channels per thread (channels % 8 == 0, pitch % 8 == 0, 16-byte aligned); the
// per-element arithmetic is that of bias_activation. `count` is the number of 8-channel packs.
extern "C" __global__ void bias_activation8(half* x, const half* bias, const half* prelu,
        int channels, int pitch, int64_t count) {
    const int packs = channels / 8;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += int64_t(gridDim.x) * blockDim.x) {
        const int pack = i % packs;
        uint4* address = reinterpret_cast<uint4*>(x + (i / packs) * pitch + pack * 8);
        uint4 xv = *address;
        uint4 bv = reinterpret_cast<const uint4*>(bias)[pack];
        uint4 pv = prelu ? reinterpret_cast<const uint4*>(prelu)[pack] : bv;
        half* values = reinterpret_cast<half*>(&xv);
        const half* biases = reinterpret_cast<const half*>(&bv);
        const half* slopes = reinterpret_cast<const half*>(&pv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            half value = __hadd_rn(values[j], biases[j]);
            if (float(value) < 0)
                value = prelu ? __hmul_rn(value, slopes[j]) : __float2half_rn(float(value) * .2f);
            values[j] = value;
        }
        *address = xv;
    }
}

// `bias_activation8` reading a contiguous NHWC map `src` and writing the channel slice of a packed buffer
// (`dst`, row pitch `pitch`): the bias add and LeakyReLU of a conv written to a temporary.
extern "C" __global__ void bias_activation_store8(const half* src, half* dst, const half* bias,
        int channels, int pitch, int64_t count) {
    const int packs = channels / 8;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += int64_t(gridDim.x) * blockDim.x) {
        const int pack = i % packs;
        uint4 xv = reinterpret_cast<const uint4*>(src)[i];
        uint4 bv = reinterpret_cast<const uint4*>(bias)[pack];
        half* values = reinterpret_cast<half*>(&xv);
        const half* biases = reinterpret_cast<const half*>(&bv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            half value = __hadd_rn(values[j], biases[j]);
            if (float(value) < 0)
                value = __float2half_rn(float(value) * .2f);
            values[j] = value;
        }
        *reinterpret_cast<uint4*>(dst + (i / packs) * pitch + pack * 8) = xv;
    }
}

extern "C" __global__ void scaled_residual(half* branch, const half* skip, int64_t n) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x)
        branch[i] = __hadd_rn(__float2half_rn(float(branch[i]) * .2f), skip[i]);
}

extern "C" __global__ void span_gate(half* branch, const half* skip, int64_t n) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x) {
        half val = branch[i];
        half gate = __hsub_rn(__float2half_rn(1.f / (1.f + expf(-float(val)))), __float2half_rn(.5f));
        branch[i] = __hmul_rn(__hadd_rn(val, skip[i]), gate);
    }
}

// PixelShuffle plus a nearest-upsampled residual, both NHWC, one final RGB write.
extern "C" __global__ void shuffle_residual(const half* low, const half* skip, half* out,
        int h, int w, int c, int scale, int64_t n) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x) {
        int chan = i % c;
        int64_t pos = i / c;
        int x = pos % (w * scale), y = (pos / (w * scale)) % (h * scale);
        int64_t image = pos / (int64_t(w) * h * scale * scale);
        int64_t base = (image * h + y / scale) * w + x / scale;
        int subpixel = (y % scale) * scale + x % scale;
        out[i] = __hadd_rn(low[(base * c + chan) * scale * scale + subpixel], skip[base * c + chan]);
    }
}

// The stride-2 4x4 padding-1 transposed conv from one 2x2 conv (padding 1, 4k output channels, parity-major):
// y[n, 2i+a, 2j+b, o] = act(z[n, i+a, j+b, (2a+b)k + o] + bias[o]), z NHWC [n, h+1, w+1, 4k], y NHWC [n, 2h, 2w, k];
// eight channels per thread (k % 8 == 0, 16-byte aligned). act: 0 none, 1 per-channel PReLU, 2 LeakyReLU 0.2; bias
// may be null. The per-element arithmetic is that of bias_activation.
extern "C" __global__ void deconv_gather8(const half* z, half* y, const half* bias, const half* prelu, int act,
        int h, int w, int k, int64_t count) {
    const int packs = k / 8;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += int64_t(gridDim.x) * blockDim.x) {
        const int pack = i % packs;
        const int64_t pix = i / packs;
        const int x = pix % (2 * w);
        const int64_t rows = pix / (2 * w);
        const int r = rows % (2 * h);
        const int64_t image = rows / (2 * h);
        const int a = r & 1, b = x & 1;
        const int64_t src = ((image * (h + 1) + (r >> 1) + a) * (w + 1) + (x >> 1) + b) * 4 * k + (2 * a + b) * k;
        uint4 xv = *reinterpret_cast<const uint4*>(z + src + pack * 8);
        if (bias || act) {
            uint4 bv = bias ? reinterpret_cast<const uint4*>(bias)[pack] : xv;
            uint4 pv = act == 1 ? reinterpret_cast<const uint4*>(prelu)[pack] : bv;
            half* values = reinterpret_cast<half*>(&xv);
            const half* biases = reinterpret_cast<const half*>(&bv);
            const half* slopes = reinterpret_cast<const half*>(&pv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                half value = bias ? __hadd_rn(values[j], biases[j]) : values[j];
                if (act && float(value) < 0)
                    value = act == 1 ? __hmul_rn(value, slopes[j]) : __float2half_rn(float(value) * .2f);
                values[j] = value;
            }
        }
        reinterpret_cast<uint4*>(y)[i] = xv;
    }
}
