// `s2m2_kernels.cu` for AMD GPUs: the attention with 384 columns on the matrix instructions of RDNA 3 (`../hip/attention.h`), the
// other kernels as they are. A block (128 threads, 64 queries) has four waves of 16 queries; nothing is copied to shared memory.
#define attn_d384 nvidia_attn_d384
#include "s2m2_kernels.cu"
#undef attn_d384
#include "attention.h"

namespace {
struct Rows384 {
    static constexpr bool BIAS = false;
    Global q, k, v;
    __half* o;
    long long st, ost;
    struct None {
        DEVICE void add(float (&)[8], int, int) const {}
    };
    DEVICE Global query(int i) const { return q + i * st; }
    DEVICE Global key(int i) const { return k + i * st; }
    DEVICE Global value(int i) const { return v + i * st; }
    DEVICE __half* out(int i) const { return o + i * ost; }
    DEVICE None bias(int) const { return {}; }
};
}  // namespace

extern "C" __global__ void __launch_bounds__(128) attn_d384(
        const __half* q, const __half* k, const __half* v, __half* o, long long sn, long long sh, long long sl, long long osn,
        long long osh, long long osl, int H, int L, float scale) {
    const long long b = blockIdx.y, base = b / H * sn + b % H * sh;
    const int q0 = blockIdx.x * 64 + (threadIdx.x >> 5) * 16;
    if (q0 >= L) return;
    attention<384, 1>(Rows384{(Global)q + base, (Global)k + base, (Global)v + base, o + b / H * osn + b % H * osh, sl, osl}, q0, L, L,
                      scale * LOG2E);
}
