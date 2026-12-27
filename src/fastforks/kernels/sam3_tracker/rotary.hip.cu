// `rotary.cu` for AMD GPUs: the memory attention of its `attention.h` on the matrix instructions of RDNA 3
// (`../hip/attention.h`), the rotation as it is. A block (128 threads, 64 queries) has four waves of 16 queries.
#define attend64 nvidia_attend64
#define attend256 nvidia_attend256
#define ex2 nvidia_ex2  // `hip/attention.h` has one too
#include "rotary.cu"
#undef attend64
#undef attend256
#undef ex2
#include "hip/attention.h"

namespace {
struct MemoryRows {
    static constexpr bool BIAS = false;
    Global q, k, v;
    __half* o;
    int64_t vn;
    int dv;
    struct None {
        DEVICE void add(float (&)[8], int, int) const {}
    };
    DEVICE Global query(int i) const { return q + i * 256ll; }
    DEVICE Global key(int i) const { return k + i * 256ll; }
    DEVICE Global value(int i) const { return v + i * vn; }
    DEVICE __half* out(int i) const { return o + int64_t(i) * dv; }
    DEVICE None bias(int) const { return {}; }
};
}  // namespace

#define ATTEND_AMD(DV, KT)                                                                                                       \
    extern "C" __global__ void __launch_bounds__(128) attend##DV(const __half* q, const __half* k, const __half* v, __half* o,   \
                                                                 int64_t qb, int64_t vb, int64_t vn, int nq, int nk) {           \
        const int64_t b = blockIdx.y;                                                                                            \
        const int q0 = blockIdx.x * 64 + (threadIdx.x >> 5) * 16;                                                                \
        if (q0 >= nq) return;                                                                                                    \
        const MemoryRows rows{(Global)q + b * qb, (Global)k + b * nk * 256, (Global)v + b * vb, o + b * nq * DV, vn, DV};        \
        attention<256, 1, MemoryRows, KT, DV>(rows, q0, nq, nk, LOG2E / 16.f);                                                   \
    }
ATTEND_AMD(64, 2)
ATTEND_AMD(256, 1)
