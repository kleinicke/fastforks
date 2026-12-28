// TAPNext's state for AMD GPUs: the recurrent update on the matrix instructions of RDNA 3 (`../hip/wmma.h`).
#include "state.cu"
#include "wmma.h"

// `recurrent_update`, a wave for 16 tokens (lane & 15) and one head: the products W x^T give a lane every other logit of its token.
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(32, 32))) void recurrent_update_amd(
        const half* y, const float* conv, const half* weight, const float* bias, const float* a_param, const bool* first,
        const float* h, float* next_h, half* output, int rows, int heads) {
    constexpr int TILES = D / 16;
    const int head = blockIdx.y, lane = threadIdx.x & 15, up = upper() ? 8 : 0, row = blockIdx.x * 16 + lane;
    const int64_t at = int64_t(min(row, rows - 1)) * heads * D + head * D;
    const bool initial = !h || (first && *first);
    const Global w = (Global)weight + int64_t(head) * 2 * D * D + lane * D;
    float x[TILES][8], logits[2][TILES][8];  // channels 16 i + up + e
    Half16 token[TILES];
#pragma unroll
    for (int i = 0; i < TILES; ++i) {
        Half8 own;
#pragma unroll
        for (int e = 0; e < 8; ++e) x[i][e] = conv[at + i * 16 + up + e], own[e] = (_Float16)x[i][e];
        token[i] = both(own);
    }
#pragma unroll
    for (int i = 0; i < 2 * TILES; ++i) {  // the input gate, the decay
        Float8 sum = {};
#pragma unroll
        for (int k = 0; k < TILES; ++k) sum = multiply(*(GLOBAL Aligned16*)(w + (i * D + k) * 16), token[k], sum);
        eight(sum, logits[i / TILES][i % TILES]);
    }
    if (row >= rows) return;
#pragma unroll
    for (int i = 0; i < TILES; ++i) {
        const Aligned8 scale = *(GLOBAL Aligned8*)((Global)y + at + i * 16 + up);
        Half8 out;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int c = i * 16 + up + e;
            const float* offset = bias + head * 2 * D + c;
            const float log_a = -8.0f * sigmoid(logits[1][i][e] + offset[D]) * a_param[head * D + c];
            const float gain = initial ? 1.0f : sqrtf(1.0f - expf(2.0f * log_a));
            const float next = (h ? h[at + c] : 0.f) * expf(log_a) + x[i][e] * sigmoid(logits[0][i][e] + offset[0]) * gain;
            next_h[at + c] = next, out[e] = (_Float16)(next * (float)scale[e]);
        }
        *(Aligned8*)(output + at + i * 16 + up) = out;
    }
}
