// CUDA's <mma.h> for AMD GPUs, as far as the kernels use it: 16 x 16 x 16 products of float16 with float32 or float16 results. Its
// fragments are opaque, so they hold what RDNA 3's instruction takes (`wmma.h`).
#pragma once
#include <type_traits>

#include "wmma.h"

namespace nvcuda {
namespace wmma {

struct matrix_a {};
struct matrix_b {};
struct accumulator {};
struct row_major {};
struct col_major {};
enum layout_t { mem_row_major, mem_col_major };

template <class Use, int M, int N, int K, class T, class Layout = void>
struct fragment {
    static_assert(M == 16 && N == 16 && K == 16, "RDNA 3 has no other tiles");
    Half16 v;
};
template <class T>
struct fragment<accumulator, 16, 16, 16, T, void> { Float8 v; };  // float32 also for float16 sums

template <class T>
DEVICE void fill_fragment(fragment<accumulator, 16, 16, 16, T>& f, T v) {
#pragma unroll
    for (int e = 0; e < 8; ++e) f.v[e] = (float)v;
}
// a lane takes line `lane & 15` in memory: a row of A or a column of B as it is, the others from the transposed tile
template <class Use, class Layout>
DEVICE void load_matrix_sync(fragment<Use, 16, 16, 16, __half, Layout>& f, const __half* p, unsigned ld) {
    typedef _Float16 Line __attribute__((vector_size(32), aligned(2)));
    const Half16 line = *(const Line*)(p + (threadIdx.x & 15) * ld);
    f.v = std::is_same<Use, matrix_a>::value == std::is_same<Layout, row_major>::value ? line : transpose(line);
}
template <class T, class LA, class LB>
DEVICE void mma_sync(fragment<accumulator, 16, 16, 16, T>& d, fragment<matrix_a, 16, 16, 16, __half, LA> const& a,
                     fragment<matrix_b, 16, 16, 16, __half, LB> const& b, fragment<accumulator, 16, 16, 16, T> const& c) {
    d.v = multiply(a.v, b.v, c.v);
}
template <class T>
DEVICE void store_matrix_sync(T* p, fragment<accumulator, 16, 16, 16, T> const& f, unsigned ld, layout_t layout) {
    const int column = threadIdx.x & 15;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int row = 2 * e + (upper() ? 1 : 0);
        p[layout == mem_row_major ? row * ld + column : column * ld + row] = T(f.v[e]);
    }
}

}  // namespace wmma
}  // namespace nvcuda
