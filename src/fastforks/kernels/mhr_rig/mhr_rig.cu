#include <stdint.h>

// MHR rig for SAM 3D Body: the skeleton composed down the tree in float64 (as the CPU reference does), and linear
// blend skinning as a gather over each vertex's joints. States are `[tx ty tz | qx qy qz qw | s]`.

__device__ __forceinline__ void quat_mul(const double* a, const double* b, double* o) {
    o[0] = a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1];
    o[1] = a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0];
    o[2] = a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3];
    o[3] = a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2];
}

template <typename T>
__device__ __forceinline__ void rotate(const T* q, const T* v, T* o) {  // v + 2 (q.xyz x v * w + q.xyz x (q.xyz x v))
    const T av0 = q[1] * v[2] - q[2] * v[1], av1 = q[2] * v[0] - q[0] * v[2], av2 = q[0] * v[1] - q[1] * v[0];
    const T aa0 = q[1] * av2 - q[2] * av1, aa1 = q[2] * av0 - q[0] * av2, aa2 = q[0] * av1 - q[1] * av0;
    o[0] = v[0] + 2 * (av0 * q[3] + aa0);
    o[1] = v[1] + 2 * (av1 * q[3] + aa1);
    o[2] = v[2] + 2 * (av2 * q[3] + aa2);
}

template <typename T>
__device__ __forceinline__ void unit(const T* q, T* o) {  // F.normalize
    T n = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    n = n > T(1e-12) ? n : T(1e-12);
    for (int i = 0; i < 4; i++) o[i] = q[i] / n;
}

// One block per batch element, one thread per joint (strided). Local states in parallel, then the tree one depth at
// a time (`depth` 0: roots), then the skin matrices. `skin_m` `[B, J, 12]`: row-major 3 x 4 of `state * inverse_bind`
// (rotation * scale | translation), in fp32 as `_compose`.
#define MAX_JOINTS 160
extern "C" __global__ void skeleton(const float* joints, const double* offsets, const double* prerot,
                                    const int* depth, const int* parent, const float* ibp, float* state,
                                    float* skin_m, int J, int max_depth) {
    __shared__ double st[MAX_JOINTS * 8];
    const int b = blockIdx.x;
    const float* p = joints + (int64_t)b * J * 7;
    for (int j = threadIdx.x; j < J; j += blockDim.x) {
        const double ang[3] = {(double)p[j * 7 + 3] * 0.5, (double)p[j * 7 + 4] * 0.5, (double)p[j * 7 + 5] * 0.5};
        const double cr = cos(ang[0]), cp = cos(ang[1]), cy = cos(ang[2]);
        const double sr = sin(ang[0]), sp = sin(ang[1]), sy = sin(ang[2]);
        const double e[4] = {sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
                             cr * cp * cy + sr * sp * sy};
        for (int i = 0; i < 3; i++) st[j * 8 + i] = (double)p[j * 7 + i] + offsets[j * 3 + i];
        quat_mul(prerot + j * 4, e, st + j * 8 + 3);
        st[j * 8 + 7] = exp((double)p[j * 7 + 6] * 0.6931471805599453);
    }
    __syncthreads();
    for (int d = 1; d <= max_depth; d++) {
        for (int j = threadIdx.x; j < J; j += blockDim.x) {
            if (depth[j] != d) continue;
            const double* a = st + parent[j] * 8;
            double* l = st + j * 8;
            double qa[4], qb[4], rv[3], q[4];
            unit(a + 3, qa);
            unit(l + 3, qb);
            rotate(qa, l, rv);
            quat_mul(qa, qb, q);
            const double sc = a[7] * l[7];
            for (int i = 0; i < 3; i++) l[i] = a[i] + a[7] * rv[i];
            for (int i = 0; i < 4; i++) l[3 + i] = q[i];
            l[7] = sc;
        }
        __syncthreads();
    }
    for (int j = threadIdx.x; j < J; j += blockDim.x) {
        float s[8];
        for (int i = 0; i < 8; i++) {
            s[i] = (float)st[j * 8 + i];
            state[((int64_t)b * J + j) * 8 + i] = s[i];
        }
        const float* c = ibp + j * 8;
        float qa[4], qb[4], q[4], qn[4], t[3], col[3], r[3];
        unit(s + 3, qa);
        unit(c + 3, qb);
        rotate(qa, c, r);
        for (int i = 0; i < 3; i++) t[i] = s[i] + s[7] * r[i];
        const float x1 = qa[0], y1 = qa[1], z1 = qa[2], w1 = qa[3], x2 = qb[0], y2 = qb[1], z2 = qb[2], w2 = qb[3];
        q[0] = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2;
        q[1] = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2;
        q[2] = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2;
        q[3] = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2;
        unit(q, qn);
        const float sc = s[7] * c[7];
        float* m = skin_m + ((int64_t)b * J + j) * 12;
        for (int k = 0; k < 3; k++) {
            const float e3[3] = {k == 0 ? sc : 0.f, k == 1 ? sc : 0.f, k == 2 ? sc : 0.f};
            rotate(qn, e3, col);
            for (int i = 0; i < 3; i++) m[i * 4 + k] = col[i];
        }
        for (int i = 0; i < 3; i++) m[i * 4 + 3] = t[i];
    }
}

// One thread per (batch, vertex): sum of weight * (M p) over the vertex's joints (CSR by vertex).
extern "C" __global__ void skin(const float* rest, const float* skin_m, const int* offs, const int* joint,
                                const float* weight, float* out, int V, int J, int total) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const int b = i / V, v = i - b * V;
        const float* pt = rest + (int64_t)i * 3;
        const float x = pt[0], y = pt[1], z = pt[2];
        float a0 = 0.f, a1 = 0.f, a2 = 0.f;
        for (int e = offs[v]; e < offs[v + 1]; e++) {
            const float* m = skin_m + ((int64_t)b * J + joint[e]) * 12;
            const float w = weight[e];
            a0 += w * (m[0] * x + m[1] * y + m[2] * z + m[3]);
            a1 += w * (m[4] * x + m[5] * y + m[6] * z + m[7]);
            a2 += w * (m[8] * x + m[9] * y + m[10] * z + m[11]);
        }
        out[(int64_t)i * 3] = a0;
        out[(int64_t)i * 3 + 1] = a1;
        out[(int64_t)i * 3 + 2] = a2;
    }
}
