// A pinhole camera (fx, fy, cx, cy) from one float32 ray per pixel (FastForks): AnyCalib's linear fit and Gauss-Newton
// steps (net/pinhole.py, net/manifolds.py, net/gauss_newton.py). `pinhole_sums` adds up the normal equations of 1024
// pixels a block, `pinhole_step` adds up the blocks, solves for the four parameters and updates them.
#include <cuda_fp16.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

constexpr int THREADS = 256, PIXELS = 1024;  // of a block
constexpr int ITEMS = 16;                    // J^T J (10), J^T r (4), |r|^2, valid pixels

struct Row {
    float a[4];
};

// Two rows of the linear system: X/Z = u / fx - cx / fx, with u scaled to [0, 1].
__device__ bool linear_rows(const float3 y, float u, float v, float inv_u, float inv_v, Row (&jac)[2], float (&res)[2]) {
    const float z = fmaxf(y.z, FLT_EPSILON);
    jac[0] = {{u * inv_u, 0.f, -1.f, 0.f}}, jac[1] = {{0.f, v * inv_v, 0.f, -1.f}};
    res[0] = y.x / z, res[1] = y.y / z;
    return sqrtf(y.x * y.x + y.y * y.y) < y.z * 11.430052f;  // tan(85 deg): inside a field of view of 170 deg
}

// The ray y in the tangent plane of the camera's ray x (its logarithm map), negated, and d Log_x(y) / d parameters.
__device__ bool gauss_newton_rows(const float3 y, float u, float v, const float* cam, Row (&jac)[2], float (&res)[2]) {
    const float mx = (u - cam[2]) / cam[0], my = (v - cam[3]) / cam[1];
    const float x2 = 1.f / sqrtf(mx * mx + my * my + 1.f), x0 = mx * x2, x1 = my * x2;
    const float r = sqrtf(x0 * x0 + x2 * x2), inv_r = 1.f / fmaxf(r, FLT_EPSILON);
    // the basis (x2, 0, -x0) / r and (-x0 x1, r^2, -x1 x2) / r; s, t: y's parts along and across (x0, x2)
    const float s = x0 * y.x + x2 * y.z, t = x0 * y.z - x2 * y.x;
    const float e0 = -t * inv_r, e1 = r * y.y - x1 * s * inv_r;

    const float dx = x0 - y.x, dy = x1 - y.y, dz = x2 - y.z;
    const float cosine = x0 * y.x + x1 * y.y + x2 * y.z;
    float scale = 1.f, bend = 1.f / 3.f;  // theta / sin(theta) and its derivative's factor, for parallel rays
    if (cosine < 1.f - 1e-4f) {
        const float theta = 2.f * asinf(fminf(0.5f * sqrtf(dx * dx + dy * dy + dz * dz), 1.f - FLT_EPSILON));
        const float cosec2 = 1.f / (1.f - cosine * cosine);
        scale = theta * sqrtf(cosec2);
        bend = cosec2 * (1.f - cosine * scale);
        res[0] = -e0 * theta / sinf(theta), res[1] = -e1 * theta / sinf(theta);
    } else {
        res[0] = -e0, res[1] = -e1;
    }
    const float k = scale * inv_r * inv_r * inv_r, rr = r * r;
    const float d[2][3] = {
        {bend * e0 * dx - x2 * s * k, bend * e0 * dy, bend * e0 * dz + x0 * s * k},
        {bend * e1 * dx + (x0 * y.y * rr + x1 * x2 * t) * k, bend * e1 * dy - s * scale * inv_r,
         bend * e1 * dz + (x2 * y.y * rr - x0 * x1 * t) * k}};
    for (int i = 0; i < 2; ++i) {  // x = m / |m|, m = ((u - cx) / fx, (v - cy) / fy, 1)
        const float along = d[i][0] * x0 + d[i][1] * x1 + d[i][2] * x2;
        const float gx = -x2 * (d[i][0] - along * x0) / cam[0], gy = -x2 * (d[i][1] - along * x1) / cam[1];
        jac[i] = {{gx * mx, gy * my, gx, gy}};
    }
    return r * rr > FLT_EPSILON;  // no basis at the poles
}

// rays [B, h w, 3], cam [B, 9] (`pinhole_step`'s; null: the linear fit) -> sums [B, blocks, ITEMS]
extern "C" __global__ void pinhole_sums(const float3* __restrict__ rays, const float* __restrict__ cam,
                                        float* __restrict__ sums, int h, int w) {
    __shared__ float warps[THREADS / 32][ITEMS];
    const int tid = threadIdx.x, warp = tid >> 5, n = h * w;
    rays += int64_t(blockIdx.y) * n;
    float sum[ITEMS] = {};
    for (int p = blockIdx.x * PIXELS + tid; p < min(n, int(blockIdx.x + 1) * PIXELS); p += THREADS) {
        const float u = p % w + 0.5f, v = p / w + 0.5f;
        Row jac[2];
        float res[2];
        if (cam ? !gauss_newton_rows(rays[p], u, v, cam + blockIdx.y * 9, jac, res)
                : !linear_rows(rays[p], u, v, 1.f / (w - 0.5f), 1.f / (h - 0.5f), jac, res))
            continue;
        int item = 0;
        for (int i = 0; i < 4; ++i)
            for (int j = i; j < 4; ++j) sum[item++] += jac[0].a[i] * jac[0].a[j] + jac[1].a[i] * jac[1].a[j];
        for (int i = 0; i < 4; ++i) sum[item++] += jac[0].a[i] * res[0] + jac[1].a[i] * res[1];
        sum[item++] += res[0] * res[0] + res[1] * res[1];
        sum[item] += 1.f;
    }
    for (int i = 0; i < ITEMS; ++i) {
        for (int bit = 1; bit < 32; bit *= 2) sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], bit);
        if ((tid & 31) == 0) warps[warp][i] = sum[i];
    }
    __syncthreads();
    if (tid < ITEMS) {
        float total = 0.f;
        for (int i = 0; i < THREADS / 32; ++i) total += warps[i][tid];
        sums[(int64_t(blockIdx.y) * gridDim.x + blockIdx.x) * ITEMS + tid] = total;
    }
}

// Gauss-Jordan with partial pivoting; false: singular
__device__ bool solve(double (&a)[4][5]) {
    for (int k = 0; k < 4; ++k) {
        int pivot = k;
        for (int i = k + 1; i < 4; ++i)
            if (fabs(a[i][k]) > fabs(a[pivot][k])) pivot = i;
        const double p = a[pivot][k];
        if (p == 0.) return false;
        for (int j = k; j < 5; ++j) {
            const double t = a[pivot][j] / p;
            if (pivot != k) a[pivot][j] = a[k][j];
            a[k][j] = t;
        }
        for (int i = 0; i < 4; ++i)
            if (i != k)
                for (int j = 4; j >= k; --j) a[i][j] -= a[i][k] * a[k][j];
    }
    return true;
}

// cam [B, 9]: the parameters, the linear fit, its cost. `step` -1: the linear fit; `last`: keep the cheaper fit.
extern "C" __global__ void pinhole_step(const float* __restrict__ sums, float* __restrict__ cam, int blocks, int h,
                                        int w, int step, int last) {
    __shared__ double total[ITEMS];
    const int item = threadIdx.x;
    sums += int64_t(blockIdx.x) * blocks * ITEMS + item;
    cam += int64_t(blockIdx.x) * 9;
    double t = 0.;
    for (int i = 0; i < blocks; ++i) t += sums[int64_t(i) * ITEMS];
    total[item] = t;
    __syncthreads();
    if (item) return;
    double a[4][5];
    for (int i = 0, k = 0; i < 4; ++i) {
        for (int j = i; j < 4; ++j) a[i][j] = a[j][i] = total[k++];
        a[i][4] = total[10 + i];
    }
    const float cost = float(total[14] / total[15]);
    if (step == 0) cam[8] = cost;
    if (step == last) {
        if (cost > cam[8])
            for (int i = 0; i < 4; ++i) cam[i] = cam[4 + i];
        return;
    }
    const bool ok = solve(a);
    if (step >= 0) {
        for (int i = 0; i < 4; ++i)
            if (ok && isfinite(a[i][4])) cam[i] += float(a[i][4]);
        return;
    }
    for (int i = 0; i < 4; ++i)
        if (!isfinite(a[i][4])) a[i][4] = 1.;
    float fit[4];
    bool finite = ok;
    for (int i = 0; i < 2; ++i) {
        const double f = ((i ? h : w) - 0.5) / a[i][4];
        fit[i] = float(f), fit[2 + i] = float(a[2 + i][4] * f);
        finite = finite && isfinite(fit[i]) && isfinite(fit[2 + i]);
    }
    for (int i = 0; i < 4; ++i) cam[i] = cam[4 + i] = finite ? fit[i] : NAN;
}

// GeoCalib's Levenberg-Marquardt fit (net/lm_optimizer.py, net/perspective_fields.py): focal length and gravity from the
// up vector and the latitude of every pixel. The same two launches a step: sums over the pixels, then the update.
constexpr int TERMS = 10;       // J^T J (6), J^T r (3), cost
constexpr float HUBER = 1e-2f;  // the loss is linear from here

struct Perspective {
    float fx, fy, g[3];    // focal lengths, gravity
    float tangent[3][2];   // d gravity / d its two parameters
    float damping, cost;
    double delta[3];       // this step's, before the images' failures are known
    int done;
};
static_assert(sizeof(Perspective) == 22 * sizeof(float));

// The tangent plane's reflection of the pole onto g: I - beta v v^T
__device__ float householder(const float* g, float (&v)[3]) {
    float sigma = g[0] * g[0] + g[1] * g[1];
    const float norm = sqrtf(sigma + g[2] * g[2]);
    if (sigma < 1e-7f) sigma += 1e-7f;
    const float pivot = g[2] < 0.f ? g[2] - norm : -sigma / (g[2] + norm);
    v[0] = g[0] / pivot, v[1] = g[1] / pivot, v[2] = 1.f;
    return 2.f * pivot * pivot / (sigma + pivot * pivot);
}

__device__ void set_tangent(Perspective& s) {
    float v[3];
    const float beta = householder(s.g, v);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 2; ++j) s.tangent[i][j] = float(i == j) - beta * v[i] * v[j];
}

// Huber loss of the squared residual e, and its derivative
__device__ float huber(float e, float& slope) {
    const float x = e / (HUBER * HUBER), root = sqrtf(x + 1e-8f);
    slope = x <= 1.f ? 1.f : 1.f / root;
    return (x <= 1.f ? x : 2.f * root - 1.f) * (HUBER * HUBER);
}

// up [B, h, w, 2], latitude and the confidences [B, h, w] -> sums [B, blocks, TERMS]
extern "C" __global__ void perspective_sums(const __half2* __restrict__ up, const __half* __restrict__ latitude,
                                            const __half* __restrict__ up_conf, const __half* __restrict__ lat_conf,
                                            const Perspective* __restrict__ states, float* __restrict__ sums, int h, int w) {
    __shared__ float warps[THREADS / 32][TERMS];
    const Perspective& s = states[blockIdx.y];
    if (s.done) return;
    const int tid = threadIdx.x, warp = tid >> 5, n = h * w;
    const int64_t image = int64_t(blockIdx.y) * n;
    up += image, latitude += image, up_conf += image, lat_conf += image;
    const float inv_x = 1.f / s.fx, inv_y = 1.f / s.fy, c = s.g[2];
    float sum[TERMS] = {};
    for (int p = blockIdx.x * PIXELS + tid; p < min(n, int(blockIdx.x + 1) * PIXELS); p += THREADS) {
        const float u = (p % w - 0.5f * w) * inv_x, v = (p / w - 0.5f * h) * inv_y, rr = u * u + v * v;
        // the up vector q / |q|, q = (g_x, g_y) - g_z (u, v)
        const float q0 = s.g[0] - c * u, q1 = s.g[1] - c * v, length = sqrtf(q0 * q0 + q1 * q1);
        const float inv = 1.f / (length > 0.f ? length : 1e-6f), e0 = q0 * inv, e1 = q1 * inv;
        // the latitude's sine: the ray (u, v, 1) / |.| times g
        const float ray = 1.f / sqrtf(rr + 1.f), along = s.g[0] * u + s.g[1] * v, sine = (along + c) * ray;
        const float2 seen = __half22float2(up[p]);
        const float r[3] = {seen.x - e0, seen.y - e1,
                            sinf(__half2float(latitude[p])) - fmaxf(-1.f + 1e-6f, fminf(sine, 1.f - 1e-6f))};
        float jac[3][3];
        for (int j = 0; j < 3; ++j) {  // the two gravity parameters, log focal length
            const float a = j < 2 ? s.tangent[0][j] - u * s.tangent[2][j] : c * u;
            const float b = j < 2 ? s.tangent[1][j] - v * s.tangent[2][j] : c * v;
            const float across = (a * e1 - b * e0) * inv;
            jac[0][j] = across * e1, jac[1][j] = -across * e0;
            jac[2][j] = (j < 2 ? u * s.tangent[0][j] + v * s.tangent[1][j] + s.tangent[2][j] : sine * ray * rr - along) * ray;
        }
        const float trust[2] = {__half2float(up_conf[p]), __half2float(lat_conf[p])};
        float slope[2];
        sum[9] += huber(r[0] * r[0] + r[1] * r[1], slope[0]) * trust[0] + huber(r[2] * r[2], slope[1]) * trust[1];
        for (int k = 0; k < 3; ++k) {
            const float weight = slope[k / 2] * trust[k / 2];
            int item = 0;
            for (int i = 0; i < 3; ++i)
                for (int j = i; j < 3; ++j) sum[item++] += weight * jac[k][i] * jac[k][j];
            for (int i = 0; i < 3; ++i) sum[item++] += weight * jac[k][i] * r[k];
        }
    }
    for (int i = 0; i < TERMS; ++i) {
        for (int bit = 1; bit < 32; bit *= 2) sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], bit);
        if ((tid & 31) == 0) warps[warp][i] = sum[i];
    }
    __syncthreads();
    if (tid < TERMS) {
        float total = 0.f;
        for (int i = 0; i < THREADS / 32; ++i) total += warps[i][tid];
        sums[(int64_t(blockIdx.y) * gridDim.x + blockIdx.x) * TERMS + tid] = total;
    }
}

// Cholesky; false: not positive definite
__device__ bool solve(const double* total, const double* damping, double* x) {
    const double a = total[0] + damping[0], b = total[3] + damping[1], c = total[5] + damping[2];
    if (!(a > 0.)) return false;
    const double l0 = sqrt(a), l1 = total[1] / l0, l2 = total[2] / l0, d1 = b - l1 * l1;
    if (!(d1 > 0.)) return false;
    const double l3 = sqrt(d1), l4 = (total[4] - l1 * l2) / l3, d2 = c - l2 * l2 - l4 * l4;
    if (!(d2 > 0.)) return false;
    const double l5 = sqrt(d2), y0 = total[6] / l0, y1 = (total[7] - l1 * y0) / l3, y2 = (total[8] - l2 * y0 - l4 * y1) / l5;
    x[2] = y2 / l5, x[1] = (y1 - l4 * x[2]) / l3, x[0] = (y0 - l1 * x[1] - l2 * x[2]) / l0;
    return true;
}

// One block for the batch, whose images stop, and skip a failed step, together
extern "C" __global__ void perspective_step(const float* __restrict__ sums, Perspective* __restrict__ states, int batch,
                                            int blocks, int h, int w, int step) {
    __shared__ double total[TERMS];
    if (states->done) return;
    const int item = threadIdx.x;
    bool solved = true, converged = step > 0;
    for (int b = 0; b < batch; ++b) {
        double t = 0.;
        for (int i = 0; i < blocks; ++i) t += sums[(int64_t(b) * blocks + i) * TERMS + item];
        total[item] = t;
        __syncthreads();
        if (item == 0) {
            Perspective& s = states[b];
            const float cost = float(total[9] / (double(h) * w));
            if (step) {
                converged = converged && fabsf(cost - s.cost) <= 1e-8f + 1e-8f * fabsf(s.cost);
                s.damping = fminf(fmaxf(s.damping * (cost > s.cost ? 10.f : 0.1f), 1e-6f), 1e2f);
            }
            s.cost = cost;
            const double damping[3] = {fmax(total[0] * s.damping, 1e-6), fmax(total[3] * s.damping, 1e-6),
                                       fmax(total[5] * s.damping, 1e-6)};
            solved = solve(total, damping, s.delta) && solved;
        }
        __syncthreads();
    }
    if (item) return;
    for (int b = 0; b < batch; ++b) {
        Perspective& s = states[b];
        if (converged) {
            s.done = 1;
            continue;
        }
        if (!solved) s.delta[0] = s.delta[1] = s.delta[2] = 0.;
        const float d0 = float(s.delta[0]), d1 = float(s.delta[1]), angle = sqrtf(d0 * d0 + d1 * d1);
        const float sinc = angle < 1e-7f ? 1.f : sinf(angle) / angle;
        float v[3], y[3] = {sinc * d0, sinc * d1, cosf(angle)};
        const float beta = householder(s.g, v), along = beta * (v[0] * y[0] + v[1] * y[1] + v[2] * y[2]);
        for (int i = 0; i < 3; ++i) y[i] -= v[i] * along;
        const float inv = 1.f / sqrtf(y[0] * y[0] + y[1] * y[1] + y[2] * y[2]);
        for (int i = 0; i < 3; ++i) s.g[i] = y[i] * inv;
        set_tangent(s);
        const float ratio = s.fx / s.fy;  // a field of view of 5 .. 150 degrees
        s.fy = fminf(fmaxf(s.fy * expf(float(s.delta[2])), 0.5f * h / 3.7320508f), 0.5f * h / 0.043660943f);
        s.fx = s.fy * ratio;
    }
}

// The start: a level camera, fx / fy = scales[0] / scales[1]
extern "C" __global__ void perspective_init(const float* scales, Perspective* states, float focal) {
    Perspective s = {focal * scales[0] / scales[1], focal, {0.f, -1.f, 0.f}, {}, 0.1f};
    set_tangent(s);
    states[blockIdx.x] = s;
}
