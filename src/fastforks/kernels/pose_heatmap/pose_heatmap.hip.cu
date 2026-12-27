// `pose_heatmap.cu` for AMD GPUs: the decoder has a thread per column of the heatmap, more than the 256 that the build allows by
// default.
#include <cuda_fp16.h>

extern "C" {
__global__ void __launch_bounds__(1024) heat_decode_h(const half*, long long, long long, long long, long long, int, int, int,
                                                      const float*, float*, int*, float*, float*);
__global__ void __launch_bounds__(1024) heat_decode_f(const float*, long long, long long, long long, long long, int, int, int,
                                                      const float*, float*, int*, float*, float*);
}
#include "pose_heatmap.cu"
