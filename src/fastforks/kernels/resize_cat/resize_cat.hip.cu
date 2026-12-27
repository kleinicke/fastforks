// `resize_cat.cu` for AMD GPUs: a block has a thread per channel pack, more than the 256 that the build allows by default.
#include <cuda_fp16.h>

extern "C" {
__global__ void __launch_bounds__(1024) resize_cat8(const uint4*, const uint4*, uint4*, int, int, int, int, int, int);
__global__ void __launch_bounds__(1024) resize_cat2(const half2*, const half2*, half2*, int, int, int, int, int, int);
}
#include "resize_cat.cu"
