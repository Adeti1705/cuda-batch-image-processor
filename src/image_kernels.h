// CUDA kernels: 3x3 Gaussian blur followed by Sobel edge detection.

#ifndef CUDA_BATCH_IMAGE_IMAGE_KERNELS_H_
#define CUDA_BATCH_IMAGE_IMAGE_KERNELS_H_

#include <cuda_runtime.h>

namespace kernels {

cudaError_t BlurAndDetectEdges(const unsigned char* d_input,
                               unsigned char* d_temp, unsigned char* d_output,
                               int width, int height, int block_size);

}  // namespace kernels

#endif  // CUDA_BATCH_IMAGE_IMAGE_KERNELS_H_
