#include "image_kernels.h"

namespace kernels {
namespace {

__constant__ int kBlurWeights[9] = {1, 2, 1, 2, 4, 2, 1, 2, 1};

__device__ int ClampIndex(int value, int low, int high) {
  return value < low ? low : (value > high ? high : value);
}

// Reads a pixel, replicating edge pixels for out-of-range coordinates.
__device__ int PixelAt(const unsigned char* image, int x, int y, int width,
                       int height) {
  return image[ClampIndex(y, 0, height - 1) * width +
               ClampIndex(x, 0, width - 1)];
}

__global__ void GaussianBlurKernel(const unsigned char* input,
                                   unsigned char* output, int width,
                                   int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;

  int sum = 0;
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      sum += kBlurWeights[(dy + 1) * 3 + (dx + 1)] *
             PixelAt(input, x + dx, y + dy, width, height);
    }
  }
  output[y * width + x] = static_cast<unsigned char>(sum / 16);
}

__global__ void SobelKernel(const unsigned char* input, unsigned char* output,
                            int width, int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;

  const int gx = -PixelAt(input, x - 1, y - 1, width, height) +
                 PixelAt(input, x + 1, y - 1, width, height) -
                 2 * PixelAt(input, x - 1, y, width, height) +
                 2 * PixelAt(input, x + 1, y, width, height) -
                 PixelAt(input, x - 1, y + 1, width, height) +
                 PixelAt(input, x + 1, y + 1, width, height);
  const int gy = -PixelAt(input, x - 1, y - 1, width, height) -
                 2 * PixelAt(input, x, y - 1, width, height) -
                 PixelAt(input, x + 1, y - 1, width, height) +
                 PixelAt(input, x - 1, y + 1, width, height) +
                 2 * PixelAt(input, x, y + 1, width, height) +
                 PixelAt(input, x + 1, y + 1, width, height);

  int magnitude = (gx < 0 ? -gx : gx) + (gy < 0 ? -gy : gy);
  if (magnitude > 255) magnitude = 255;
  output[y * width + x] = static_cast<unsigned char>(magnitude);
}

}  // namespace

cudaError_t BlurAndDetectEdges(const unsigned char* d_input,
                               unsigned char* d_temp, unsigned char* d_output,
                               int width, int height, int block_size) {
  const dim3 block(block_size, block_size);
  const dim3 grid((width + block_size - 1) / block_size,
                  (height + block_size - 1) / block_size);
  GaussianBlurKernel<<<grid, block>>>(d_input, d_temp, width, height);
  SobelKernel<<<grid, block>>>(d_temp, d_output, width, height);
  return cudaGetLastError();
}

}  // namespace kernels
