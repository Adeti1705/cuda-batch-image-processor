// Minimal reader/writer for binary PGM (P5) grayscale images.

#ifndef CUDA_BATCH_IMAGE_PGM_IO_H_
#define CUDA_BATCH_IMAGE_PGM_IO_H_

#include <string>
#include <vector>

namespace pgm {

struct Image {
  int width = 0;
  int height = 0;
  std::vector<unsigned char> pixels;
};

// Reads an 8-bit binary PGM file. Returns false on any parse or I/O error.
bool Read(const std::string& path, Image* image);

// Writes an 8-bit binary PGM file. Returns false on any I/O error.
bool Write(const std::string& path, const Image& image);

}  // namespace pgm

#endif  // CUDA_BATCH_IMAGE_PGM_IO_H_
