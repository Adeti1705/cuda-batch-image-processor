// Batch GPU image processor: blurs and edge-detects every PGM image found in
// an input directory in a single run, and logs per-image and total timings.

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "image_kernels.h"
#include "pgm_io.h"

namespace {

namespace fs = std::filesystem;

struct Options {
  std::string input_dir = "data/input";
  std::string output_dir = "output";
  std::string log_file = "output/run_log.txt";
  int max_images = 0;  // 0 means process every image.
  int block_size = 16;
  bool help = false;
};

void PrintUsage(const char* program) {
  std::cout << "Usage: " << program << " [options]\n"
            << "  --input_dir DIR   directory of .pgm images (data/input)\n"
            << "  --output_dir DIR  where edge images are written (output)\n"
            << "  --log_file FILE   run log path (output/run_log.txt)\n"
            << "  --max_images N    process at most N images, 0 = all (0)\n"
            << "  --block_size N    CUDA block edge, 8/16/32 (16)\n"
            << "  --help            show this message\n";
}

bool ParseArgs(int argc, char** argv, Options* options) {
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--help") {
      options->help = true;
      return true;
    }
    if (i + 1 >= argc) {
      std::cerr << "Missing value for " << flag << "\n";
      return false;
    }
    const std::string value = argv[++i];
    if (flag == "--input_dir") {
      options->input_dir = value;
    } else if (flag == "--output_dir") {
      options->output_dir = value;
    } else if (flag == "--log_file") {
      options->log_file = value;
    } else if (flag == "--max_images") {
      options->max_images = std::atoi(value.c_str());
    } else if (flag == "--block_size") {
      options->block_size = std::atoi(value.c_str());
    } else {
      std::cerr << "Unknown option " << flag << "\n";
      return false;
    }
  }
  return options->max_images >= 0 && options->block_size >= 1 &&
         options->block_size <= 32;
}

bool CheckCuda(cudaError_t status, const char* what) {
  if (status == cudaSuccess) return true;
  std::cerr << "CUDA error in " << what << ": " << cudaGetErrorString(status)
            << "\n";
  return false;
}

// Processes one image on the GPU. Stores kernel-only time in |gpu_ms|.
bool ProcessImage(const pgm::Image& input, int block_size, pgm::Image* output,
                  float* gpu_ms) {
  const size_t bytes = input.pixels.size();
  unsigned char* d_input = nullptr;
  unsigned char* d_temp = nullptr;
  unsigned char* d_output = nullptr;
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;

  bool ok =
      CheckCuda(cudaMalloc(reinterpret_cast<void**>(&d_input), bytes),
                "cudaMalloc input") &&
      CheckCuda(cudaMalloc(reinterpret_cast<void**>(&d_temp), bytes),
                "cudaMalloc temp") &&
      CheckCuda(cudaMalloc(reinterpret_cast<void**>(&d_output), bytes),
                "cudaMalloc output") &&
      CheckCuda(cudaEventCreate(&start), "cudaEventCreate start") &&
      CheckCuda(cudaEventCreate(&stop), "cudaEventCreate stop") &&
      CheckCuda(cudaMemcpy(d_input, input.pixels.data(), bytes,
                           cudaMemcpyHostToDevice),
                "copy to device") &&
      CheckCuda(cudaEventRecord(start), "record start") &&
      CheckCuda(kernels::BlurAndDetectEdges(d_input, d_temp, d_output,
                                            input.width, input.height,
                                            block_size),
                "kernel launch") &&
      CheckCuda(cudaEventRecord(stop), "record stop") &&
      CheckCuda(cudaEventSynchronize(stop), "kernel execution");

  if (ok) {
    ok = CheckCuda(cudaEventElapsedTime(gpu_ms, start, stop), "elapsed time");
  }
  if (ok) {
    output->width = input.width;
    output->height = input.height;
    output->pixels.resize(bytes);
    ok = CheckCuda(cudaMemcpy(output->pixels.data(), d_output, bytes,
                              cudaMemcpyDeviceToHost),
                   "copy to host");
  }

  if (start != nullptr) cudaEventDestroy(start);
  if (stop != nullptr) cudaEventDestroy(stop);
  cudaFree(d_input);
  cudaFree(d_temp);
  cudaFree(d_output);
  return ok;
}

// Writes a line to both stdout and the log file.
void Log(std::ofstream& log_stream, const std::string& line) {
  std::cout << line << "\n";
  log_stream << line << "\n";
}

std::vector<std::string> ListPgmFiles(const std::string& directory) {
  std::vector<std::string> files;
  for (const auto& entry : fs::directory_iterator(directory)) {
    if (entry.is_regular_file() && entry.path().extension() == ".pgm") {
      files.push_back(entry.path().string());
    }
  }
  std::sort(files.begin(), files.end());
  return files;
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  if (!ParseArgs(argc, argv, &options)) {
    PrintUsage(argv[0]);
    return 1;
  }
  if (options.help) {
    PrintUsage(argv[0]);
    return 0;
  }
  if (!fs::is_directory(options.input_dir)) {
    std::cerr << "Input directory not found: " << options.input_dir << "\n";
    return 1;
  }

  std::vector<std::string> files = ListPgmFiles(options.input_dir);
  if (options.max_images > 0 &&
      files.size() > static_cast<size_t>(options.max_images)) {
    files.resize(options.max_images);
  }
  if (files.empty()) {
    std::cerr << "No .pgm files found in " << options.input_dir << "\n";
    return 1;
  }

  fs::create_directories(options.output_dir);
  const fs::path log_parent = fs::path(options.log_file).parent_path();
  if (!log_parent.empty()) fs::create_directories(log_parent);
  std::ofstream log_stream(options.log_file);

  cudaDeviceProp properties;
  if (!CheckCuda(cudaGetDeviceProperties(&properties, 0), "device query")) {
    return 1;
  }
  Log(log_stream, "GPU: " + std::string(properties.name));
  Log(log_stream, "Images to process: " + std::to_string(files.size()));
  Log(log_stream, "Block size: " + std::to_string(options.block_size) + "x" +
                      std::to_string(options.block_size));

  const auto wall_start = std::chrono::steady_clock::now();
  double total_gpu_ms = 0.0;
  long long total_pixels = 0;
  int processed = 0;

  for (const std::string& path : files) {
    pgm::Image input;
    pgm::Image output;
    float gpu_ms = 0.0f;
    if (!pgm::Read(path, &input)) {
      Log(log_stream, "SKIPPED (unreadable): " + path);
      continue;
    }
    if (!ProcessImage(input, options.block_size, &output, &gpu_ms)) {
      Log(log_stream, "FAILED: " + path);
      continue;
    }
    const std::string stem = fs::path(path).stem().string();
    const std::string out_path =
        (fs::path(options.output_dir) / (stem + "_edges.pgm")).string();
    if (!pgm::Write(out_path, output)) {
      Log(log_stream, "FAILED to write: " + out_path);
      continue;
    }
    total_gpu_ms += gpu_ms;
    total_pixels += static_cast<long long>(input.width) * input.height;
    ++processed;
    Log(log_stream, "image=" + stem + " size=" + std::to_string(input.width) +
                        "x" + std::to_string(input.height) +
                        " kernel_ms=" + std::to_string(gpu_ms));
  }

  const double wall_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                    wall_start)
          .count();
  Log(log_stream, "---- Summary ----");
  Log(log_stream, "Processed: " + std::to_string(processed) + " of " +
                      std::to_string(files.size()));
  Log(log_stream, "Total pixels: " + std::to_string(total_pixels));
  Log(log_stream, "Total kernel time (ms): " + std::to_string(total_gpu_ms));
  Log(log_stream, "Total wall time (s): " + std::to_string(wall_seconds));
  return processed == static_cast<int>(files.size()) ? 0 : 1;
}
