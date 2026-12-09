# CUDA Batch Image Processor

Applies a 3x3 Gaussian blur followed by Sobel edge detection to a large batch
of grayscale images, entirely on the GPU, in a single program run.

## What it does

1. Reads every `.pgm` (binary P5, 8-bit) image in an input directory.
2. For each image, copies it to the GPU and runs two custom CUDA kernels:
   - `GaussianBlurKernel`: 3x3 Gaussian smoothing (weights 1-2-1 / 2-4-2 / 1-2-1).
   - `SobelKernel`: gradient magnitude `|Gx| + |Gy|`, clamped to 255.
3. Copies the result back and writes `<name>_edges.pgm` to the output directory.
4. Logs per-image kernel time plus a summary (images, pixels, total time).

Edge pixels are handled by replicating the border. Each pixel is one CUDA
thread, launched in 2D blocks (default 16x16).

## Requirements

- NVIDIA GPU with the CUDA Toolkit (`nvcc`), C++17 support
- Python 3 (only to generate the synthetic test images)

## Build and run

```bash
make all          # builds bin/batch_image_processor
make data         # generates 200 synthetic 128x128 images in data/input
make run          # build + data + process everything
./run.sh          # clean build, 200 images, and creates proof_of_execution.tar.gz
./run.sh 400 256  # 400 images of 256x256
```

## Command-line arguments

| Flag | Default | Meaning |
|---|---|---|
| `--input_dir DIR` | `data/input` | Directory containing `.pgm` images |
| `--output_dir DIR` | `output` | Where `*_edges.pgm` files are written |
| `--log_file FILE` | `output/run_log.txt` | Run log path |
| `--max_images N` | `0` (all) | Process at most N images |
| `--block_size N` | `16` | CUDA block edge length (1 to 32) |
| `--help` | | Print usage |

Example: `./bin/batch_image_processor --input_dir data/input --max_images 50 --block_size 32`

## Using your own images

Any 8-bit binary PGM files work. Convert other formats with ImageMagick:
`mogrify -format pgm -colorspace Gray *.png`

## Project layout

```
src/main.cu            CLI, batch loop, timing, logging
src/image_kernels.cu   CUDA kernels (blur, Sobel) and launch helper
src/image_kernels.h
src/pgm_io.cc/.h       PGM reader and writer
scripts/generate_images.py   synthetic test-image generator
Makefile, run.sh       build and execution
```

## Results

Fill in after running `./run.sh` on your GPU:

- GPU: NVIDIA L4
- Images processed: 200 (128x128), 3,276,800 pixels
- Total kernel time: 3.37 ms (about 0.017 ms per image)
- Total wall time: 4.08 s

Proof of execution: `proof_of_execution.tar.gz` (log, sample inputs, sample outputs).
