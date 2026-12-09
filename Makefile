NVCC ?= nvcc
NVCCFLAGS ?= -std=c++17 -O2 -Wno-deprecated-gpu-targets
TARGET := bin/batch_image_processor
SRCS := src/main.cu src/image_kernels.cu src/pgm_io.cc

.PHONY: all data run clean

all: $(TARGET)

$(TARGET): $(SRCS) src/image_kernels.h src/pgm_io.h
	mkdir -p bin
	$(NVCC) $(NVCCFLAGS) -o $@ $(SRCS)

data:
	python3 scripts/generate_images.py --count 200 --size 128 --output_dir data/input

run: all data
	./$(TARGET) --input_dir data/input --output_dir output

clean:
	rm -rf bin output data/input
