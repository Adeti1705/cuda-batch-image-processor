#!/bin/sh
# Builds, generates data, runs the processor, and packages proof of execution.
set -e
COUNT=${1:-200}
SIZE=${2:-128}

make clean
make all
python3 scripts/generate_images.py --count "$COUNT" --size "$SIZE" --output_dir data/input
./bin/batch_image_processor --input_dir data/input --output_dir output --log_file output/run_log.txt
tar -czf proof_of_execution.tar.gz output/run_log.txt \
    $(ls output/*_edges.pgm | head -5) \
    $(ls data/input/*.pgm | head -5)
echo "Created proof_of_execution.tar.gz"
