#!/usr/bin/env python3
"""Generates synthetic grayscale PGM test images (no dependencies)."""

import argparse
import math
import os
import random


def make_image(size, rng):
  """Returns a size x size image as a bytearray with random shapes."""
  pixels = bytearray(size * size)
  base = rng.randint(20, 120)
  slope = rng.uniform(0.0, 0.6)
  for y in range(size):
    for x in range(size):
      pixels[y * size + x] = min(255, int(base + slope * (x + y)))
  for _ in range(rng.randint(3, 7)):
    value = rng.randint(0, 255)
    if rng.random() < 0.5:
      cx, cy = rng.randrange(size), rng.randrange(size)
      radius = rng.randint(size // 12, size // 4)
      for y in range(max(0, cy - radius), min(size, cy + radius)):
        for x in range(max(0, cx - radius), min(size, cx + radius)):
          if math.hypot(x - cx, y - cy) <= radius:
            pixels[y * size + x] = value
    else:
      x0, y0 = rng.randrange(size), rng.randrange(size)
      w, h = rng.randint(size // 10, size // 3), rng.randint(size // 10, size // 3)
      for y in range(y0, min(size, y0 + h)):
        for x in range(x0, min(size, x0 + w)):
          pixels[y * size + x] = value
  for i in range(size * size // 50):
    pixels[rng.randrange(size * size)] = rng.randint(0, 255)
  return pixels


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--count', type=int, default=200)
  parser.add_argument('--size', type=int, default=128)
  parser.add_argument('--output_dir', default='data/input')
  parser.add_argument('--seed', type=int, default=42)
  args = parser.parse_args()

  rng = random.Random(args.seed)
  os.makedirs(args.output_dir, exist_ok=True)
  for i in range(args.count):
    path = os.path.join(args.output_dir, 'image_%04d.pgm' % i)
    with open(path, 'wb') as f:
      f.write(b'P5\n%d %d\n255\n' % (args.size, args.size))
      f.write(make_image(args.size, rng))
  print('Wrote %d images (%dx%d) to %s' %
        (args.count, args.size, args.size, args.output_dir))


if __name__ == '__main__':
  main()
