#!/usr/bin/env python3
"""Generate repeatable synthetic inspection images in binary PGM format."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def make_image(index: int, width: int, height: int, rng: np.random.Generator) -> np.ndarray:
    """Create one inspection-like scene with a deterministic defect pattern."""
    y, x = np.mgrid[0:height, 0:width]
    pattern = index % 6
    phase = index * 0.17

    if pattern == 0:
        base = 110 + 28 * np.sin(x / 8 + phase) + 24 * np.cos(y / 13 - phase)
        radius = np.sqrt((x - width * 0.52) ** 2 + (y - height * 0.47) ** 2)
        base += 26 * np.sin(radius / 4 + phase)
    elif pattern == 1:
        bar_width = 5 + (index % 8)
        base = 72 + ((x // bar_width + index) % 2) * 92
        base = base + 20 * np.sin(y / 10 + phase)
    elif pattern == 2:
        cell = 5 + (index % 7)
        base = 58 + ((x // cell + y // cell + index) % 2) * 132
    elif pattern == 3:
        base = 126 + 18 * np.sin((x + y) / 9 + phase)
        scratch = np.abs((y - (0.42 * x + (index % 24))) % 31) < 1.2
        base = np.where(scratch, 45, base)
    elif pattern == 4:
        base = 118 + 20 * np.sin(x / 17 + phase) + 18 * np.cos(y / 14)
        base = base + rng.normal(0, 17 + index % 10, size=(height, width))
    else:
        base = 108 + 22 * np.sin(x / 6 + phase) * np.cos(y / 11 - phase)
        panel = ((x // 20 + y // 16) % 2) == 0
        base = np.where(panel, base + 34, base - 20)

    pixels = base + rng.normal(0, 7 + index % 9, size=(height, width))
    pixels = np.clip(pixels, 0, 255).astype(np.uint8)

    # Add small, repeatable pits and bright inclusions to each image.
    defect_count = 3 + index % 8
    for _ in range(defect_count):
        center_x = int(rng.integers(5, width - 5))
        center_y = int(rng.integers(5, height - 5))
        radius = int(rng.integers(1, max(2, min(width, height) // 24)))
        yy, xx = np.ogrid[:height, :width]
        disk = (xx - center_x) ** 2 + (yy - center_y) ** 2 <= radius**2
        pixels[disk] = 20 if (index + center_x) % 2 else 238
    return pixels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.count < 1 or args.width < 3 or args.height < 3:
        parser.error("count must be positive and dimensions must be at least 3")

    args.output.mkdir(parents=True, exist_ok=True)
    for old_image in args.output.glob("*.pgm"):
        old_image.unlink()

    rng = np.random.default_rng(args.seed)
    for index in range(args.count):
        pixels = make_image(index, args.width, args.height, rng)
        Image.fromarray(pixels).save(args.output / f"inspection_{index:04d}.pgm")

    pixels_total = args.count * args.width * args.height
    print(
        f"Generated {args.count} synthetic inspection images at "
        f"{args.width}x{args.height} ({pixels_total:,} pixels), seed={args.seed}"
    )


if __name__ == "__main__":
    main()
