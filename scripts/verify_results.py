#!/usr/bin/env python3
"""Compare all CUDA outputs with NumPy references and write evidence."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OPERATIONS = ["gaussian", "sobel", "threshold", "sharpen", "denoise_sobel"]


def load_image(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)


def gaussian_batch(images: np.ndarray) -> np.ndarray:
    values = images.astype(np.int32)
    output = np.zeros_like(images)
    center = values[:, 1:-1, 1:-1]
    weighted = (
        values[:, :-2, :-2]
        + 2 * values[:, :-2, 1:-1]
        + values[:, :-2, 2:]
        + 2 * values[:, 1:-1, :-2]
        + 4 * center
        + 2 * values[:, 1:-1, 2:]
        + values[:, 2:, :-2]
        + 2 * values[:, 2:, 1:-1]
        + values[:, 2:, 2:]
    )
    output[:, 1:-1, 1:-1] = ((weighted + 8) // 16).astype(np.uint8)
    return output


def sobel_batch(images: np.ndarray) -> np.ndarray:
    values = images.astype(np.int32)
    output = np.zeros_like(images)
    gx = (
        -values[:, :-2, :-2]
        + values[:, :-2, 2:]
        - 2 * values[:, 1:-1, :-2]
        + 2 * values[:, 1:-1, 2:]
        - values[:, 2:, :-2]
        + values[:, 2:, 2:]
    )
    gy = (
        -values[:, :-2, :-2]
        - 2 * values[:, :-2, 1:-1]
        - values[:, :-2, 2:]
        + values[:, 2:, :-2]
        + 2 * values[:, 2:, 1:-1]
        + values[:, 2:, 2:]
    )
    output[:, 1:-1, 1:-1] = np.minimum(255, np.abs(gx) + np.abs(gy)).astype(
        np.uint8
    )
    return output


def threshold_batch(images: np.ndarray, threshold: int = 96) -> np.ndarray:
    output = np.zeros_like(images)
    interior = images[:, 1:-1, 1:-1]
    output[:, 1:-1, 1:-1] = np.where(interior >= threshold, 255, 0).astype(
        np.uint8
    )
    return output


def sharpen_batch(images: np.ndarray) -> np.ndarray:
    values = images.astype(np.int32)
    output = np.zeros_like(images)
    center = values[:, 1:-1, 1:-1]
    neighbor_sum = (
        values[:, :-2, 1:-1]
        + values[:, 2:, 1:-1]
        + values[:, 1:-1, :-2]
        + values[:, 1:-1, 2:]
    )
    output[:, 1:-1, 1:-1] = np.clip(5 * center - neighbor_sum, 0, 255).astype(
        np.uint8
    )
    return output


def make_contact_sheet(inputs: list[np.ndarray], operation_outputs: dict[str, list[np.ndarray]], output: Path) -> None:
    selected = [0, len(inputs) // 2]
    labels = ["Input", *OPERATIONS]
    tile_width = 176
    tile_height = 174
    sheet = Image.new("RGB", (tile_width * len(labels), tile_height * 2), "#101820")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for row, image_index in enumerate(selected):
        image_groups = [inputs[image_index]] + [
            operation_outputs[name][image_index] for name in OPERATIONS
        ]
        for column, (label, array) in enumerate(zip(labels, image_groups)):
            x = column * tile_width
            y = row * tile_height
            draw.text((x + 8, y + 6), f"{label} / {image_index:04d}", fill="#f2f5f7", font=font)
            thumbnail = Image.fromarray(array).convert("RGB")
            thumbnail.thumbnail((150, 150))
            sheet.paste(thumbnail, (x + 8, y + 26))
    sheet.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--proof", type=Path, required=True)
    parser.add_argument("--threshold", type=int, default=96)
    args = parser.parse_args()

    paths = sorted(args.input.glob("*.pgm"))
    if not paths:
        raise SystemExit(f"No input PGM images found: {args.input}")
    inputs = np.stack([load_image(path) for path in paths])
    image_count, height, width = inputs.shape

    reference_functions = {
        "gaussian": lambda batch: gaussian_batch(batch),
        "sobel": lambda batch: sobel_batch(batch),
        "threshold": lambda batch: threshold_batch(batch, args.threshold),
        "sharpen": lambda batch: sharpen_batch(batch),
        "denoise_sobel": lambda batch: sobel_batch(gaussian_batch(batch)),
    }
    references: dict[str, np.ndarray] = {}
    cpu_ms: dict[str, float] = {}
    mismatches: dict[str, int] = {}
    for operation, function in reference_functions.items():
        start = time.perf_counter()
        expected = function(inputs)
        cpu_ms[operation] = (time.perf_counter() - start) * 1000.0
        references[operation] = expected
        actual_batch = np.stack(
            [
                load_image(
                    args.output
                    / operation
                    / f"{path.stem}_{operation}.pgm"
                )
                for path in paths
            ]
        )
        mismatches[operation] = int(np.count_nonzero(expected != actual_batch))

    args.proof.mkdir(parents=True, exist_ok=True)
    make_contact_sheet(
        [inputs[index] for index in range(image_count)],
        {name: [references[name][index] for index in range(image_count)] for name in OPERATIONS},
        args.proof / "contact_sheet.png",
    )

    metric_path = args.output / "image_metrics.csv"
    kernel_ms: dict[str, float] = {}
    if metric_path.exists():
        with metric_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                kernel_ms[row["operation"]] = float(row["kernel_ms"])

    benchmark_path = args.proof / "benchmark.csv"
    with benchmark_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "operation",
                "images",
                "pixels_per_operation",
                "cuda_kernel_ms",
                "cuda_megapixels_per_second",
                "numpy_reference_ms",
                "reference_over_kernel_ratio",
            ],
        )
        writer.writeheader()
        for operation in OPERATIONS:
            elapsed = kernel_ms.get(operation, 0.0)
            throughput = (image_count * width * height / 1.0e6) / (elapsed / 1000.0) if elapsed else 0.0
            ratio = cpu_ms[operation] / elapsed if elapsed else 0.0
            writer.writerow(
                {
                    "operation": operation,
                    "images": image_count,
                    "pixels_per_operation": image_count * width * height,
                    "cuda_kernel_ms": f"{elapsed:.4f}",
                    "cuda_megapixels_per_second": f"{throughput:.2f}",
                    "numpy_reference_ms": f"{cpu_ms[operation]:.4f}",
                    "reference_over_kernel_ratio": f"{ratio:.2f}",
                }
            )

    summary = {
        "status": "PASS" if all(value == 0 for value in mismatches.values()) else "FAIL",
        "input_images": image_count,
        "dimensions": [width, height],
        "pixels_per_operation": image_count * width * height,
        "operations": OPERATIONS,
        "total_operation_pixels": image_count * width * height * len(OPERATIONS),
        "pixel_mismatches": mismatches,
        "numpy_reference_ms": {key: round(value, 3) for key, value in cpu_ms.items()},
        "visual_samples": 2,
        "notes": "CUDA kernel time excludes file I/O and host-device transfers; NumPy reference time is a vectorized CPU baseline.",
    }
    (args.proof / "verification.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Verification: {summary['status']} - {image_count} images, "
        f"{summary['total_operation_pixels']:,} operation-pixels checked, "
        f"mismatches={sum(mismatches.values())}"
    )
    print(f"Artifacts: {args.proof}")
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
