#!/usr/bin/env python3
"""Render presentation slides from project evidence using Pillow."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
PRESENTATION = Path(__file__).resolve().parent
WIDTH, HEIGHT = 1600, 900
BG = "#101820"
PANEL = "#1d2b36"
WHITE = "#f2f5f7"
MUTED = "#b8c4ce"
CYAN = "#55d6be"


def get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    )
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def wrap(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    result: list[str] = []
    line = ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if draw.textbbox((0, 0), candidate, font=font)[2] <= max_width:
            line = candidate
        else:
            result.append(line)
            line = word
    if line:
        result.append(line)
    return result


def draw_wrapped(draw: ImageDraw.ImageDraw, text: str, xy: tuple[int, int], font: ImageFont.ImageFont,
                 fill: str, max_width: int, line_gap: int = 14) -> int:
    x, y = xy
    for line in wrap(draw, text, font, max_width):
        draw.text((x, y), line, font=font, fill=fill)
        y += font.size + line_gap
    return y


def fit_image(source: Path, box: tuple[int, int]) -> Image.Image:
    image = Image.open(source).convert("RGB")
    image.thumbnail(box, Image.Resampling.LANCZOS)
    return image


def base_slide(index: int, total: int, title: str, subtitle: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    slide = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(slide)
    draw.rectangle((0, 0, WIDTH, 14), fill=CYAN)
    draw.text((80, 54), f"VISIONPREP CUDA CAPSTONE   /   {index:02d}", font=get_font(22, True), fill=CYAN)
    draw.text((80, 105), title, font=get_font(54, True), fill=WHITE)
    draw_wrapped(draw, subtitle, (82, 180), get_font(26), MUTED, WIDTH - 170, 8)
    draw.line((80, 824, WIDTH - 80, 824), fill="#31424e", width=2)
    draw.text((80, 844), "CUDA shared-memory image processing  ·  reproducible synthetic dataset", font=get_font(19), fill=MUTED)
    draw.text((WIDTH - 145, 844), f"{index} / {total}", font=get_font(19, True), fill=CYAN)
    return slide, draw


def main() -> None:
    slides = json.loads((PRESENTATION / "narration.json").read_text(encoding="utf-8"))
    for index, item in enumerate(slides, 1):
        slide, draw = base_slide(index, len(slides), item["title"], item["subtitle"])
        visual = item["visual"]
        if visual == "title":
            draw.text((90, 360), "BATCH", font=get_font(112, True), fill=WHITE)
            draw.text((90, 475), "→ GPU", font=get_font(112, True), fill=CYAN)
            draw.text((95, 635), "Five image transforms, one reproducible workload", font=get_font(30), fill=MUTED)
            image = fit_image(ROOT / "proof" / "contact_sheet.png", (900, 470))
            slide.paste(image, (625, 325))
        elif visual in {"contact", "filters"}:
            image = fit_image(ROOT / "proof" / "contact_sheet.png", (1450, 545))
            slide.paste(image, ((WIDTH - image.width) // 2, 285))
            if visual == "filters":
                draw.text((100, 780), "Same image in every column: input → Gaussian → Sobel → threshold → sharpen → denoise + Sobel",
                          font=get_font(20), fill=CYAN)
        elif visual == "dataset":
            metrics = [
                ("256", "synthetic images"),
                ("128 × 128", "pixels per image"),
                ("4.19 M", "pixels per operation"),
                ("20.97 M", "pixels across five outputs"),
            ]
            for col, (value, label) in enumerate(metrics):
                x = 90 + col * 370
                draw.rounded_rectangle((x, 365, x + 330, 620), radius=24, fill=PANEL, outline="#31424e", width=2)
                draw.text((x + 26, 412), value, font=get_font(42, True), fill=CYAN)
                draw.text((x + 26, 490), label, font=get_font(24), fill=WHITE)
            draw.text((100, 700), "Seed 2026  ·  textures  ·  defects  ·  gradients  ·  noise", font=get_font(28), fill=MUTED)
        elif visual == "tile":
            left, top, cell = 260, 320, 62
            for row in range(18):
                for col in range(18):
                    x, y = left + col * cell, top + row * cell
                    is_output = 1 <= row <= 16 and 1 <= col <= 16
                    color = "#254854" if is_output else "#252f39"
                    draw.rectangle((x, y, x + cell - 4, y + cell - 4), fill=color, outline="#51606b")
            draw.rectangle((left + cell, top + cell, left + cell * 17 - 4, top + cell * 17 - 4), outline=CYAN, width=4)
            draw.text((left, top + 18 * cell + 14), "18 × 18 shared tile", font=get_font(24, True), fill=WHITE)
            draw.text((1020, 390), "16 × 16 output pixels", font=get_font(34, True), fill=CYAN)
            draw_wrapped(draw, "The extra one-pixel ring supplies the neighborhood halo. Threads load it cooperatively, synchronize, and reuse tile values for each 3 × 3 stencil.",
                         (1020, 465), get_font(27), WHITE, 460, 12)
            draw.text((1020, 680), "Grid z = image index", font=get_font(28, True), fill=CYAN)
        elif visual == "verification":
            summary = json.loads((ROOT / "proof" / "verification.json").read_text(encoding="utf-8"))
            draw.text((120, 375), "PASS", font=get_font(105, True), fill=CYAN)
            draw.text((120, 500), f"{summary['total_operation_pixels']:,}", font=get_font(64, True), fill=WHITE)
            draw.text((125, 585), "output pixels compared", font=get_font(27), fill=MUTED)
            for j, name in enumerate(summary["operations"]):
                y = 350 + j * 75
                draw.text((890, y), name, font=get_font(28, True), fill=WHITE)
                draw.text((1290, y), f"{summary['pixel_mismatches'][name]} mismatches", font=get_font(25), fill=CYAN)
        elif visual == "benchmark":
            rows = list(__import__("csv").DictReader((ROOT / "proof" / "benchmark.csv").open(encoding="utf-8")))
            x_positions = [130, 600, 950, 1280]
            headers = ["Operation", "CUDA kernel ms", "MPixels/s", "NumPy ref ms"]
            for x, label in zip(x_positions, headers):
                draw.text((x, 325), label, font=get_font(23, True), fill=CYAN)
            for row_index, row in enumerate(rows):
                y = 390 + row_index * 72
                values = [row["operation"], row["cuda_kernel_ms"], row["cuda_megapixels_per_second"], row["numpy_reference_ms"]]
                for x, value in zip(x_positions, values):
                    draw.text((x, y), value, font=get_font(25), fill=WHITE)
                draw.line((120, y + 47, 1480, y + 47), fill="#31424e", width=1)
            draw.text((125, 785), "GPU timing excludes file I/O and host ↔ device transfers", font=get_font(22), fill=MUTED)
        elif visual == "closing":
            draw.text((120, 390), "Build", font=get_font(68, True), fill=WHITE)
            draw.text((425, 390), "→", font=get_font(68), fill=CYAN)
            draw.text((535, 390), "Generate", font=get_font(68, True), fill=WHITE)
            draw.text((950, 390), "→", font=get_font(68), fill=CYAN)
            draw.text((1070, 390), "Run", font=get_font(68, True), fill=WHITE)
            draw.text((120, 500), "→", font=get_font(68), fill=CYAN)
            draw.text((245, 500), "Verify every pixel", font=get_font(68, True), fill=CYAN)
            draw.text((125, 665), "Source, commands, logs, outputs, and narration are included in the repository.",
                      font=get_font(25), fill=MUTED)
        slide.save(PRESENTATION / f"slide_{index:02d}.png", optimize=True)
    print(f"Rendered {len(slides)} presentation slides.")


if __name__ == "__main__":
    main()
