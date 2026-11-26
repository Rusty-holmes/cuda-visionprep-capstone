# VisionPrep CUDA Capstone

VisionPrep is a GPU image-preprocessing workbench for computer-vision inspection pipelines. It processes a batch of synthetic inspection images through Gaussian denoising, Sobel edge detection, binary thresholding, sharpening, and a denoise-then-edge pipeline. The sample workload is reproducible and contains 256 grayscale images at 128x128 pixels. One CUDA invocation handles 4,194,304 pixels per operation and writes all five result sets.

The sample images model common inspection details: textured panels, scratches, specks, soft gradients, high-frequency patterns, and sensor noise. They are generated locally with a fixed seed, so no external dataset download or image license is required. Each output can be viewed as an 8-bit PGM image. The batch output also contains per-image CSV measurements for mean intensity and edge density.

## What runs on the GPU

`src/visionprep.cu` contains CUDA kernels for a 3x3 Gaussian blur, Sobel gradient magnitude, binary threshold, and four-neighbor sharpening. A fifth operation chains Gaussian denoising into Sobel detection without copying the intermediate image back to the CPU. Each 16x16 CUDA block cooperatively loads an 18x18 shared-memory tile, including a one-pixel halo. The halo lets neighboring output threads reuse the same source pixels. The grid's z dimension assigns a separate image to each block plane, preventing one image from reading another image's pixels. Border pixels are set to zero consistently across all filters.

The command-line program uses CUDA events to time the filter kernels. Kernel times exclude file I/O and host-to-device transfers, which are reported as a limitation instead of being mixed into the GPU timing. The Python verifier implements the same formulas with NumPy, compares every output pixel exactly, records a CPU reference time, and creates a before/after contact sheet.

## Windows build and run

Requirements: NVIDIA GPU and current driver, CUDA Toolkit 13.x, Visual Studio Build Tools with the C++ x64 workload, Python 3.10+, NumPy, and Pillow. The local build script targets the GTX 1650's compute capability (`sm_75`).

```powershell
python -m pip install -r requirements.txt
./run.ps1
```

The script builds the native CUDA CLI, generates inputs, runs all five filters on GPU 0, verifies every output pixel, and saves logs and visual evidence in `proof/`. To vary the workload or device:

```powershell
./run.ps1 -Count 256 -Width 256 -Height 256 -Device 0
```

Build and invoke the CLI directly:

```powershell
./build.ps1
./build/visionprep.exe --help
./build/visionprep.exe --input data/input --output data/output --operation all --device 0
```

The CLI accepts `--operation all|gaussian|sobel|threshold|sharpen|denoise_sobel`, `--threshold N`, and `--device N`. Input must be same-sized binary P5 PGM files.

## Linux and Make

Install `nvcc`, a driver, Python 3, NumPy, and Pillow. Set `ARCH` to match the GPU if it is not a compute capability 7.5 card.

```bash
python3 -m pip install -r requirements.txt
make ARCH=sm_75
make run ARCH=sm_75
```

## Results and lessons

The execution evidence under `proof/` records the detected GPU, image count, image dimensions, per-operation kernel time, pixels checked, CPU reference timings, and exact mismatch counts. The included contact sheet shows one input and all five transformed results for two sample images. On a modest GPU, event timing makes the launch and data movement tradeoffs visible. Shared-memory tiling reduces repeated global reads for each 3x3 neighborhood, although launch overhead and transfer cost can still dominate small images. A next step would be pinned host memory and multiple streams for overlapping input, compute, and output on larger batches, followed by validation on real inspection imagery.

## Project deliverables

- `src/visionprep.cu`: command-line CUDA program and tiled filter kernels.
- `scripts/generate_dataset.py`: deterministic synthetic data generator.
- `scripts/verify_results.py`: independent CPU references, exact comparison, benchmark, and contact sheet.
- `build.ps1`, `run.ps1`, and `Makefile`: reproducible build/run support.
- `proof/`: execution logs and generated results from the demonstrated batch.
- `proof/output-results.zip`: all five sets of processed PGM images and the per-image CSV, ready to download without rerunning.
- `presentation/visionprep-capstone.mp4`: 6:42 narrated presentation video, with source narration and reproducible rendering steps.
- `presentation/`: slide-generation source, narration, and rendered presentation.

The included run on a GTX 1650 measured 1.08 ms for Gaussian blur, 0.53 ms for Sobel, 0.52 ms for thresholding, 0.53 ms for sharpening, and 0.86 ms for the denoise-then-Sobel pipeline. These are CUDA-event kernel timings only; file I/O, allocations, and host-device transfers are excluded. All five outputs matched the NumPy reference exactly across 20,971,520 pixels.

To render the presentation again on Windows, install `imageio-ffmpeg` (`python -m pip install imageio-ffmpeg`) and run `./presentation/render_video.ps1`. The narration uses Windows' built-in text-to-speech and the complete text is provided in `presentation/narration.json` for review or re-recording.
