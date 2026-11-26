# Execution evidence

This evidence was produced on an NVIDIA GeForce GTX 1650 with CUDA 13.5 and 256 synthetic 128×128 PGM images (seed 2026).

- `run.log`: compiler/run output, CUDA kernel timings, and verification summary.
- `gpu_info.txt`: GPU and driver information from `nvidia-smi`.
- `verification.json`: exact pixel mismatch counts for each operation.
- `benchmark.csv`: CUDA kernel event timings and vectorized NumPy reference timings.
- `contact_sheet.png`: input and processed results for two representative images.
- `output-results.zip`: all generated per-image outputs and `image_metrics.csv`.

The kernel timing values exclude disk I/O and host-device transfers. The verification script checks every output image against an independent NumPy implementation.
