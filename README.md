# CUDA Image Processing

GPU image-processing kernels and performance tuning from my GPU Architecture and Programming course (ECE 455/555) at George Mason University, Spring 2025.

| Folder | What it does |
|---|---|
| `lab4-grid-lines` | Draws a configurable grid over a BMP image |
| `project2-brightening` | Three versions of a distance-based image brightening kernel |
| `project3-object-detection` | Embeds an object in an image, finds red-dominant regions and draws a bounding box |

Much of the program structure builds on example code from Tolga Soyata, *GPU Parallel Program Development Using CUDA* (CRC Press, 2018). My thread-divergence lab modified the textbook's `imflipGCM.cu`; its results are listed below, but that code is not included.

## Measured results

Times are from my runs on the university's Hopper cluster.

**Reducing thread divergence (NVIDIA A100 MIG 1g.10gb)**

| Operation | Before | After |
|---|---|---|
| Vertical flip | 15.08 ms | 7.47 ms |
| Horizontal flip | 15.80 ms | 9.22 ms |
| Pixel copy | 10.69 ms | 9.57 ms |

**Tuning threads per block (A100, textbook shared-memory 5×5 Gaussian kernel `GaussKernel6` from `imedgeGCM.cu`, not included here)**

| Threads per block | Runtime |
|---|---|
| 32 | 54.67 ms |
| 128 | 16.45 ms |
| 256 | 10.06 ms |
| 512 | 6.84 ms |
| 1024 | 7.47 ms |

**Image brightening, 7918×5376 image (ms)**

| Threads per block | Basic | Optimized | Block multipliers |
|---|---|---|---|
| 32 | 17.91 | 19.55 | 13.11 |
| 64 | 16.37 | 9.39 | 9.26 |
| 128 | 16.75 | 10.35 | 9.71 |
| 256 | 8.57 | 8.23 | 7.48 |
| 512 | 16.34 | 9.29 | 8.29 |
| 1024 | 11.19 | 11.71 | 7.24 |

## Build

Requires an NVIDIA GPU and `nvcc`; Project 3 also needs `libpng`. Run `make` in a project folder. Test images are not included.
