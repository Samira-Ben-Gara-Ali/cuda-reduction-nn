# CUDA Parallel Reduction: Neural Network Forward Pass on GPU

Step-by-step optimization of a **parallel sum reduction** in CUDA, used to compute the hidden layer of a neural network with 8,192 inputs and 8,192 sigmoid neurons.

Seven kernels, from a naive tree reduction to an optimized one, each checked against a CPU reference and timed on an **NVIDIA RTX 3050 (Ampere)**.

**Result:** GPU time went from **22.83 ms to 2.74 ms (8.3× faster)**. The final kernel is limited by memory bandwidth.

> Academic project for the HW/SW Codesign course at INSAT (2025/26), Lab 2: CUDA Programming.

---

## Problem

```
x  : input vector              (8192)
W  : weight matrix             (8192 × 8192)
h_j = sigmoid( Σ_i x_i · W_i,j )      for j = 0 … 8191
```

As the lab requires, the work is split in two steps:

| Step | Where | What |
|---|---|---|
| 1 | CPU | element-wise products `M[j][i] = x[i] · W[i][j]` (67 M floats, 268 MB) |
| 2 | GPU | **8,192 independent sum reductions** of 8,192 values each, then sigmoid |

Step 2 is the focus. CUDA has no barrier across the whole grid, so each reduction runs in **two kernel launches**:

```
pass 1 : grid = 8192 × CHUNKS blocks   → each block reduces one chunk of a row → partial sums
pass 2 : grid = 8192 blocks            → each block reduces one row's partials → sigmoid → h[j]
```

## Optimizations

| Kernel | Technique | What it fixes |
|---|---|---|
| **K1** | Interleaved addressing, `if (tid % (2*s) == 0)` | Baseline: highly divergent warps, slow `%` operator |
| **K2** | Interleaved addressing, `index = 2*s*tid` | Active threads are contiguous, so no divergence inside active warps |
| **K3** | Sequential addressing, `if (tid < s)` with decreasing stride | Removes shared-memory **bank conflicts** |
| **K4** | First add during global load | Half as many blocks, no thread idle in the first step |
| **K5** | Unrolled last warp | No `__syncthreads()` or loop overhead once only 32 threads remain |
| **K6** | Completely unrolled (block size as a C++ template parameter) | All loop and branch logic resolved at compile time |
| **K7** | Multiple elements per thread (algorithm cascading) | Each thread sums 8 values in registers before the tree reduction: fewer blocks, better latency hiding |

## Results

NVIDIA RTX 3050 (Ampere, sm_86), `BLOCK_SIZE = 128`, GPU time for both passes averaged over 20 runs. Host↔device transfers are not included.

| Kernel | Time (ms) | Effective bandwidth (GB/s) | Step speedup | Total speedup |
|---|---:|---:|---:|---:|
| K1: naive | 22.832 | 11.8 | – | 1.00× |
| K2: non-divergent | 6.363 | 42.2 | 3.59× | 3.59× |
| K3: sequential addressing | 4.367 | 61.5 | 1.46× | 5.23× |
| K4: first add during load | 2.834 | 94.7 | 1.54× | 8.06× |
| K5: unrolled last warp | 2.817 | 95.3 | 1.01× | 8.11× |
| K6: completely unrolled | 2.758 | 97.3 | 1.02× | 8.28× |
| K7: multiple elements / thread | **2.744** | **97.8** | 1.01× | **8.32×** |

Effective bandwidth = bytes read ÷ time (the 268 MB matrix dominates).

### Analysis

- **The largest gains come from how threads access memory** (K1→K4: 8×). Removing warp divergence is the single biggest step (3.6×), followed by removing bank conflicts and idle threads.
- **K5–K7 change little** (about 3% together). After K4, the kernel reads at a steady ~95 GB/s: it has become **memory-bound**, so cutting instruction overhead (unrolling) no longer pays off. This differs from the original NVIDIA study (G80 GPU), where unrolling gave 2.5×. The remaining gap to the GPU's theoretical peak bandwidth (printed by the benchmark) is the target of the next steps below.
- **Block size 128** was chosen by measurement (64: 28.3 ms, 128: 22.8 ms, 256: 25.2 ms with the naive kernel). It balances warps per block (occupancy) against the number of divergent reduction steps.

## Correctness

Each kernel is checked against a **CPU reference computed in double precision** (max absolute error < 1e-4 on all 8,192 neurons).

The inputs are random, not all ones. With every weight equal to 1, each sum is 8,192 and `sigmoid(8192) = 1.0`, so a kernel that adds the wrong values still passes. This weaker test hid a real bug in an earlier version: pass 2 read 128 values where only 64 partial sums existed.

Since Volta, threads of a warp are no longer guaranteed to run in lockstep. The warp-level reduction therefore uses `__syncwarp()` between steps instead of relying on `volatile` alone.

## Build and run

Requires the CUDA Toolkit (11.0+) and an NVIDIA GPU.

```bash
make            # nvcc -O3 -arch=native
make run
```

or directly:

```bash
nvcc -O3 -arch=native -o reduction_benchmark src/reduction_benchmark.cu
./reduction_benchmark
```

On Windows (Visual Studio + CUDA), compile `src/reduction_benchmark.cu` the same way from the *x64 Native Tools* prompt.

## Repository layout

```
├── src/reduction_benchmark.cu   # all 7 kernels + benchmark harness + CPU reference
├── results/                     # raw benchmark output
├── docs/report_fr.pdf           # full report (French): analysis, diagrams, measurements
├── Makefile
└── README.md
```

## Possible next steps

- Warp-shuffle reduction (`__shfl_down_sync`) instead of shared memory for the last warp
- One block per neuron (no second pass), since a row of 8,192 elements fits one block with cascading
- Vectorized `float4` loads, and profiling with Nsight Compute to compare against the bandwidth roofline

## References

- M. Harris, [*Optimizing Parallel Reduction in CUDA*](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf), NVIDIA
- NVIDIA, [*Using CUDA Warp-Level Primitives*](https://developer.nvidia.com/blog/using-cuda-warp-level-primitives/)

## Author

**Samira Ben Gara Ali**, INSAT
