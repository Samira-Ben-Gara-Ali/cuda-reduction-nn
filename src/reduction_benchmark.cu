// =============================================================================
// reduction_benchmark.cu
//
// Forward pass of a single-hidden-layer neural network on GPU
// (8192 inputs -> 8192 sigmoid neurons), built around an optimized
// parallel SUM REDUCTION in CUDA.
//
//   Step 1 (CPU): M[j][i] = x[i] * W[i][j]          (8192 x 8192 floats)
//   Step 2 (GPU): h[j]    = sigmoid( sum_i M[j][i] ) (one reduction per neuron)
//
// Seven kernels, from naive to optimized (after M. Harris, "Optimizing
// Parallel Reduction in CUDA", NVIDIA):
//   K1  interleaved addressing, divergent branch (tid % 2s)      -- baseline
//   K2  interleaved addressing, non-divergent (index = 2*s*tid)
//   K3  sequential addressing (no shared-memory bank conflicts)
//   K4  first add during global load (2 elements per thread)
//   K5  unrolled last warp (no __syncthreads for the last 32 threads)
//   K6  completely unrolled reduction (template on block size)
//   K7  multiple elements per thread (algorithm cascading)
//
// Every kernel runs in two passes (CUDA has no grid-wide barrier):
//   pass 1: each block reduces one chunk of one neuron row -> partial sums
//   pass 2: one block per neuron reduces its partial sums and applies sigmoid
//
// Build:  nvcc -O3 -arch=native -o reduction_benchmark src/reduction_benchmark.cu
//         (or: make)
// =============================================================================

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

// -----------------------------------------------------------------------------
// Problem size and launch configuration
// -----------------------------------------------------------------------------
#define N          8192
#define BLOCK_SIZE 128
#define COUNT      20          // timed iterations per kernel

// Blocks (chunks) per neuron row in pass 1
#define CHUNKS_1   (N / BLOCK_SIZE)          // 64 : K1-K3, 1 element / thread
#define CHUNKS_2   (N / (2 * BLOCK_SIZE))    // 32 : K4-K6, 2 elements / thread
#define CHUNKS_7   8                         //  8 : K7,    8 elements / thread

static_assert(CHUNKS_1 <= BLOCK_SIZE, "pass 2 needs CHUNKS <= BLOCK_SIZE");
static_assert(N % (2 * BLOCK_SIZE * CHUNKS_7) == 0, "K7 grid must tile the row");

#define TOL 1e-4f

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t e_ = (call);                                              \
        if (e_ != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(e_));                                  \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Writes the block result: a partial sum (pass 1) or sigmoid(sum) (pass 2).
__device__ __forceinline__ void write_result(float* out, float v, int last,
                                             int neuron, int chunk, int chunks) {
    if (last) out[neuron] = sigmoid_f(v);
    else      out[neuron * chunks + chunk] = v;
}

// Pass-2 load: one block per neuron; threads beyond the number of partial
// sums load 0 so they do not read the next neuron's partials.
__device__ __forceinline__ float load_partial(const float* in, int neuron,
                                              int tid, int chunks) {
    return (tid < chunks) ? in[neuron * chunks + tid] : 0.0f;
}

// Last-warp reduction. Since Volta, threads of a warp are no longer
// guaranteed to run in lockstep, so the classic "volatile only" version is
// unsafe: each step reads into a register, then __syncwarp() orders the
// shared-memory writes.
__device__ __forceinline__ void warpReduce(volatile float* s, int tid) {
    float v = s[tid];
    v += s[tid + 32]; __syncwarp(); s[tid] = v; __syncwarp();
    v += s[tid + 16]; __syncwarp(); s[tid] = v; __syncwarp();
    v += s[tid +  8]; __syncwarp(); s[tid] = v; __syncwarp();
    v += s[tid +  4]; __syncwarp(); s[tid] = v; __syncwarp();
    v += s[tid +  2]; __syncwarp(); s[tid] = v; __syncwarp();
    v += s[tid +  1]; __syncwarp(); s[tid] = v;
}

// =============================================================================
// K1 -- naive: interleaved addressing with divergent branch
// =============================================================================
__global__ void reduce_k1(const float* in, float* out, int last) {
    __shared__ float s[BLOCK_SIZE];
    int tid = threadIdx.x, neuron, chunk = 0;
    if (!last) {
        neuron = blockIdx.x / CHUNKS_1;  chunk = blockIdx.x % CHUNKS_1;
        s[tid] = in[neuron * N + chunk * BLOCK_SIZE + tid];
    } else {
        neuron = blockIdx.x;
        s[tid] = load_partial(in, neuron, tid, CHUNKS_1);
    }
    __syncthreads();

    for (unsigned int stride = 1; stride < blockDim.x; stride *= 2) {
        if (tid % (2 * stride) == 0)               // divergent inside each warp
            s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) write_result(out, s[0], last, neuron, chunk, CHUNKS_1);
}

// =============================================================================
// K2 -- interleaved addressing, non-divergent branch (bank conflicts remain)
// =============================================================================
__global__ void reduce_k2(const float* in, float* out, int last) {
    __shared__ float s[BLOCK_SIZE];
    int tid = threadIdx.x, neuron, chunk = 0;
    if (!last) {
        neuron = blockIdx.x / CHUNKS_1;  chunk = blockIdx.x % CHUNKS_1;
        s[tid] = in[neuron * N + chunk * BLOCK_SIZE + tid];
    } else {
        neuron = blockIdx.x;
        s[tid] = load_partial(in, neuron, tid, CHUNKS_1);
    }
    __syncthreads();

    for (unsigned int stride = 1; stride < blockDim.x; stride *= 2) {
        unsigned int index = 2 * stride * tid;     // active threads are contiguous
        if (index < blockDim.x)
            s[index] += s[index + stride];
        __syncthreads();
    }
    if (tid == 0) write_result(out, s[0], last, neuron, chunk, CHUNKS_1);
}

// =============================================================================
// K3 -- sequential addressing (conflict-free shared memory accesses)
// =============================================================================
__global__ void reduce_k3(const float* in, float* out, int last) {
    __shared__ float s[BLOCK_SIZE];
    int tid = threadIdx.x, neuron, chunk = 0;
    if (!last) {
        neuron = blockIdx.x / CHUNKS_1;  chunk = blockIdx.x % CHUNKS_1;
        s[tid] = in[neuron * N + chunk * BLOCK_SIZE + tid];
    } else {
        neuron = blockIdx.x;
        s[tid] = load_partial(in, neuron, tid, CHUNKS_1);
    }
    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride)
            s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) write_result(out, s[0], last, neuron, chunk, CHUNKS_1);
}

// =============================================================================
// K4 -- first add during global load: half as many blocks, no idle thread
//       during the first step
// =============================================================================
__global__ void reduce_k4(const float* in, float* out, int last) {
    __shared__ float s[BLOCK_SIZE];
    int tid = threadIdx.x, neuron, chunk = 0;
    if (!last) {
        neuron = blockIdx.x / CHUNKS_2;  chunk = blockIdx.x % CHUNKS_2;
        int i = neuron * N + chunk * (2 * BLOCK_SIZE) + tid;
        s[tid] = in[i] + in[i + BLOCK_SIZE];
    } else {
        neuron = blockIdx.x;
        s[tid] = load_partial(in, neuron, tid, CHUNKS_2);
    }
    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride)
            s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) write_result(out, s[0], last, neuron, chunk, CHUNKS_2);
}

// =============================================================================
// K5 -- K4 + unrolled last warp
// =============================================================================
__global__ void reduce_k5(const float* in, float* out, int last) {
    __shared__ float s[BLOCK_SIZE];
    int tid = threadIdx.x, neuron, chunk = 0;
    if (!last) {
        neuron = blockIdx.x / CHUNKS_2;  chunk = blockIdx.x % CHUNKS_2;
        int i = neuron * N + chunk * (2 * BLOCK_SIZE) + tid;
        s[tid] = in[i] + in[i + BLOCK_SIZE];
    } else {
        neuron = blockIdx.x;
        s[tid] = load_partial(in, neuron, tid, CHUNKS_2);
    }
    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride > 32; stride >>= 1) {
        if (tid < stride)
            s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid < 32) warpReduce(s, tid);
    if (tid == 0) write_result(out, s[0], last, neuron, chunk, CHUNKS_2);
}

// =============================================================================
// K6 -- completely unrolled: block size is a template parameter, so every
//       "if (blockSize >= ...)" is resolved at compile time
// =============================================================================
template <unsigned int blockSize>
__device__ __forceinline__ void blockReduce(float* s, int tid) {
    if (blockSize >= 1024) { if (tid < 512) s[tid] += s[tid + 512]; __syncthreads(); }
    if (blockSize >=  512) { if (tid < 256) s[tid] += s[tid + 256]; __syncthreads(); }
    if (blockSize >=  256) { if (tid < 128) s[tid] += s[tid + 128]; __syncthreads(); }
    if (blockSize >=  128) { if (tid <  64) s[tid] += s[tid +  64]; __syncthreads(); }
    if (tid < 32) warpReduce(s, tid);
}

template <unsigned int blockSize>
__global__ void reduce_k6(const float* in, float* out, int last) {
    __shared__ float s[blockSize];
    int tid = threadIdx.x, neuron, chunk = 0;
    if (!last) {
        neuron = blockIdx.x / CHUNKS_2;  chunk = blockIdx.x % CHUNKS_2;
        int i = neuron * N + chunk * (2 * blockSize) + tid;
        s[tid] = in[i] + in[i + blockSize];
    } else {
        neuron = blockIdx.x;
        s[tid] = load_partial(in, neuron, tid, CHUNKS_2);
    }
    __syncthreads();

    blockReduce<blockSize>(s, tid);
    if (tid == 0) write_result(out, s[0], last, neuron, chunk, CHUNKS_2);
}

// =============================================================================
// K7 -- multiple elements per thread (algorithm cascading)
//       Only CHUNKS_7 = 8 blocks per neuron: each thread first accumulates
//       N / (BLOCK_SIZE * CHUNKS_7) = 8 elements in a register (coalesced
//       stride loop), then the block runs the unrolled tree reduction.
// =============================================================================
template <unsigned int blockSize>
__global__ void reduce_k7(const float* in, float* out, int last) {
    __shared__ float s[blockSize];
    int tid = threadIdx.x, neuron, chunk = 0;
    if (!last) {
        neuron = blockIdx.x / CHUNKS_7;  chunk = blockIdx.x % CHUNKS_7;
        const float* row = in + (size_t)neuron * N;
        const unsigned int stride = 2 * blockSize * CHUNKS_7;
        float sum = 0.0f;
        for (unsigned int i = chunk * 2 * blockSize + tid; i < N; i += stride)
            sum += row[i] + row[i + blockSize];
        s[tid] = sum;
    } else {
        neuron = blockIdx.x;
        s[tid] = load_partial(in, neuron, tid, CHUNKS_7);
    }
    __syncthreads();

    blockReduce<blockSize>(s, tid);
    if (tid == 0) write_result(out, s[0], last, neuron, chunk, CHUNKS_7);
}

// =============================================================================
// Host side
// =============================================================================
typedef void (*LaunchFn)(const float* d_mult, float* d_partial, float* d_hidden);

#define TWO_PASS(kernel, chunks)                                              \
    kernel<<<N * (chunks), BLOCK_SIZE>>>(dm, dp, 0);                          \
    kernel<<<N, BLOCK_SIZE>>>(dp, dh, 1);

void run_k1(const float* dm, float* dp, float* dh) { TWO_PASS(reduce_k1, CHUNKS_1) }
void run_k2(const float* dm, float* dp, float* dh) { TWO_PASS(reduce_k2, CHUNKS_1) }
void run_k3(const float* dm, float* dp, float* dh) { TWO_PASS(reduce_k3, CHUNKS_1) }
void run_k4(const float* dm, float* dp, float* dh) { TWO_PASS(reduce_k4, CHUNKS_2) }
void run_k5(const float* dm, float* dp, float* dh) { TWO_PASS(reduce_k5, CHUNKS_2) }
void run_k6(const float* dm, float* dp, float* dh) { TWO_PASS(reduce_k6<BLOCK_SIZE>, CHUNKS_2) }
void run_k7(const float* dm, float* dp, float* dh) { TWO_PASS(reduce_k7<BLOCK_SIZE>, CHUNKS_7) }

struct Kernel { const char* name; const char* technique; LaunchFn fn; int chunks; };

static const Kernel KERNELS[] = {
    {"K1", "naive (divergent branch)",          run_k1, CHUNKS_1},
    {"K2", "interleaved, non-divergent",        run_k2, CHUNKS_1},
    {"K3", "sequential addressing",             run_k3, CHUNKS_1},
    {"K4", "first add during load",             run_k4, CHUNKS_2},
    {"K5", "unrolled last warp",                run_k5, CHUNKS_2},
    {"K6", "completely unrolled (template)",    run_k6, CHUNKS_2},
    {"K7", "multiple elements / thread",        run_k7, CHUNKS_7},
};
static const int NUM_KERNELS = sizeof(KERNELS) / sizeof(KERNELS[0]);

// Deterministic pseudo-random values in [-1, 1]
static float frand(unsigned int* state) {
    *state = *state * 1664525u + 1013904223u;
    return (float)((*state >> 8) & 0xFFFFFF) / 8388607.5f - 1.0f;
}

int main() {
    int dev = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    int mem_clock_khz = 0, bus_width_bits = 0;
    cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, dev);
    double peak_gbs = 2.0 * mem_clock_khz * 1e3 * (bus_width_bits / 8.0) / 1e9;

    printf("GPU            : %s (SM %d.%d, %d SMs)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    if (peak_gbs > 0)
        printf("Peak bandwidth : %.1f GB/s (theoretical, approx.)\n", peak_gbs);
    printf("Problem        : %d neurons x %d inputs, BLOCK_SIZE=%d, %d timed runs\n\n",
           N, N, BLOCK_SIZE, COUNT);

    // ---- Step 1 on CPU: element-wise products M[j][i] = x[i] * W[i][j] ----
    // Random weights (instead of all ones) keep the sums in the non-saturated
    // range of the sigmoid, so the correctness check really tests the sums.
    const size_t NN = (size_t)N * N;
    float*  h_x      = (float*)malloc(N * sizeof(float));
    float*  h_w      = (float*)malloc(NN * sizeof(float));
    float*  h_mult   = (float*)malloc(NN * sizeof(float));
    float*  h_hidden = (float*)malloc(N * sizeof(float));
    double* h_ref    = (double*)malloc(N * sizeof(double));
    if (!h_x || !h_w || !h_mult || !h_hidden || !h_ref) {
        fprintf(stderr, "host malloc failed\n");
        return EXIT_FAILURE;
    }

    unsigned int seed = 42;
    for (int i = 0; i < N; i++) h_x[i] = frand(&seed);
    for (size_t k = 0; k < NN; k++) h_w[k] = frand(&seed) / 64.0f;

    for (int j = 0; j < N; j++) {
        double acc = 0.0;
        for (int i = 0; i < N; i++) {
            float m = h_x[i] * h_w[(size_t)i * N + j];
            h_mult[(size_t)j * N + i] = m;
            acc += m;
        }
        h_ref[j] = 1.0 / (1.0 + exp(-acc));            // CPU reference
    }
    free(h_w);

    // ---- Device buffers: M is copied once, kernels only read it ----
    float *d_mult, *d_partial, *d_hidden;
    CUDA_CHECK(cudaMalloc(&d_mult, NN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_partial, (size_t)N * CHUNKS_1 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hidden, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_mult, h_mult, NN * sizeof(float), cudaMemcpyHostToDevice));

    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));

    float ms[NUM_KERNELS];

    printf("%-4s %-32s %-5s %10s %10s %9s %9s\n",
           "", "Technique", "Check", "Time (ms)", "GB/s", "Step x", "Total x");
    printf("------------------------------------------------------------------------------------\n");

    for (int k = 0; k < NUM_KERNELS; k++) {
        const Kernel& K = KERNELS[k];

        CUDA_CHECK(cudaMemset(d_hidden, 0, N * sizeof(float)));
        K.fn(d_mult, d_partial, d_hidden);                     // warm-up
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        // Correctness vs. CPU reference
        CUDA_CHECK(cudaMemcpy(h_hidden, d_hidden, N * sizeof(float), cudaMemcpyDeviceToHost));
        double max_err = 0.0;
        for (int j = 0; j < N; j++)
            max_err = fmax(max_err, fabs((double)h_hidden[j] - h_ref[j]));
        bool ok = max_err < TOL;

        // Timing (GPU time only: both passes, no host<->device transfer)
        CUDA_CHECK(cudaEventRecord(t0));
        for (int it = 0; it < COUNT; it++) K.fn(d_mult, d_partial, d_hidden);
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        CUDA_CHECK(cudaGetLastError());
        float total = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&total, t0, t1));
        ms[k] = total / COUNT;

        // Effective bandwidth: bytes read by pass 1 + pass 2, plus writes
        double bytes = (NN + 2.0 * N * K.chunks + N) * sizeof(float);
        double gbs = bytes / (ms[k] * 1e-3) / 1e9;

        printf("%-4s %-32s %-5s %10.3f %10.1f %8.2fx %8.2fx\n",
               K.name, K.technique, ok ? "PASS" : "FAIL", ms[k], gbs,
               k ? ms[k - 1] / ms[k] : 1.0, ms[0] / ms[k]);
        if (!ok) fprintf(stderr, "  %s: max |error| = %.3e\n", K.name, max_err);
    }

    printf("------------------------------------------------------------------------------------\n");
    printf("Best: %s -> %.2fx faster than the naive kernel (%.3f ms -> %.3f ms)\n",
           KERNELS[NUM_KERNELS - 1].name, ms[0] / ms[NUM_KERNELS - 1],
           ms[0], ms[NUM_KERNELS - 1]);

    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    CUDA_CHECK(cudaFree(d_mult));
    CUDA_CHECK(cudaFree(d_partial));
    CUDA_CHECK(cudaFree(d_hidden));
    free(h_x); free(h_mult); free(h_hidden); free(h_ref);
    return 0;
}
