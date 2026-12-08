#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

__attribute__((used)) const char gpgpusim_cuda_version_marker[] = "libcudart_vanadis.a.12";

#ifndef STAGE_ID
#define STAGE_ID "gpu_stage"
#endif
#ifndef STAGE_KIND
#define STAGE_KIND 1
#endif
#ifndef HIDDEN_SIZE
#define HIDDEN_SIZE 512
#endif
#ifndef INTERMEDIATE_SIZE
#define INTERMEDIATE_SIZE 2048
#endif
#ifndef LAYER_REPEATS
#define LAYER_REPEATS 1
#endif
#ifndef SEQ_LEN
#define SEQ_LEN 1
#endif
#ifndef HEADS
#define HEADS 8
#endif
#ifndef KV_HEADS
#define KV_HEADS 2
#endif
#ifndef VOCAB_SIZE
#define VOCAB_SIZE 4096
#endif
#ifndef BLOCKS
#define BLOCKS 64
#endif
#ifndef TILE_ITERS
#define TILE_ITERS 64
#endif
#ifndef EXTRA_LAUNCHES
#define EXTRA_LAUNCHES 1
#endif
#ifndef WORKSET_SCALE
#define WORKSET_SCALE 1
#endif

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::fprintf(stderr, "cuda error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
    std::exit(1); }} while (0)

__global__ void dense_proxy(float* out, const float* a, const float* b,
                            int n, int k, int logical_k, float bias) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float acc = bias + static_cast<float>((idx & 7) - 3) * 0.001f;
    #pragma unroll 1
    for (int i = 0; i < logical_k; ++i) {
        const int ai = (idx + i * 17) % k;
        const int bi = (idx * 7 + i * 13) % k;
        acc = fmaf(a[ai], b[bi], acc);
    }
    out[idx] = acc;
}

__global__ void pointwise_proxy(float* x, int n, int iters, float scale) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = x[idx];
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        float gate = 1.0f / (1.0f + fabsf(v) * 0.125f);
        v = fmaf(v, gate, scale);
        v = v * 0.997f + 0.003f;
    }
    x[idx] = v;
}

__global__ void softmax_reduce_proxy(float* out, const float* in, int n, int width) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    extern __shared__ float smem[];
    float local = -1.0e20f;
    for (int i = tid; i < width; i += blockDim.x) {
        local = fmaxf(local, in[(row * width + i) % n]);
    }
    smem[tid] = local;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] = fmaxf(smem[tid], smem[tid + s]);
        __syncthreads();
    }
    const float maxv = smem[0];
    local = 0.0f;
    for (int i = tid; i < width; i += blockDim.x) {
        local += expf(in[(row * width + i) % n] - maxv);
    }
    smem[tid] = local;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    if (tid == 0) out[row % n] = smem[0];
}

__global__ void stencil_proxy(float* out, const float* in, int n, int radius, int iters) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = in[idx];
    #pragma unroll 1
    for (int t = 0; t < iters; ++t) {
        float acc = v;
        for (int r = 1; r <= radius; ++r) {
            acc += 0.125f * in[(idx + r) % n];
            acc += 0.125f * in[(idx + n - r) % n];
        }
        v = acc * 0.5f;
    }
    out[idx] = v;
}

static int ceil_div(int a, int b) { return (a + b - 1) / b; }

static void launch_dense(float* x, float* y, float* w, int n, int k, int logical_k, int launches) {
    const int threads = 128;
    const int grid = ceil_div(n, threads);
    for (int i = 0; i < launches; ++i) {
        dense_proxy<<<grid, threads>>>(y, x, w, n, k, logical_k, 0.01f * i);
        pointwise_proxy<<<grid, threads>>>(y, n, std::max(1, TILE_ITERS / 8), 0.001f * i);
        std::swap(x, y);
    }
}

static void run_bootstrap(float* x, float* y, float* w, int n, int k) {
    launch_dense(x, y, w, n, k, std::max(8, HIDDEN_SIZE / 32), std::max(1, EXTRA_LAUNCHES));
    stencil_proxy<<<ceil_div(n, 128), 128>>>(y, x, n, 2, std::max(1, TILE_ITERS / 16));
}

static void run_decoder_group(float* x, float* y, float* w, int n, int k) {
    const int rows = std::max(1, std::min(256, SEQ_LEN * HEADS));
    for (int l = 0; l < LAYER_REPEATS; ++l) {
        launch_dense(x, y, w, n, k, std::max(16, HIDDEN_SIZE / 16), 3); // Q,K,V projections
        dense_proxy<<<ceil_div(n, 128), 128>>>(y, x, w, n, k, std::max(8, (SEQ_LEN * HIDDEN_SIZE) / 128), 0.2f);
        softmax_reduce_proxy<<<rows, 128, 128 * sizeof(float)>>>(y, x, n, std::max(8, SEQ_LEN));
        launch_dense(y, x, w, n, k, std::max(16, HIDDEN_SIZE / 16), 1); // attention output
        launch_dense(x, y, w, n, k, std::max(32, INTERMEDIATE_SIZE / 32), 2); // gate/up
        pointwise_proxy<<<ceil_div(n, 128), 128>>>(y, n, std::max(2, TILE_ITERS / 4), 0.02f);
        launch_dense(y, x, w, n, k, std::max(32, HIDDEN_SIZE / 16), 1); // down projection
    }
}

static void run_logits_tail(float* x, float* y, float* w, int n, int k) {
    launch_dense(x, y, w, n, k, std::max(32, HIDDEN_SIZE / 16), 1);
    dense_proxy<<<ceil_div(n, 128), 128>>>(x, y, w, n, k, std::max(64, VOCAB_SIZE / 2048), 0.4f);
    softmax_reduce_proxy<<<std::max(1, std::min(256, VOCAB_SIZE / 512)), 128, 128 * sizeof(float)>>>(y, x, n, 256);
}

static void run_vision(float* x, float* y, float* w, int n, int k) {
    for (int b = 0; b < LAYER_REPEATS; ++b) {
        stencil_proxy<<<ceil_div(n, 128), 128>>>(y, x, n, 4, std::max(1, TILE_ITERS / 8));
        launch_dense(y, x, w, n, k, std::max(16, HIDDEN_SIZE / 24), 2);
        softmax_reduce_proxy<<<std::max(1, std::min(196, SEQ_LEN)), 128, 128 * sizeof(float)>>>(x, y, n, std::max(16, SEQ_LEN));
        launch_dense(x, y, w, n, k, std::max(16, INTERMEDIATE_SIZE / 48), 1);
        std::swap(x, y);
    }
}

static void run_projector(float* x, float* y, float* w, int n, int k) {
    launch_dense(x, y, w, n, k, std::max(32, HIDDEN_SIZE / 8), std::max(2, EXTRA_LAUNCHES));
    pointwise_proxy<<<ceil_div(n, 128), 128>>>(y, n, std::max(4, TILE_ITERS / 2), 0.03f);
}

static void run_fusion(float* x, float* y, float* w, int n, int k) {
    for (int i = 0; i < std::max(1, LAYER_REPEATS); ++i) {
        stencil_proxy<<<ceil_div(n, 128), 128>>>(y, x, n, 3, std::max(2, TILE_ITERS / 8));
        softmax_reduce_proxy<<<std::max(1, std::min(256, SEQ_LEN)), 128, 128 * sizeof(float)>>>(y, x, n, std::max(16, SEQ_LEN));
        launch_dense(y, x, w, n, k, std::max(16, HIDDEN_SIZE / 12), 2);
    }
}

int main() {
    const int physical_hidden = std::min(512, std::max(64, HIDDEN_SIZE / 4));
    const int n = std::max(1024, std::min(1 << 20, BLOCKS * physical_hidden * std::max(1, WORKSET_SCALE)));
    const int k = std::max(256, std::min(1 << 18, physical_hidden * 4));
    float *x = nullptr, *y = nullptr, *w = nullptr;
    CK(cudaMalloc(&x, static_cast<size_t>(n) * sizeof(float)));
    CK(cudaMalloc(&y, static_cast<size_t>(n) * sizeof(float)));
    CK(cudaMalloc(&w, static_cast<size_t>(k) * sizeof(float)));
    CK(cudaMemset(x, 1, static_cast<size_t>(n) * sizeof(float)));
    CK(cudaMemset(y, 0, static_cast<size_t>(n) * sizeof(float)));
    CK(cudaMemset(w, 2, static_cast<size_t>(k) * sizeof(float)));

    if (STAGE_KIND == 0) run_bootstrap(x, y, w, n, k);
    else if (STAGE_KIND == 1) run_decoder_group(x, y, w, n, k);
    else if (STAGE_KIND == 2) run_logits_tail(x, y, w, n, k);
    else if (STAGE_KIND == 3) run_vision(x, y, w, n, k);
    else if (STAGE_KIND == 4) run_projector(x, y, w, n, k);
    else if (STAGE_KIND == 5) run_logits_tail(x, y, w, n, k);
    else if (STAGE_KIND == 6) run_fusion(x, y, w, n, k);
    else run_decoder_group(x, y, w, n, k);

    CK(cudaDeviceSynchronize());
    std::printf("stage_id=%s\n", STAGE_ID);
    cudaFree(x); cudaFree(y); cudaFree(w);
    return 0;
}
