#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "cuda_check.cuh"

namespace qwen2 {

enum class Phase { kPrefill, kDecode };
enum class StageKind { kBootstrap, kDecoder, kLogits };

struct ModelConfig {
    int hidden_size;
    int intermediate_size;
    int num_heads;
    int num_kv_heads;
    int head_dim;
    int vocab_size;
    int num_layers;
    float rms_eps;
};

struct StagePlan {
    const char* stage_id;
    StageKind kind;
    Phase phase;
    int layer_start;
    int layer_count;
    int attn_len;   // keys attended in this infer_step (past_len + 1)
    int past_len;   // cached KV length before this step
    int token_id;
    int position_id;
    int work_repeat; // scale long prefill sequences for OpenVLA-style forwards
};

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

__device__ inline float silu(float x) { return x / (1.0f + expf(-x)); }

__global__ void rmsnorm_kernel(float* out, const float* in, const float* weight, int hidden,
                               float eps) {
    const int tid = threadIdx.x;
    extern __shared__ float smem[];
    float* scratch = smem;

    float sum = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = in[i];
        sum += v * v;
    }
    scratch[tid] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            scratch[tid] += scratch[tid + stride];
        }
        __syncthreads();
    }
    const float inv_rms = rsqrtf(scratch[0] / static_cast<float>(hidden) + eps);
    for (int i = tid; i < hidden; i += blockDim.x) {
        out[i] = in[i] * inv_rms * weight[i];
    }
}

__global__ void embed_lookup_kernel(float* hidden, const float* embed_table, int token_id,
                                    int hidden_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hidden_size) return;
    hidden[idx] = embed_table[token_id * hidden_size + idx];
}

__global__ void rope_apply_kernel(float* q, float* k, int num_heads, int num_kv_heads,
                                  int head_dim, int attn_len, int position_offset, float theta) {
    const int head = blockIdx.x;
    const int is_q = head < num_heads;
    const int kv_head = is_q ? (head * num_kv_heads / num_heads) : (head - num_heads);
    if (is_q && head >= num_heads) return;
    if (!is_q && kv_head >= num_kv_heads) return;

    float* vec = is_q ? q + head * head_dim : k + kv_head * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const int pair = d / 2;
        const float inv_freq = powf(theta, -2.0f * pair / static_cast<float>(head_dim));
        const float angle = position_offset * inv_freq;
        const float cosv = cosf(angle);
        const float sinv = sinf(angle);
        const float x0 = vec[d & ~1];
        const float x1 = vec[d | 1];
        if ((d & 1) == 0) {
            vec[d] = x0 * cosv - x1 * sinv;
        } else {
            vec[d] = x0 * sinv + x1 * cosv;
        }
    }
}

__global__ void matvec_kernel(float* y, const float* x, const float* w, int in_dim, int out_dim) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= out_dim) return;
    float acc = 0.0f;
    for (int k = 0; k < in_dim; ++k) {
        acc = fmaf(w[row * in_dim + k], x[k], acc);
    }
    y[row] = acc;
}

__global__ void add_kernel(float* dst, const float* src, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] += src[idx];
}

__global__ void copy_kernel(float* dst, const float* src, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] = src[idx];
}

__global__ void attention_decode_kernel(float* attn_out, const float* q, const float* k_cache,
                                        const float* v_cache, int num_heads, int num_kv_heads,
                                        int head_dim, int attn_len) {
    const int head = blockIdx.x;
    if (head >= num_heads) return;
    const int kv_head = head * num_kv_heads / num_heads;
    extern __shared__ float smem[];
    float* scores = smem;
    float* weights = smem + attn_len;

    float max_score = -1.0e20f;
    for (int t = threadIdx.x; t < attn_len; t += blockDim.x) {
        float dot = 0.0f;
        const float* k_t = k_cache + (static_cast<size_t>(t) * num_kv_heads + kv_head) * head_dim;
        for (int d = 0; d < head_dim; ++d) {
            dot = fmaf(q[head * head_dim + d], k_t[d], dot);
        }
        dot /= sqrtf(static_cast<float>(head_dim));
        scores[t] = dot;
        max_score = fmaxf(max_score, dot);
    }
    __syncthreads();

    float sum = 0.0f;
    for (int t = threadIdx.x; t < attn_len; t += blockDim.x) {
        weights[t] = expf(scores[t] - max_score);
        sum += weights[t];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int t = 0; t < attn_len; ++t) {
            weights[t] /= sum + 1e-9f;
        }
    }
    __syncthreads();

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < attn_len; ++t) {
            const float* v_t = v_cache + (static_cast<size_t>(t) * num_kv_heads + kv_head) * head_dim;
            acc = fmaf(weights[t], v_t[d], acc);
        }
        attn_out[head * head_dim + d] = acc;
    }
}

__global__ void swiglu_kernel(float* out, const float* gate, const float* up, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    out[idx] = silu(gate[idx]) * up[idx];
}

__global__ void update_kv_cache_kernel(float* k_cache, float* v_cache, const float* k_new,
                                       const float* v_new, int num_kv_heads, int head_dim,
                                       int past_len) {
    const int kv_head = blockIdx.x;
    if (kv_head >= num_kv_heads) return;
    const int dst = past_len;
    float* k_dst = k_cache + (static_cast<size_t>(dst) * num_kv_heads + kv_head) * head_dim;
    float* v_dst = v_cache + (static_cast<size_t>(dst) * num_kv_heads + kv_head) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        k_dst[d] = k_new[kv_head * head_dim + d];
        v_dst[d] = v_new[kv_head * head_dim + d];
    }
}

__global__ void lm_head_tile_kernel(float* logits, const float* hidden, const float* embed_weight,
                                    int hidden_size, int vocab_offset, int vocab_tile) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= vocab_tile) return;
    const int vocab_id = vocab_offset + row;
    float acc = 0.0f;
    for (int k = 0; k < hidden_size; ++k) {
        acc = fmaf(embed_weight[static_cast<size_t>(vocab_id) * hidden_size + k], hidden[k], acc);
    }
    logits[row] = acc;
}

struct DeviceBuffers {
    float* hidden = nullptr;
    float* residual = nullptr;
    float* q = nullptr;
    float* k_new = nullptr;
    float* v_new = nullptr;
    float* attn = nullptr;
    float* gate = nullptr;
    float* up = nullptr;
    float* mlp = nullptr;
    float* k_cache = nullptr;
    float* v_cache = nullptr;
    float* norm_weight = nullptr;
    float* q_weight = nullptr;
    float* k_weight = nullptr;
    float* v_weight = nullptr;
    float* o_weight = nullptr;
    float* gate_weight = nullptr;
    float* up_weight = nullptr;
    float* down_weight = nullptr;
    float* embed_table = nullptr;
    float* logits = nullptr;
};

inline size_t weight_elems_q(const ModelConfig& cfg) {
    return static_cast<size_t>(cfg.hidden_size) * cfg.num_heads * cfg.head_dim;
}
inline size_t weight_elems_kv(const ModelConfig& cfg) {
    return static_cast<size_t>(cfg.hidden_size) * cfg.num_kv_heads * cfg.head_dim;
}
inline size_t weight_elems_o(const ModelConfig& cfg) { return weight_elems_q(cfg); }
inline size_t weight_elems_gate(const ModelConfig& cfg) {
    return static_cast<size_t>(cfg.hidden_size) * cfg.intermediate_size;
}
inline size_t weight_elems_down(const ModelConfig& cfg) { return weight_elems_gate(cfg); }
inline size_t embed_elems(const ModelConfig& cfg) {
    return static_cast<size_t>(cfg.hidden_size) * cfg.vocab_size;
}

inline void upload_weights(float* device, size_t n, float scale) {
    std::vector<float> host(n);
    for (size_t i = 0; i < n; ++i) {
        host[i] = scale * sinf(static_cast<float>(i) * 0.013f);
    }
    CUDA_CHECK(cudaMemcpy(device, host.data(), n * sizeof(float), cudaMemcpyHostToDevice));
}

inline void allocate_buffers(DeviceBuffers& buf, const ModelConfig& cfg, int max_attn_len) {
    const int hs = cfg.hidden_size;
    const int q_dim = cfg.num_heads * cfg.head_dim;
    const int kv_dim = cfg.num_kv_heads * cfg.head_dim;
    CUDA_CHECK(cudaMalloc(&buf.hidden, hs * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.residual, hs * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.q, q_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.k_new, kv_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.v_new, kv_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.attn, q_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.gate, cfg.intermediate_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.up, cfg.intermediate_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.mlp, cfg.intermediate_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.k_cache,
                          static_cast<size_t>(max_attn_len) * kv_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.v_cache,
                          static_cast<size_t>(max_attn_len) * kv_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.norm_weight, hs * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.q_weight, weight_elems_q(cfg) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.k_weight, weight_elems_kv(cfg) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.v_weight, weight_elems_kv(cfg) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.o_weight, weight_elems_o(cfg) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.gate_weight, weight_elems_gate(cfg) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.up_weight, weight_elems_gate(cfg) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.down_weight, weight_elems_down(cfg) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.embed_table, embed_elems(cfg) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.logits, 4096 * sizeof(float)));
}

inline void free_buffers(DeviceBuffers& buf) {
    float* ptrs[] = {buf.hidden,     buf.residual,   buf.q,          buf.k_new,
                     buf.v_new,      buf.attn,       buf.gate,       buf.up,
                     buf.mlp,        buf.k_cache,    buf.v_cache,    buf.norm_weight,
                     buf.q_weight,   buf.k_weight,   buf.v_weight,   buf.o_weight,
                     buf.gate_weight, buf.up_weight, buf.down_weight, buf.embed_table,
                     buf.logits};
    for (float* p : ptrs) {
        if (p) cudaFree(p);
    }
}

inline void run_bootstrap(const ModelConfig& cfg, DeviceBuffers& buf, int token_id, int position_id) {
    const int threads = 128;
    upload_weights(buf.embed_table, embed_elems(cfg), 0.01f);
    upload_weights(buf.norm_weight, cfg.hidden_size, 1.0f);

    embed_lookup_kernel<<<ceil_div(cfg.hidden_size, threads), threads>>>(
        buf.hidden, buf.embed_table, token_id, cfg.hidden_size);
    copy_kernel<<<ceil_div(cfg.hidden_size, threads), threads>>>(buf.residual, buf.hidden,
                                                                 cfg.hidden_size);
    rmsnorm_kernel<<<1, threads, threads * sizeof(float)>>>(buf.hidden, buf.hidden, buf.norm_weight,
                                                            cfg.hidden_size, cfg.rms_eps);
}

inline void seed_hidden_state(const ModelConfig& cfg, DeviceBuffers& buf, int token_id) {
    const int threads = 128;
    upload_weights(buf.embed_table, embed_elems(cfg), 0.01f);
    embed_lookup_kernel<<<ceil_div(cfg.hidden_size, threads), threads>>>(
        buf.hidden, buf.embed_table, token_id, cfg.hidden_size);
    upload_weights(buf.norm_weight, cfg.hidden_size, 1.0f);
    rmsnorm_kernel<<<1, threads, threads * sizeof(float)>>>(buf.hidden, buf.hidden, buf.norm_weight,
                                                            cfg.hidden_size, cfg.rms_eps);
}

inline void run_decoder_layers(const ModelConfig& cfg, DeviceBuffers& buf, const StagePlan& plan) {
    const int threads = 128;
    const int hs = cfg.hidden_size;
    const int q_dim = cfg.num_heads * cfg.head_dim;
    const int kv_dim = cfg.num_kv_heads * cfg.head_dim;
    const int attn_len = plan.attn_len;

    upload_weights(buf.q_weight, weight_elems_q(cfg), 0.02f);
    upload_weights(buf.k_weight, weight_elems_kv(cfg), 0.02f);
    upload_weights(buf.v_weight, weight_elems_kv(cfg), 0.02f);
    upload_weights(buf.o_weight, weight_elems_o(cfg), 0.02f);
    upload_weights(buf.gate_weight, weight_elems_gate(cfg), 0.01f);
    upload_weights(buf.up_weight, weight_elems_gate(cfg), 0.01f);
    upload_weights(buf.down_weight, weight_elems_down(cfg), 0.01f);
    upload_weights(buf.norm_weight, hs, 1.0f);
    seed_hidden_state(cfg, buf, plan.token_id);

    for (int layer = 0; layer < plan.layer_count; ++layer) {
        const int repeat = std::max(1, plan.work_repeat);
        for (int rep = 0; rep < repeat; ++rep) {
        copy_kernel<<<ceil_div(hs, threads), threads>>>(buf.residual, buf.hidden, hs);
        rmsnorm_kernel<<<1, threads, threads * sizeof(float)>>>(buf.hidden, buf.hidden,
                                                                buf.norm_weight, hs, cfg.rms_eps);

        matvec_kernel<<<ceil_div(q_dim, threads), threads>>>(buf.q, buf.hidden, buf.q_weight, hs,
                                                             q_dim);
        matvec_kernel<<<ceil_div(kv_dim, threads), threads>>>(buf.k_new, buf.hidden, buf.k_weight,
                                                              hs, kv_dim);
        matvec_kernel<<<ceil_div(kv_dim, threads), threads>>>(buf.v_new, buf.hidden, buf.v_weight,
                                                              hs, kv_dim);

        const int position_id = plan.past_len;
        rope_apply_kernel<<<cfg.num_heads + cfg.num_kv_heads, threads>>>(
            buf.q, buf.k_new, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, attn_len, position_id,
            1000000.0f);

        update_kv_cache_kernel<<<cfg.num_kv_heads, threads>>>(
            buf.k_cache, buf.v_cache, buf.k_new, buf.v_new, cfg.num_kv_heads, cfg.head_dim,
            plan.past_len);

        attention_decode_kernel<<<cfg.num_heads, threads, attn_len * 2 * sizeof(float)>>>(
            buf.attn, buf.q, buf.k_cache, buf.v_cache, cfg.num_heads, cfg.num_kv_heads,
            cfg.head_dim, attn_len);

        matvec_kernel<<<ceil_div(hs, threads), threads>>>(buf.hidden, buf.attn, buf.o_weight,
                                                            q_dim, hs);
        add_kernel<<<ceil_div(hs, threads), threads>>>(buf.hidden, buf.residual, hs);

        copy_kernel<<<ceil_div(hs, threads), threads>>>(buf.residual, buf.hidden, hs);
        rmsnorm_kernel<<<1, threads, threads * sizeof(float)>>>(buf.hidden, buf.hidden,
                                                                buf.norm_weight, hs, cfg.rms_eps);

        matvec_kernel<<<ceil_div(cfg.intermediate_size, threads), threads>>>(
            buf.gate, buf.hidden, buf.gate_weight, hs, cfg.intermediate_size);
        matvec_kernel<<<ceil_div(cfg.intermediate_size, threads), threads>>>(
            buf.up, buf.hidden, buf.up_weight, hs, cfg.intermediate_size);
        swiglu_kernel<<<ceil_div(cfg.intermediate_size, threads), threads>>>(
            buf.mlp, buf.gate, buf.up, cfg.intermediate_size);
        matvec_kernel<<<ceil_div(hs, threads), threads>>>(buf.hidden, buf.mlp, buf.down_weight,
                                                            cfg.intermediate_size, hs);
        add_kernel<<<ceil_div(hs, threads), threads>>>(buf.hidden, buf.residual, hs);
        }
    }
}

inline void run_logits_tail(const ModelConfig& cfg, DeviceBuffers& buf, int token_id) {
    const int threads = 128;
    const int hs = cfg.hidden_size;
    seed_hidden_state(cfg, buf, token_id);

    constexpr int kTile = 4096;
    for (int offset = 0; offset < cfg.vocab_size; offset += kTile) {
        const int tile = std::min(kTile, cfg.vocab_size - offset);
        lm_head_tile_kernel<<<ceil_div(tile, threads), threads>>>(buf.logits, buf.hidden,
                                                                  buf.embed_table, hs, offset,
                                                                  tile);
    }
}

inline void run_stage(const ModelConfig& cfg, const StagePlan& plan) {
    DeviceBuffers buf;
    const int max_attn = std::max(plan.attn_len, plan.past_len + 1);
    allocate_buffers(buf, cfg, max_attn);
    CUDA_CHECK(cudaMemset(buf.hidden, 0, cfg.hidden_size * sizeof(float)));

    switch (plan.kind) {
    case StageKind::kBootstrap:
        run_bootstrap(cfg, buf, plan.token_id, plan.position_id);
        break;
    case StageKind::kLogits:
        run_logits_tail(cfg, buf, plan.token_id);
        break;
    case StageKind::kDecoder:
    default:
        run_decoder_layers(cfg, buf, plan);
        break;
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    free_buffers(buf);
}

} // namespace qwen2

#define QWEN2_STAGE_MAIN(cfg_expr, plan_expr)                                              \
    int main() {                                                                           \
        const qwen2::ModelConfig cfg = (cfg_expr);                                         \
        const qwen2::StagePlan plan = (plan_expr);                                          \
        qwen2::run_stage(cfg, plan);                                                       \
        std::printf("stage_id=%s\n", plan.stage_id);                                       \
        return 0;                                                                            \
    }
