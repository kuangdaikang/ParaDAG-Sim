#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "cuda_check.cuh"
#include "qwen2_kernels.cuh"

namespace openvla {

enum class StageKind { kVision, kProjector, kFusion, kDecoder, kBootstrap, kLmHead };

struct VisionConfig {
    int image_size;
    int patch_size;
    int hidden_size;
    int intermediate_size;
    int num_heads;
    int num_blocks;
};

struct LlamaConfig {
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
    int block_start;
    int block_count;
    int seq_len;
    int past_len;
    int token_id;
    int position_id;
    int work_repeat;
};

__global__ void patch_embed_kernel(float* patches, const float* pixel_values, int num_patches,
                                   int patch_dim, int channels, int patch_size, int image_size) {
    const int patch = blockIdx.x;
    const int idx = threadIdx.x;
    if (patch >= num_patches) return;
    const int patch_row = patch / (image_size / patch_size);
    const int patch_col = patch % (image_size / patch_size);
    for (int d = idx; d < patch_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int c = 0; c < channels; ++c) {
            for (int pr = 0; pr < patch_size; ++pr) {
                for (int pc = 0; pc < patch_size; ++pc) {
                    const int row = patch_row * patch_size + pr;
                    const int col = patch_col * patch_size + pc;
                    const int pix = (c * image_size + row) * image_size + col;
                    acc = fmaf(pixel_values[pix % (channels * image_size * image_size)], 0.01f,
                               acc);
                }
            }
        }
        patches[static_cast<size_t>(patch) * patch_dim + d] = acc + 0.001f * d;
    }
}

__global__ void vit_block_kernel(float* hidden, float* mlp, const float* weight, int seq_len,
                                 int hidden_size, int intermediate_size) {
    const int token = blockIdx.x;
    const int idx = threadIdx.x;
    if (token >= seq_len) return;
    float* row = hidden + static_cast<size_t>(token) * hidden_size;
    float* mlp_row = mlp + static_cast<size_t>(token) * intermediate_size;
    for (int d = idx; d < hidden_size; d += blockDim.x) {
        float acc = row[d];
        for (int k = 0; k < hidden_size; ++k) {
            acc = fmaf(weight[(d * hidden_size + k) % (hidden_size * hidden_size)], row[k], acc);
        }
        row[d] = acc * 0.99f;
    }
    __syncthreads();
    for (int d = idx; d < intermediate_size; d += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < hidden_size; ++k) {
            acc = fmaf(weight[(d * hidden_size + k) % (hidden_size * hidden_size)], row[k], acc);
        }
        mlp_row[d] = qwen2::silu(acc);
    }
    for (int d = idx; d < hidden_size; d += blockDim.x) {
        float acc = row[d];
        for (int k = 0; k < intermediate_size; ++k) {
            acc = fmaf(weight[(d * intermediate_size + k) % (hidden_size * intermediate_size)],
                       mlp_row[k], acc);
        }
        row[d] = acc;
    }
}

__global__ void projector_kernel(float* llm_tokens, const float* vision_tokens, int num_tokens,
                                 int vision_hidden, int llm_hidden) {
    const int token = blockIdx.x;
    const int idx = threadIdx.x;
    if (token >= num_tokens) return;
    const float* src = vision_tokens + static_cast<size_t>(token) * vision_hidden;
    float* dst = llm_tokens + static_cast<size_t>(token) * llm_hidden;
    for (int d = idx; d < llm_hidden; d += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < vision_hidden; ++k) {
            acc = fmaf(src[k], 0.01f, acc);
        }
        dst[d] = acc + 0.001f * d;
    }
}

__global__ void fusion_kernel(float* fused, const float* dinov2, const float* siglip, int tokens,
                              int hidden) {
    const int token = blockIdx.x;
    const int idx = threadIdx.x;
    if (token >= tokens) return;
    for (int d = idx; d < hidden; d += blockDim.x) {
        const size_t off = static_cast<size_t>(token) * hidden + d;
        fused[off] = 0.5f * dinov2[off] + 0.5f * siglip[off];
    }
}

struct DeviceBuffers {
    float* pixels = nullptr;
    float* patches = nullptr;
    float* hidden = nullptr;
    float* mlp = nullptr;
    float* weights = nullptr;
    float* alt_hidden = nullptr;
    float* llm_hidden = nullptr;
    qwen2::DeviceBuffers decoder;
};

inline void upload(const float* host, float* device, size_t n) {
    CUDA_CHECK(cudaMemcpy(device, host, n * sizeof(float), cudaMemcpyHostToDevice));
}

inline void run_vision(const VisionConfig& cfg, DeviceBuffers& buf) {
    const int threads = 128;
    const int num_patches = (cfg.image_size / cfg.patch_size) * (cfg.image_size / cfg.patch_size);
    const int patch_dim = cfg.hidden_size;
    const size_t weight_elems = static_cast<size_t>(cfg.hidden_size) * cfg.hidden_size;

    std::vector<float> host_pixels(static_cast<size_t>(3) * cfg.image_size * cfg.image_size, 0.5f);
    std::vector<float> host_w(weight_elems);
    for (size_t i = 0; i < weight_elems; ++i) {
        host_w[i] = 0.01f * sinf(static_cast<float>(i) * 0.007f);
    }
    upload(host_pixels.data(), buf.pixels, host_pixels.size());
    upload(host_w.data(), buf.weights, host_w.size());

    patch_embed_kernel<<<num_patches, threads>>>(buf.patches, buf.pixels, num_patches, patch_dim, 3,
                                                 cfg.patch_size, cfg.image_size);
    for (int b = 0; b < cfg.num_blocks; ++b) {
        vit_block_kernel<<<num_patches, threads>>>(buf.hidden, buf.mlp, buf.weights, num_patches,
                                                   cfg.hidden_size, cfg.intermediate_size);
    }
}

inline void run_projector(DeviceBuffers& buf, int vision_tokens, int vision_hidden, int llm_hidden) {
    const int threads = 128;
    projector_kernel<<<vision_tokens, threads>>>(buf.llm_hidden, buf.hidden, vision_tokens,
                                                 vision_hidden, llm_hidden);
}

inline void seed_fusion_inputs(DeviceBuffers& buf, int tokens, int hidden) {
    const int threads = 128;
    const size_t n = static_cast<size_t>(tokens) * hidden;
    std::vector<float> host(n);
    for (size_t i = 0; i < n; ++i) {
        host[i] = 0.01f * sinf(static_cast<float>(i) * 0.011f);
    }
    upload(host.data(), buf.hidden, n);
    for (size_t i = 0; i < n; ++i) {
        host[i] = 0.01f * cosf(static_cast<float>(i) * 0.009f);
    }
    upload(host.data(), buf.alt_hidden, n);
}

inline void run_fusion(DeviceBuffers& buf, int tokens, int hidden) {
    const int threads = 128;
    fusion_kernel<<<tokens, threads>>>(buf.llm_hidden, buf.hidden, buf.alt_hidden, tokens, hidden);
}

inline void run_decoder(const LlamaConfig& cfg, DeviceBuffers& buf, const StagePlan& plan) {
    qwen2::ModelConfig qcfg{
        cfg.hidden_size,
        cfg.intermediate_size,
        cfg.num_heads,
        cfg.num_kv_heads,
        cfg.head_dim,
        cfg.vocab_size,
        cfg.num_layers,
        cfg.rms_eps,
    };
    qwen2::StagePlan dplan{
        plan.stage_id,
        plan.kind == StageKind::kBootstrap ? qwen2::StageKind::kBootstrap
                                           : (plan.kind == StageKind::kLmHead ? qwen2::StageKind::kLogits
                                                                              : qwen2::StageKind::kDecoder),
        qwen2::Phase::kPrefill,
        plan.block_start,
        plan.block_count,
        plan.past_len + 1,
        plan.past_len,
        plan.token_id,
        plan.position_id,
        plan.work_repeat,
    };
    if (plan.kind == StageKind::kBootstrap) {
        qwen2::run_bootstrap(qcfg, buf.decoder, plan.token_id, plan.position_id);
    } else if (plan.kind == StageKind::kLmHead) {
        qwen2::run_logits_tail(qcfg, buf.decoder, plan.token_id);
    } else {
        qwen2::run_decoder_layers(qcfg, buf.decoder, dplan);
    }
}

inline void allocate(DeviceBuffers& buf, const VisionConfig& vcfg, const LlamaConfig& lcfg,
                     int max_seq) {
    const int num_patches = (vcfg.image_size / vcfg.patch_size) * (vcfg.image_size / vcfg.patch_size);
    CUDA_CHECK(cudaMalloc(&buf.pixels, static_cast<size_t>(3) * vcfg.image_size * vcfg.image_size *
                                             sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.patches, static_cast<size_t>(num_patches) * vcfg.hidden_size *
                                              sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.hidden, static_cast<size_t>(max_seq) * vcfg.hidden_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.mlp, static_cast<size_t>(max_seq) * vcfg.intermediate_size *
                                         sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.weights, static_cast<size_t>(vcfg.hidden_size) * vcfg.hidden_size *
                                            sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.alt_hidden, static_cast<size_t>(max_seq) * vcfg.hidden_size *
                                               sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.llm_hidden, static_cast<size_t>(max_seq) * lcfg.hidden_size *
                                                sizeof(float)));
    qwen2::allocate_buffers(buf.decoder, {
                                              lcfg.hidden_size,
                                              lcfg.intermediate_size,
                                              lcfg.num_heads,
                                              lcfg.num_kv_heads,
                                              lcfg.head_dim,
                                              lcfg.vocab_size,
                                              lcfg.num_layers,
                                              lcfg.rms_eps,
                                          },
                            max_seq);
}

inline void free_all(DeviceBuffers& buf) {
    float* ptrs[] = {buf.pixels, buf.patches, buf.hidden, buf.mlp, buf.weights, buf.alt_hidden,
                     buf.llm_hidden};
    for (float* p : ptrs) {
        if (p) cudaFree(p);
    }
    qwen2::free_buffers(buf.decoder);
}

inline void run_stage(const VisionConfig& vcfg, const LlamaConfig& lcfg, const StagePlan& plan) {
    DeviceBuffers buf;
    const int max_seq = std::max(plan.seq_len, plan.past_len + 1);
    allocate(buf, vcfg, lcfg, max_seq);
    switch (plan.kind) {
    case StageKind::kVision:
        run_vision(vcfg, buf);
        break;
    case StageKind::kProjector:
        run_projector(buf, (vcfg.image_size / vcfg.patch_size) * (vcfg.image_size / vcfg.patch_size),
                      vcfg.hidden_size, lcfg.hidden_size);
        break;
    case StageKind::kFusion:
        seed_fusion_inputs(buf, plan.seq_len, vcfg.hidden_size);
        run_fusion(buf, plan.seq_len, vcfg.hidden_size);
        run_projector(buf, plan.seq_len, vcfg.hidden_size, lcfg.hidden_size);
        break;
    case StageKind::kBootstrap:
    case StageKind::kDecoder:
    case StageKind::kLmHead:
    default:
        run_decoder(lcfg, buf, plan);
        break;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    free_all(buf);
}

} // namespace openvla

#define OPENVLA_STAGE_MAIN(vcfg_expr, lcfg_expr, plan_expr)                              \
    int main() {                                                                           \
        const openvla::VisionConfig vcfg = (vcfg_expr);                                    \
        const openvla::LlamaConfig lcfg = (lcfg_expr);                                     \
        const openvla::StagePlan plan = (plan_expr);                                       \
        openvla::run_stage(vcfg, lcfg, plan);                                              \
        std::printf("stage_id=%s\n", plan.stage_id);                                       \
        return 0;                                                                          \
    }
