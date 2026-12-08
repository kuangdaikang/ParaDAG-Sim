// Realistic Qwen2 GPU stage for GPGPU-Sim.
// Mirrors TensorRT infer_step operator mix from benchmark_orin (embedding / decoder / LM head).
#include "qwen2_kernels.cuh"

int main() {
    const qwen2::ModelConfig cfg = {
        2048,
        11008,
        16,
        2,
        128,
        151936,
        36,
        1e-06f,
    };
    const qwen2::StagePlan plan = {
        "gpu_prefill_decoder_g2",
        qwen2::StageKind::kDecoder,
        qwen2::Phase::kPrefill,
        24,
        12,
        2,
        1,
        1000,
        1,
        1,
    };
    qwen2::run_stage(cfg, plan);
    std::printf("stage_id=%s\n", plan.stage_id);
    return 0;
}
