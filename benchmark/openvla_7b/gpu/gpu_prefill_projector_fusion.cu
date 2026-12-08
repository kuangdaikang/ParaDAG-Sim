// Realistic OpenVLA GPU stage for GPGPU-Sim.
// Maps to PyTorch OpenVLA prefill/decode path in benchmark_orin/run_openvla_latency.py.
#include "openvla_kernels.cuh"

int main() {
    const openvla::VisionConfig vcfg = {
        28,
        14,
        1024,
        4096,
        16,
        0,
    };
    const openvla::LlamaConfig lcfg = {
        4096,
        11008,
        32,
        32,
        128,
        32000,
        32,
        1e-05f,
    };
    const openvla::StagePlan plan = {
        "gpu_prefill_projector_fusion",
        openvla::StageKind::kFusion,
        0,
        0,
        4,
        0,
        32000,
        0,
        1,
    };
    openvla::run_stage(vcfg, lcfg, plan);
    std::printf("stage_id=%s\n", plan.stage_id);
    return 0;
}
