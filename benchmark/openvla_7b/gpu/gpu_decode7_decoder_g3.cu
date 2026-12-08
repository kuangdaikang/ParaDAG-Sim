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
        8,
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
        "gpu_decode7_decoder_g3",
        openvla::StageKind::kDecoder,
        24,
        8,
        11,
        10,
        32000,
        10,
        1,
    };
    openvla::run_stage(vcfg, lcfg, plan);
    std::printf("stage_id=%s\n", plan.stage_id);
    return 0;
}
