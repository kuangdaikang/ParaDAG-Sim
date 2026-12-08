// Auto-generated CUDA proxy for stage gpu_backbone_stage_a1.
// It approximates this stage's model operator mix for GPGPU-Sim execution.
#define STAGE_ID "gpu_backbone_stage_a1"
#define STAGE_KIND 3
#define HIDDEN_SIZE 384
#define INTERMEDIATE_SIZE 1536
#define LAYER_REPEATS 4
#define SEQ_LEN 196
#define HEADS 6
#define KV_HEADS 6
#define VOCAB_SIZE 1000
#define TILE_ITERS 31
#define EXTRA_LAUNCHES 2
#define WORKSET_SCALE 2
#include "common.cuh"
