// Auto-generated CUDA proxy for stage gpu_head.
// It approximates this stage's model operator mix for GPGPU-Sim execution.
#define STAGE_ID "gpu_head"
#define STAGE_KIND 5
#define HIDDEN_SIZE 384
#define INTERMEDIATE_SIZE 1536
#define LAYER_REPEATS 1
#define SEQ_LEN 1
#define HEADS 6
#define KV_HEADS 6
#define VOCAB_SIZE 1000
#define TILE_ITERS 13
#define EXTRA_LAUNCHES 1
#define WORKSET_SCALE 1
#include "common.cuh"
