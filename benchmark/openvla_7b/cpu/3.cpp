/* OpenVLA-7B CPU Stage 3: prefill host setup for dual-vision + Llama2-7B prefill. */

#include "parallel_common.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifndef CTP_CPU_THREADS
#define CTP_CPU_THREADS 12
#endif

static volatile uint64_t g_sink = 0;

namespace {
constexpr int kPromptTokens = 4;
constexpr int kNumLayers = 32; // Llama2-7B backbone
constexpr int kNumKvHeads = 32;
constexpr int kHeadDim = 128;
constexpr int kImageH = 28;
constexpr int kImageW = 28;
constexpr int kChannels = 3;
constexpr int kNumVisionBranches = 2; // DINO + SigLIP
constexpr int kVocabSize = 32064;
constexpr int kNumInputTensors = 5; // input_ids, attention_mask, 2x pixel_values, image_sizes/meta
constexpr int kNumOutputTensors = 1 + kNumLayers * 2; // logits + present KV
} // namespace

static inline size_t kv_cache_bytes(int seq_len)
{
    return static_cast<size_t>(kNumKvHeads) * static_cast<size_t>(seq_len) *
           static_cast<size_t>(kHeadDim) * sizeof(uint16_t);
}

static void memset_parallel(void* dest, int value, size_t n)
{
    if (n == 0) {
        return;
    }
    auto* p = static_cast<uint8_t*>(dest);
    ctp_openvla::parallel_for(n, [&](size_t begin, size_t end) {
        std::memset(p + begin, value, end - begin);
    });
}

int main()
{
    const size_t pixel_branch_bytes =
        static_cast<size_t>(kChannels) * static_cast<size_t>(kImageH) *
        static_cast<size_t>(kImageW) * sizeof(uint16_t);

    const int num_io = kNumInputTensors + kNumOutputTensors;
    void** io_ptrs = static_cast<void**>(std::malloc(static_cast<size_t>(num_io) * sizeof(void*)));
    size_t* io_bytes = static_cast<size_t*>(std::malloc(static_cast<size_t>(num_io) * sizeof(size_t)));
    if (!io_ptrs || !io_bytes) {
        std::free(io_ptrs);
        std::free(io_bytes);
        return 0;
    }

    uint64_t checksum = 0x9e3779b97f4a7c15ULL;
    int idx = 0;

    io_bytes[idx++] = static_cast<size_t>(kPromptTokens) * sizeof(int32_t);
    io_bytes[idx++] = static_cast<size_t>(kPromptTokens) * sizeof(int32_t);
    io_bytes[idx++] = pixel_branch_bytes;
    io_bytes[idx++] = pixel_branch_bytes;
    io_bytes[idx++] = 8 * sizeof(int32_t); // image/meta + resize strategy
    io_bytes[idx++] = static_cast<size_t>(kVocabSize) * sizeof(uint16_t);

    const size_t present_kv_bytes = kv_cache_bytes(kPromptTokens);
    for (int l = 0; l < kNumLayers; ++l) {
        io_bytes[idx++] = present_kv_bytes;
        io_bytes[idx++] = present_kv_bytes;
    }

    for (int i = 0; i < num_io; ++i) {
        io_ptrs[i] = std::malloc(io_bytes[i] == 0 ? 1 : io_bytes[i]);
        if (!io_ptrs[i]) {
            continue;
        }

        memset_parallel(io_ptrs[i], (i * 29 + 7) & 0xFF, io_bytes[i] == 0 ? 1 : io_bytes[i]);
        checksum ^= static_cast<uint64_t>(reinterpret_cast<uintptr_t>(io_ptrs[i]) >> 5);
        checksum += static_cast<uint64_t>(io_bytes[i] + i * 131);
    }

    const int logits_idx = kNumInputTensors;
    if (io_ptrs[logits_idx]) {
        auto* logits = static_cast<uint16_t*>(io_ptrs[logits_idx]);
        const size_t n = io_bytes[logits_idx] / sizeof(uint16_t);
        ctp_openvla::parallel_for(n, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; i += 257ULL) {
                logits[i] = static_cast<uint16_t>((i * 17ULL + 123ULL) & 0xFFFFu);
            }
        });
        for (size_t i = 0; i < n; i += 257ULL) {
            checksum ^= static_cast<uint64_t>(logits[i]) << ((i >> 8) & 7ULL);
        }
    }

    g_sink += checksum + present_kv_bytes;

    for (int i = 0; i < num_io; ++i) {
        std::free(io_ptrs[i]);
    }
    std::free(io_ptrs);
    std::free(io_bytes);
    return 0;
}
