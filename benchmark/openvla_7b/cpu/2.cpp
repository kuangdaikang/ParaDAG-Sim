/* OpenVLA-7B CPU Stage 2: prompt formatting + tokenizer-side packing. */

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
constexpr char kPrompt[] = "In: pick up the red block\nOut:";
constexpr int kPromptTokens = 4; // aligned to the captured trace's short instruction path
constexpr int kVocabSize = 32064; // OpenVLA config.json
}

int main()
{
    const size_t prompt_len = std::strlen(kPrompt);
    int32_t* input_ids = static_cast<int32_t*>(std::malloc(static_cast<size_t>(kPromptTokens) * sizeof(int32_t)));
    int32_t* attention_mask = static_cast<int32_t*>(std::malloc(static_cast<size_t>(kPromptTokens) * sizeof(int32_t)));
    if (!input_ids || !attention_mask) {
        std::free(input_ids);
        std::free(attention_mask);
        return 0;
    }

    uint64_t hash = 1469598103934665603ULL;
    for (size_t i = 0; i < prompt_len; ++i) {
        hash ^= static_cast<uint8_t>(kPrompt[i]);
        hash *= 1099511628211ULL;
    }

    ctp_openvla::parallel_for(static_cast<size_t>(kPromptTokens), [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            const uint64_t mix = hash + static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL;
            input_ids[static_cast<int>(i)] =
                static_cast<int32_t>((mix ^ (mix >> 17)) % kVocabSize);
            attention_mask[static_cast<int>(i)] = 1;
        }
    });

    uint64_t acc = hash;
    for (int i = 0; i < kPromptTokens; ++i) {
        acc ^= static_cast<uint64_t>(input_ids[i] + i * 17);
        acc += static_cast<uint64_t>(attention_mask[i]) << (i & 7);
    }

    g_sink += acc + static_cast<uint64_t>(input_ids[kPromptTokens - 1]);

    std::free(input_ids);
    std::free(attention_mask);
    return 0;
}
