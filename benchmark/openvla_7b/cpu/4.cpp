/* OpenVLA-7B CPU final stage: detokenize action bins and de-normalize to continuous action. */

#include "parallel_common.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#ifndef CTP_CPU_THREADS
#define CTP_CPU_THREADS 12
#endif

static volatile uint64_t g_sink = 0;

namespace {
constexpr int kNumActionDims = 7;
constexpr int kNumActionTokens = 8;
constexpr int kNumActionBins = 256;

constexpr float kMean[kNumActionDims] = {
    -0.0768f, 0.0037f, 0.0564f, 0.0f, 0.0f, 0.0f, 0.3510f
};
constexpr float kStd[kNumActionDims] = {
    0.6368f, 0.3789f, 0.4780f, 1.0f, 1.0f, 1.0f, 0.4770f
};
} // namespace

int main()
{
    uint16_t* action_tokens = static_cast<uint16_t*>(std::malloc(static_cast<size_t>(kNumActionTokens) * sizeof(uint16_t)));
    float* action = static_cast<float*>(std::malloc(static_cast<size_t>(kNumActionDims) * sizeof(float)));
    char* summary = static_cast<char*>(std::malloc(128));
    if (!action_tokens || !action || !summary) {
        std::free(action_tokens);
        std::free(action);
        std::free(summary);
        return 0;
    }

    ctp_openvla::parallel_for(static_cast<size_t>(kNumActionTokens), [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            action_tokens[i] = static_cast<uint16_t>(48 + static_cast<int>(i) * 11);
        }
    });

    uint64_t acc = 1469598103934665603ULL;
    for (int d = 0; d < kNumActionDims; ++d) {
        const int token_idx = d < kNumActionTokens ? d : (kNumActionTokens - 1);
        const float bin = static_cast<float>(action_tokens[token_idx] % kNumActionBins);
        const float centered = (bin / 255.0f) * 2.0f - 1.0f;
        action[d] = centered * kStd[d] + kMean[d];
        acc ^= static_cast<uint64_t>((action[d] + 4.0f) * 10000.0f);
        acc *= 1099511628211ULL;
    }

    for (int i = 0; i < 128; ++i) {
        summary[i] = static_cast<char>('a' + static_cast<int>(((acc >> (i & 7)) + i) % 26));
        acc += static_cast<uint8_t>(summary[i]);
    }

    g_sink += acc + static_cast<uint64_t>((action[0] + 2.0f) * 1000.0f);

    std::free(action_tokens);
    std::free(action);
    std::free(summary);
    return 0;
}
