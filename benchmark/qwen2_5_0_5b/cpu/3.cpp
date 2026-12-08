/* Qwen2.5-0.5B CPU Stage 3: decode control + decode infer_step host setup. */

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <vector>

#ifndef CTP_CPU_THREADS
#define CTP_CPU_THREADS 12
#endif

static volatile uint64_t g_sink = 0;

namespace {
constexpr int kNumLayers = 36;
constexpr int kNumKvHeads = 2;
constexpr int kHeadDim = 128;
constexpr int kVocabSize = 151936;
constexpr int kMaxPastLen = 1023;

constexpr int kPromptTokens = 1;
constexpr int kPastLenInit = 1;
constexpr int kPastLenAfterPrefill = kPastLenInit + kPromptTokens;
constexpr int kDecodePositionId = 1 + kPromptTokens;

constexpr int kEosTokenId = 151645;

constexpr int kBaseInputTensors = 3;
constexpr int kPastKvInputTensors = kNumLayers * 2;
constexpr int kLogitsOutputTensors = 1;
constexpr int kPresentKvOutputTensors = kNumLayers * 2;
constexpr int kNumIOTensors =
    kBaseInputTensors + kPastKvInputTensors + kLogitsOutputTensors + kPresentKvOutputTensors;
} // namespace

template <typename Fn>
static void parallel_for(size_t total, Fn&& body)
{
    constexpr size_t kThreads = CTP_CPU_THREADS;
    const size_t threads = total >= kThreads ? kThreads : (total > 0 ? total : 1);
    const size_t chunk = (total + threads - 1) / threads;

    std::vector<std::thread> workers;
    workers.reserve(threads - 1);
    for (size_t t = 0; t + 1 < threads; ++t) {
        const size_t begin = t * chunk;
        const size_t end = std::min(begin + chunk, total);
        if (begin >= end) break;
        workers.emplace_back(body, begin, end);
    }
    const size_t last_begin = (threads - 1) * chunk;
    const size_t last_end = std::min(last_begin + chunk, total);
    if (last_begin < last_end) {
        body(last_begin, last_end);
    }
    for (auto& w : workers) {
        if (w.joinable()) w.join();
    }
}

static inline size_t kv_cache_bytes(int seq_len)
{
    return static_cast<size_t>(kNumKvHeads) * static_cast<size_t>(seq_len) *
           static_cast<size_t>(kHeadDim) * sizeof(uint16_t);
}

static uint64_t simulate_infer_step_host(int token_id, int position_id, int past_len)
{
    const int attn_len = past_len + 1;
    const int next_len = past_len + 1;

    size_t nbytes[kNumIOTensors];
    uint8_t mode[kNumIOTensors];
    int idx = 0;

    nbytes[idx] = sizeof(int64_t);
    mode[idx++] = 0;

    nbytes[idx] = static_cast<size_t>(attn_len) * sizeof(int64_t);
    mode[idx++] = 0;

    nbytes[idx] = sizeof(int64_t);
    mode[idx++] = 0;

    const size_t past_bytes = kv_cache_bytes(past_len);
    for (int l = 0; l < kNumLayers; ++l) {
        nbytes[idx] = past_bytes;
        mode[idx++] = 0;
        nbytes[idx] = past_bytes;
        mode[idx++] = 0;
    }

    nbytes[idx] = static_cast<size_t>(kVocabSize) * sizeof(uint16_t);
    mode[idx++] = 1;

    const size_t present_bytes = kv_cache_bytes(next_len);
    for (int l = 0; l < kNumLayers; ++l) {
        nbytes[idx] = present_bytes;
        mode[idx++] = 1;
        nbytes[idx] = present_bytes;
        mode[idx++] = 1;
    }

    void* ptrs[kNumIOTensors];
    for (int i = 0; i < kNumIOTensors; ++i) {
        ptrs[i] = nullptr;
    }

    uint64_t checksum = 1469598103934665603ULL;
    checksum ^= static_cast<uint64_t>(token_id + position_id * 131 + attn_len * 977);

    for (int i = 0; i < kNumIOTensors; ++i) {
        const size_t bytes = (nbytes[i] == 0) ? 1 : nbytes[i];
        ptrs[i] = std::malloc(bytes);
        if (!ptrs[i]) {
            continue;
        }

        checksum ^= static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptrs[i]) >> 5);
        checksum *= 1099511628211ULL;

        if (mode[i] == 0) {
            uint8_t* p = static_cast<uint8_t*>(ptrs[i]);
            const size_t stride = (bytes < 64) ? 1 : 64;
            const size_t niter = (bytes + stride - 1) / stride;
            std::atomic<uint64_t> inner_add{0};
            if (niter >= 48) {
                parallel_for(niter, [&](size_t b, size_t e) {
                    uint64_t loc = 0;
                    for (size_t idx = b; idx < e; ++idx) {
                        const size_t off = idx * stride;
                        if (off >= bytes) break;
                        p[off] = static_cast<uint8_t>((token_id + i + static_cast<int>(off)) & 0xFF);
                        loc += static_cast<uint64_t>(p[off]) + static_cast<uint64_t>(position_id);
                    }
                    inner_add.fetch_add(loc, std::memory_order_relaxed);
                });
            } else {
                for (size_t off = 0; off < bytes; off += stride) {
                    p[off] = static_cast<uint8_t>((token_id + i + static_cast<int>(off)) & 0xFF);
                    inner_add.fetch_add(
                        static_cast<uint64_t>(p[off]) + static_cast<uint64_t>(position_id),
                        std::memory_order_relaxed);
                }
            }
            checksum += inner_add.load(std::memory_order_relaxed);
            p[bytes - 1] ^= static_cast<uint8_t>(attn_len & 0xFF);
            checksum += p[bytes - 1];
        }
    }

    checksum ^= 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < kNumIOTensors; ++i) {
        if (mode[i] != 1 || !ptrs[i]) {
            continue;
        }
        const size_t bytes = (nbytes[i] == 0) ? 1 : nbytes[i];
        uint8_t* p = static_cast<uint8_t*>(ptrs[i]);
        const size_t stride = (bytes < 128) ? 1 : 128;
        const size_t niter = (bytes + stride - 1) / stride;
        std::atomic<uint64_t> xpart{0};
        if (niter >= 48) {
            parallel_for(niter, [&](size_t b, size_t e) {
                uint64_t lx = 0;
                for (size_t idx = b; idx < e; ++idx) {
                    const size_t off = idx * stride;
                    if (off >= bytes) break;
                    p[off] = static_cast<uint8_t>((i * 19 + static_cast<int>(off) + next_len) & 0xFF);
                    lx ^= static_cast<uint64_t>(p[off]) << ((i & 7) * 8);
                }
                xpart.fetch_xor(lx, std::memory_order_relaxed);
            });
        } else {
            uint64_t lx = 0;
            for (size_t off = 0; off < bytes; off += stride) {
                p[off] = static_cast<uint8_t>((i * 19 + static_cast<int>(off) + next_len) & 0xFF);
                lx ^= static_cast<uint64_t>(p[off]) << ((i & 7) * 8);
            }
            xpart.store(lx, std::memory_order_relaxed);
        }
        checksum ^= xpart.load(std::memory_order_relaxed);
        checksum += p[bytes - 1];
    }

    for (int i = 0; i < kNumIOTensors; ++i) {
        std::free(ptrs[i]);
    }
    return checksum;
}

static int greedy_argmax_parallel(const uint16_t* logits, int n)
{
    constexpr size_t kThreads = CTP_CPU_THREADS;
    const size_t total = static_cast<size_t>(n);
    const size_t chunk = (total + kThreads - 1) / kThreads;
    std::vector<std::pair<int, uint16_t>> tile_best(kThreads, {0, 0});
    std::vector<std::thread> workers;
    workers.reserve(kThreads - 1);

    auto reduce_tile = [&](size_t tid, size_t begin, size_t end) {
        int best_idx = static_cast<int>(begin);
        uint16_t best_val = logits[begin];
        for (size_t i = begin + 1; i < end; ++i) {
            const uint16_t v = logits[i];
            if (v > best_val) {
                best_val = v;
                best_idx = static_cast<int>(i);
            }
        }
        tile_best[tid] = {best_idx, best_val};
    };

    for (size_t t = 0; t + 1 < kThreads; ++t) {
        const size_t begin = t * chunk;
        const size_t end = std::min(begin + chunk, total);
        if (begin >= end) break;
        workers.emplace_back(reduce_tile, t, begin, end);
    }
    const size_t last_begin = (kThreads - 1) * chunk;
    const size_t last_end = std::min(last_begin + chunk, total);
    if (last_begin < last_end) {
        reduce_tile(kThreads - 1, last_begin, last_end);
    }
    for (auto& w : workers) {
        if (w.joinable()) w.join();
    }

    int best_idx = 0;
    uint16_t best_val = 0;
    for (size_t t = 0; t < kThreads; ++t) {
        if (tile_best[t].second > best_val) {
            best_val = tile_best[t].second;
            best_idx = tile_best[t].first;
        }
    }
    return best_idx;
}

int main()
{
    uint16_t* logits = static_cast<uint16_t*>(std::malloc(static_cast<size_t>(kVocabSize) * sizeof(uint16_t)));
    if (!logits) {
        return 0;
    }

    uint32_t state = 0x12345678u;
    for (int i = 0; i < kVocabSize; ++i) {
        state = state * 1664525u + 1013904223u;
        logits[i] = static_cast<uint16_t>((state >> 12) & 0x7FFFu);
    }

    const int forced_best = 2048;
    logits[forced_best] = 0xFFFFu;
    if (kEosTokenId >= 0 && kEosTokenId < kVocabSize) {
        logits[kEosTokenId] = 0x7FF0u;
    }

    const int sampled_token = greedy_argmax_parallel(logits, kVocabSize);
    uint64_t acc = static_cast<uint64_t>(sampled_token);

    const bool hit_eos = (sampled_token == kEosTokenId);
    if (!hit_eos && kPastLenAfterPrefill < kMaxPastLen) {
        acc ^= simulate_infer_step_host(sampled_token, kDecodePositionId, kPastLenAfterPrefill);
    }

    g_sink += acc + static_cast<uint64_t>(hit_eos ? 1 : 0);
    std::free(logits);
    return 0;
}
