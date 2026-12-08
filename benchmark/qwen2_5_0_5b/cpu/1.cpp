/* Qwen2.5-0.5B CPU Stage 1: prompt tokenize/packing only. */

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#ifndef CTP_CPU_THREADS
#define CTP_CPU_THREADS 12
#endif

static volatile uint64_t g_sink = 0;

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

int main()
{
    const int prompt_len = 1;
    const int vocab_size = 151936;
    const int seq_len = 2;

    uint8_t* prompt = static_cast<uint8_t*>(std::malloc(static_cast<size_t>(prompt_len)));
    int* token_ids = static_cast<int*>(std::malloc(static_cast<size_t>(seq_len) * sizeof(int)));
    int* pos_ids = static_cast<int*>(std::malloc(static_cast<size_t>(seq_len) * sizeof(int)));
    if (!prompt || !token_ids || !pos_ids) {
        std::free(prompt);
        std::free(token_ids);
        std::free(pos_ids);
        return 0;
    }

    for (int i = 0; i < prompt_len; ++i) {
        prompt[i] = static_cast<uint8_t>('A');
    }

    uint64_t hash = 1469598103934665603ULL;
    for (int i = 0; i < prompt_len; ++i) {
        hash ^= prompt[i];
        hash *= 1099511628211ULL;
    }

    const uint64_t hash_snap = hash;
    parallel_for(static_cast<size_t>(seq_len), [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            uint64_t mix = hash_snap ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL);
            token_ids[static_cast<int>(i)] = static_cast<int>(mix % static_cast<uint64_t>(vocab_size));
            pos_ids[static_cast<int>(i)] = static_cast<int>(i);
        }
    });

    const int rounds = 2;
    uint64_t acc = 0;
    for (int r = 0; r < rounds; ++r) {
        for (int i = 0; i < seq_len; ++i) {
            const uint64_t t = static_cast<uint64_t>(token_ids[i] + pos_ids[i] + r);
            acc ^= (t * 1315423911ULL) + (acc << 5) + (acc >> 2);
        }
    }

    g_sink += hash + acc + static_cast<uint64_t>(token_ids[seq_len / 2])
              + static_cast<uint64_t>(pos_ids[seq_len / 3]);

    std::free(prompt);
    std::free(token_ids);
    std::free(pos_ids);
    return 0;
}
