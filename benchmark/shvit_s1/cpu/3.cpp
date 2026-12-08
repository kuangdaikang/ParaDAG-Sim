/* ShViT-S1 CPU Stage 3: postprocess output with reshape view + argmax.
 *
 * The argmax over 1000 logits is split into per-thread tile reductions; a
 * final pass picks the global maximum so multiple cores share the work
 * without an unprotected race.
 */

#include <atomic>
#include <cstdint>
#include <cstdlib>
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
    const int classes = 1000;

    float* logits = static_cast<float*>(std::malloc(static_cast<size_t>(classes) * sizeof(float)));
    if (!logits) return 0;

    // Materialize logits in parallel: each tile owns a disjoint slice so the
    // synthetic deterministic generator can run concurrently.
    parallel_for(static_cast<size_t>(classes), [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            const uint32_t x = static_cast<uint32_t>(
                static_cast<uint32_t>(i) * 2654435761u + 2246822519u);
            logits[i] = static_cast<float>(x & 0xFFFFu) * (1.0f / 65535.0f);
        }
    });

    // Per-tile partial reductions, then merge serially to mimic
    // np.argmax(flat[0]) without atomics on the inner loop.
    constexpr size_t kThreads = CTP_CPU_THREADS;
    std::vector<std::pair<int, float>> tile_best(kThreads, {0, -1.0f});
    std::vector<uint64_t> tile_acc(kThreads, 0);

    const size_t total = static_cast<size_t>(classes);
    const size_t chunk = (total + kThreads - 1) / kThreads;
    std::vector<std::thread> workers;
    workers.reserve(kThreads - 1);

    auto reduce_tile = [&](size_t tid, size_t begin, size_t end) {
        int best_idx = static_cast<int>(begin);
        float best_val = -1.0f;
        uint64_t acc = 0;
        for (size_t i = begin; i < end; ++i) {
            const float v = logits[i];
            if (v > best_val) {
                best_val = v;
                best_idx = static_cast<int>(i);
            }
            acc += static_cast<uint64_t>(v * 10000.0f) + static_cast<uint64_t>(i);
        }
        tile_best[tid] = {best_idx, best_val};
        tile_acc[tid] = acc;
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
    float best_val = -1.0f;
    uint64_t acc = 0x243f6a8885a308d3ULL;
    for (size_t t = 0; t < kThreads; ++t) {
        if (tile_best[t].second > best_val) {
            best_val = tile_best[t].second;
            best_idx = tile_best[t].first;
        }
        acc += tile_acc[t];
    }

    g_sink += acc + static_cast<uint64_t>(best_idx) + static_cast<uint64_t>(best_val * 100000.0f);
    std::free(logits);
    return 0;
}
