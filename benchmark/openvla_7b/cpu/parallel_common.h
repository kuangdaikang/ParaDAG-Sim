#pragma once

/* Shared threading for OpenVLA CPU stubs.
 *
 * ShViT-style goal: fan out heavy image/tensor loops across cores while avoiding
 * pathological pthread fan-out on tiny workloads (hurts gem5 syscall-emulation SE
 * and adds simulation noise). Threads are capped by both CTP_CPU_THREADS and by
 * a minimum iteration budget per spawned context (CTP_CPU_MIN_ITERS_PER_THREAD).
 */

#include <algorithm>
#include <cstddef>
#include <thread>
#include <vector>

#ifndef CTP_CPU_THREADS
#define CTP_CPU_THREADS 12
#endif

#ifndef CTP_CPU_MIN_ITERS_PER_THREAD
#define CTP_CPU_MIN_ITERS_PER_THREAD 4096u
#endif

namespace ctp_openvla {

inline size_t parallel_thread_count(size_t total)
{
    if (total <= 1u) {
        return 1u;
    }
    constexpr size_t kCap = static_cast<size_t>(CTP_CPU_THREADS);
    const size_t min_chunk = static_cast<size_t>(CTP_CPU_MIN_ITERS_PER_THREAD);
    const size_t by_work = (total + min_chunk - 1u) / min_chunk;
    return std::max(size_t{1}, std::min(kCap, by_work));
}

template <typename Fn>
inline void parallel_for(size_t total, Fn&& body)
{
    const size_t threads = parallel_thread_count(total);
    if (threads <= 1u) {
        if (total > 0u) {
            body(0, total);
        }
        return;
    }

    const size_t chunk = (total + threads - 1u) / threads;
    std::vector<std::thread> workers;
    workers.reserve(threads - 1u);
    for (size_t t = 0; t + 1u < threads; ++t) {
        const size_t begin = t * chunk;
        const size_t end = std::min(begin + chunk, total);
        if (begin < end) {
            workers.emplace_back(body, begin, end);
        }
    }
    const size_t last_begin = (threads - 1u) * chunk;
    const size_t last_end = std::min(last_begin + chunk, total);
    if (last_begin < last_end) {
        body(last_begin, last_end);
    }
    for (auto& w : workers) {
        if (w.joinable()) {
            w.join();
        }
    }
}

} // namespace ctp_openvla
