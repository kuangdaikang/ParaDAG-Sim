/* ShViT-S1 CPU Stage 1: build_input_tensor() preprocessing.
 *
 * Mirrors run_shvit_s1_latency.py dataflow:
 *   RGB buffer -> /255 -> normalize -> HWC->NCHW -> astype(input dtype)
 *
 * The real script executes most per-pixel work inside optimized C/C++ kernels
 * (Pillow/NumPy). To stay faithful, we keep the same transforms while using a
 * branch-light LUT path that approximates optimized library kernels and we
 * fan the per-pixel loop out across multiple threads so that gem5 schedules
 * thread contexts onto the 12 Orin CPU cores instead of leaving them idle.
 */

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#ifndef CTP_CPU_THREADS
#define CTP_CPU_THREADS 12
#endif

static volatile uint64_t g_sink = 0;

static void scramble_tile(uint8_t* image_hwc, size_t begin, size_t end)
{
    // Same LCG-style scramble as the original serial loop, but each tile owns
    // a disjoint stride-window so concurrent writes never alias.
    uint32_t state = 0x1234abcdU + static_cast<uint32_t>(begin);
    for (size_t i = begin; i < end; i += 257ULL) {
        state = state * 1664525U + 1013904223U;
        image_hwc[i] = static_cast<uint8_t>(state & 0xFFU);
    }
}

static void normalize_tile(const uint8_t* image_hwc,
                           uint16_t* dst_c0,
                           uint16_t* dst_c1,
                           uint16_t* dst_c2,
                           const uint16_t* lut0,
                           const uint16_t* lut1,
                           const uint16_t* lut2,
                           size_t hw_begin,
                           size_t hw_end)
{
    for (size_t hw = hw_begin; hw < hw_end; ++hw) {
        const size_t base = hw * 3ULL;
        dst_c0[hw] = lut0[image_hwc[base + 0ULL]];
        dst_c1[hw] = lut1[image_hwc[base + 1ULL]];
        dst_c2[hw] = lut2[image_hwc[base + 2ULL]];
    }
}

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
    const int c = 3;
    const int h = 224;
    const int w = 224;
    const size_t hw_size = static_cast<size_t>(h) * static_cast<size_t>(w);
    const size_t dst_n = static_cast<size_t>(c) * hw_size;

    uint8_t* image_hwc = static_cast<uint8_t*>(std::malloc(dst_n));
    uint16_t* tensor_nchw_fp16 = static_cast<uint16_t*>(std::malloc(dst_n * sizeof(uint16_t)));
    if (!image_hwc || !tensor_nchw_fp16) {
        std::free(image_hwc);
        std::free(tensor_nchw_fp16);
        return 0;
    }

    std::memset(image_hwc, 127, dst_n);
    parallel_for(dst_n, [&](size_t begin, size_t end) {
        scramble_tile(image_hwc, begin, end);
    });

    const float mean[3] = {0.485f, 0.456f, 0.406f};
    const float stdv[3] = {0.229f, 0.224f, 0.225f};
    uint16_t norm_lut[3][256];
    for (int ch = 0; ch < 3; ++ch) {
        for (int px = 0; px < 256; ++px) {
            const float v = ((static_cast<float>(px) * (1.0f / 255.0f)) - mean[ch]) / stdv[ch];
            const float shifted = (v + 8.0f) * 1024.0f;
            norm_lut[ch][px] = static_cast<uint16_t>(shifted);
        }
    }

    uint16_t* dst_c0 = tensor_nchw_fp16 + 0ULL * hw_size;
    uint16_t* dst_c1 = tensor_nchw_fp16 + 1ULL * hw_size;
    uint16_t* dst_c2 = tensor_nchw_fp16 + 2ULL * hw_size;
    const uint16_t* lut0 = norm_lut[0];
    const uint16_t* lut1 = norm_lut[1];
    const uint16_t* lut2 = norm_lut[2];

    parallel_for(hw_size, [&](size_t begin, size_t end) {
        normalize_tile(image_hwc, dst_c0, dst_c1, dst_c2, lut0, lut1, lut2, begin, end);
    });

    uint64_t acc = 0;
    for (size_t i = 0; i < dst_n; i += 512ULL) {
        acc += static_cast<uint64_t>(tensor_nchw_fp16[i]);
    }

    g_sink += acc + tensor_nchw_fp16[dst_n / 2];
    std::free(image_hwc);
    std::free(tensor_nchw_fp16);
    return 0;
}
