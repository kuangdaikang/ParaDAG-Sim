/* ShViT-S1 CPU Stage 2: runner.infer() CPU-side setup before GPU kernels.
 *
 * Mirrors the host work before execute_async_v3 dominates:
 *   set_input_shape / resolve output shapes
 *   cudaMalloc for input/output tensors
 *   set_tensor_address
 *   enqueue H2D copy and execute_async_v3 launch bookkeeping
 *
 * GPU kernels and the final D2H transfer are modeled by GPU stages and the
 * following transfer edge, so this stage stays host-overhead focused. The
 * heavy descriptor-assembly loop is fanned out across multiple threads so
 * gem5 schedules thread contexts onto the available cores; the small
 * dependency-laden setup logic stays serial.
 */

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#ifndef CTP_CPU_THREADS
#define CTP_CPU_THREADS 12
#endif

static volatile uint64_t g_sink = 0;

static inline uint64_t mix_u64(uint64_t x)
{
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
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
    const int input_shape[4] = {1, 3, 224, 224};
    const int output_shape[2] = {1, 1000};
    const int num_io_tensors = 2; // one input + one output
    const size_t input_bytes = 1ULL * 3ULL * 224ULL * 224ULL * sizeof(uint16_t);
    const size_t output_bytes = 1ULL * 1000ULL * sizeof(float);

    uint64_t* tensor_addrs = static_cast<uint64_t*>(std::malloc(static_cast<size_t>(num_io_tensors) * sizeof(uint64_t)));
    uint8_t* launch_desc = static_cast<uint8_t*>(std::malloc(32ULL * 1024ULL));
    uint8_t* tensor_meta = static_cast<uint8_t*>(std::malloc(8ULL * 1024ULL));
    if (!tensor_addrs || !launch_desc || !tensor_meta) {
        std::free(tensor_addrs);
        std::free(launch_desc);
        std::free(tensor_meta);
        return 0;
    }
    std::memset(tensor_meta, 0x3f, 8ULL * 1024ULL);

    uint64_t checksum = 0x9e3779b97f4a7c15ULL;

    // Emulate set_input_shape and output-shape resolution. Tiny and dependency
    // ordered, keep serial.
    for (int i = 0; i < 4; ++i) {
        checksum ^= mix_u64(static_cast<uint64_t>(input_shape[i] + i));
    }
    for (int i = 0; i < 2; ++i) {
        checksum ^= mix_u64(static_cast<uint64_t>(output_shape[i] + i + 17));
    }

    // Emulate set_tensor_address for IO tensors.
    for (int i = 0; i < num_io_tensors; ++i) {
        tensor_addrs[i] = 0x40000000ULL + static_cast<uint64_t>(i) * 0x100000ULL;
        checksum ^= mix_u64(tensor_addrs[i] ^ static_cast<uint64_t>(i));
    }

    // Emulate cudaMalloc/set_tensor_address bookkeeping for input and output.
    const size_t tensor_bytes[num_io_tensors] = {input_bytes, output_bytes};
    for (int i = 0; i < num_io_tensors; ++i) {
        for (size_t off = 0; off < 4096ULL; off += 64ULL) {
            checksum ^= mix_u64(tensor_addrs[i] + tensor_bytes[i] + off);
        }
    }

    // Emulate TensorRT enqueue setup: descriptor assembly and H2D launch
    // metadata. The descriptor buffer is the dominant memory-touching loop in
    // this stage so it is the main candidate for parallelism.
    const size_t desc_bytes = 24ULL * 1024ULL;
    std::atomic<uint64_t> desc_acc{0};
    parallel_for(desc_bytes, [&](size_t begin, size_t end) {
        uint64_t local = 0;
        for (size_t i = begin; i < end; ++i) {
            const uint8_t byte = static_cast<uint8_t>(
                (tensor_addrs[i % static_cast<size_t>(num_io_tensors)] >> (i & 7U)) & 0xFFU);
            launch_desc[i] = byte;
            local += static_cast<uint64_t>(byte + (i & 31U));
        }
        desc_acc.fetch_add(local, std::memory_order_relaxed);
    });
    checksum += desc_acc.load(std::memory_order_relaxed);

    // Tensor metadata fold (small, leave serial; reflects per-op host fix-up
    // that real TensorRT does after descriptor build).
    for (size_t i = 0; i < 8ULL * 1024ULL; i += 16ULL) {
        checksum ^= mix_u64(static_cast<uint64_t>(tensor_meta[i]) + i + input_bytes);
    }

    g_sink += checksum;
    std::free(tensor_addrs);
    std::free(launch_desc);
    std::free(tensor_meta);
    return 0;
}
