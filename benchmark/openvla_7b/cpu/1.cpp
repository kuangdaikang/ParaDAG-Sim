/* OpenVLA-7B CPU Stage 1: image load + dual-branch preprocess for DINO/SigLIP. */

#include "parallel_common.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#ifndef CTP_CPU_THREADS
#define CTP_CPU_THREADS 12
#endif

static volatile uint64_t g_sink = 0;

namespace {
constexpr int kImageH = 28;
constexpr int kImageW = 28;
constexpr size_t kPixels = static_cast<size_t>(kImageH) * static_cast<size_t>(kImageW);
constexpr size_t kBranchElems = kPixels * 3ULL;
}

int main()
{
    uint8_t* image_rgb = static_cast<uint8_t*>(std::malloc(kBranchElems));
    uint16_t* dino_tensor = static_cast<uint16_t*>(std::malloc(kBranchElems * sizeof(uint16_t)));
    uint16_t* siglip_tensor = static_cast<uint16_t*>(std::malloc(kBranchElems * sizeof(uint16_t)));
    if (!image_rgb || !dino_tensor || !siglip_tensor) {
        std::free(image_rgb);
        std::free(dino_tensor);
        std::free(siglip_tensor);
        return 0;
    }

    ctp_openvla::parallel_for(kImageH, [&](size_t y_begin, size_t y_end) {
        for (size_t y = y_begin; y < y_end; ++y) {
            for (int x = 0; x < kImageW; ++x) {
                const size_t idx = (y * static_cast<size_t>(kImageW) + static_cast<size_t>(x)) * 3ULL;
                image_rgb[idx + 0] = static_cast<uint8_t>((x * 3 + static_cast<int>(y) * 5 + 17) & 0xFF);
                image_rgb[idx + 1] = static_cast<uint8_t>((x * 7 + static_cast<int>(y) * 11 + 29) & 0xFF);
                image_rgb[idx + 2] = static_cast<uint8_t>((x * 13 + static_cast<int>(y) * 17 + 43) & 0xFF);
            }
        }
    });

    ctp_openvla::parallel_for(kBranchElems, [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            const uint8_t px = image_rgb[i];
            dino_tensor[i] = static_cast<uint16_t>(((static_cast<unsigned>(px) << 4) ^ 0x155u) & 0xFFFFu);
            siglip_tensor[i] = static_cast<uint16_t>(((static_cast<unsigned>(255 - px) << 3) ^ 0x2A3u) & 0xFFFFu);
        }
    });

    uint64_t acc = 1469598103934665603ULL;
    for (size_t i = 0; i < kBranchElems; ++i) {
        const uint16_t dino = dino_tensor[i];
        const uint16_t siglip = siglip_tensor[i];
        if ((i & 63ULL) == 0ULL) {
            acc ^= static_cast<uint64_t>(dino) << ((i >> 6) & 7ULL);
            acc += static_cast<uint64_t>(siglip) * 1315423911ULL;
        }
    }

    g_sink += acc + dino_tensor[kBranchElems / 2] + siglip_tensor[kBranchElems / 3];

    std::free(image_rgb);
    std::free(dino_tensor);
    std::free(siglip_tensor);
    return 0;
}
