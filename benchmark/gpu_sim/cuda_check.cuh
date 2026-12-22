#pragma once

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

__attribute__((used)) const char gpgpusim_cuda_version_marker[] = "libcudart_vanadis.a.12";

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err__),  \
                         __FILE__, __LINE__);                                            \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)
