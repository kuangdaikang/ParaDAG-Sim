PARADAG_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../..)
BUILD    = build

# Match power_model.cpu.num_cores in config.yaml (threads spawned at runtime).
CTP_CPU_THREADS ?= 12

CPU_CXX      := aarch64-linux-gnu-g++
CPU_CXXFLAGS := -O2 -std=c++17 -static -no-pie -pthread -DCTP_CPU_THREADS=$(CTP_CPU_THREADS)
CPU_LDFLAGS  := -lm -static -pthread \
                -Wl,--whole-archive -lpthread -Wl,--no-whole-archive \
                -static-libstdc++ -static-libgcc

CUDA_INSTALL_PATH ?= /usr/local/cuda
GPU_NVCC      ?= $(CUDA_INSTALL_PATH)/bin/nvcc
GPGPUSIM_CONFIG ?= $(PARADAG_ROOT)/backend/gpgpu-sim_distribution/configs/tested-cfgs/SM86_RTX3070/gpgpusim.config
GPGPUSIM_LIBDIR ?= $(PARADAG_ROOT)/backend/gpgpu-sim_distribution/lib/gcc-13.3.0/cuda-12080/release
GPGPUSIM_LIBCUDART ?= $(GPGPUSIM_LIBDIR)/libcudart.so
GPU_NVCCFLAGS ?= -O2 -std=c++17 -gencode arch=compute_86,code=compute_86 -cudart=none -Igpu
GPU_LDFLAGS   ?= -L$(GPGPUSIM_LIBDIR) -lcudart

CPU_TARGETS = \
	$(BUILD)/cpu_preprocess_cpu \
	$(BUILD)/cpu_infer_host_setup_cpu \
	$(BUILD)/cpu_postprocess_cpu

GPU_TARGETS = \
	$(BUILD)/gpu_stem_embed_gpu \
	$(BUILD)/gpu_backbone_stage_a0_gpu \
	$(BUILD)/gpu_backbone_stage_a1_gpu \
	$(BUILD)/gpu_backbone_stage_b0_gpu \
	$(BUILD)/gpu_backbone_stage_b1_gpu \
	$(BUILD)/gpu_head_gpu

.PHONY: all cpu gpu clean

all: cpu gpu

cpu: $(CPU_TARGETS)

gpu: $(GPU_TARGETS) $(BUILD)/gpgpusim.config $(BUILD)/libcudart.so.12

$(BUILD)/cpu_preprocess_cpu: cpu/1.cpp | $(BUILD)
	$(CPU_CXX) $(CPU_CXXFLAGS) -o $@ $< $(CPU_LDFLAGS)

$(BUILD)/cpu_infer_host_setup_cpu: cpu/2.cpp | $(BUILD)
	$(CPU_CXX) $(CPU_CXXFLAGS) -o $@ $< $(CPU_LDFLAGS)

$(BUILD)/cpu_postprocess_cpu: cpu/3.cpp | $(BUILD)
	$(CPU_CXX) $(CPU_CXXFLAGS) -o $@ $< $(CPU_LDFLAGS)

$(BUILD)/%_gpu: gpu/%.cu gpu/common.cuh | $(BUILD)
	$(GPU_NVCC) $(GPU_NVCCFLAGS) -o $@ $< $(GPU_LDFLAGS)

$(BUILD)/gpgpusim.config: | $(BUILD)
	@if [ ! -f "$(GPGPUSIM_CONFIG)" ]; then echo "missing GPGPUSIM_CONFIG=$(GPGPUSIM_CONFIG)"; exit 1; fi
	ln -sf $(GPGPUSIM_CONFIG) $@

$(BUILD)/libcudart.so.12: | $(BUILD)
	@if [ ! -f "$(GPGPUSIM_LIBCUDART)" ]; then echo "missing GPGPUSIM_LIBCUDART=$(GPGPUSIM_LIBCUDART)"; exit 1; fi
	ln -sf $(GPGPUSIM_LIBCUDART) $@

$(BUILD):
	mkdir -p $(BUILD)

clean:
	rm -f $(CPU_TARGETS) $(GPU_TARGETS) $(BUILD)/gpgpusim.config $(BUILD)/libcudart.so.12
