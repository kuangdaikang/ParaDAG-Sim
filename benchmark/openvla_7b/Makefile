PARADAG_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../..)
BUILD    = build

# Match power_model.cpu.num_cores in config.yaml (threads spawned at runtime).
CTP_CPU_THREADS ?= 12
# OpenVLA-only: min loop iterations per pthread context (larger => fewer workers; eases gem5 SE).
CTP_CPU_MIN_ITERS_PER_THREAD ?= 4096

CPU_CXX      := aarch64-linux-gnu-g++
CPU_CXXFLAGS := -O2 -std=c++17 -static -no-pie -pthread -DCTP_CPU_THREADS=$(CTP_CPU_THREADS) -DCTP_CPU_MIN_ITERS_PER_THREAD=$(CTP_CPU_MIN_ITERS_PER_THREAD)
CPU_LDFLAGS  := -lm -static -pthread \
                -Wl,--whole-archive -lpthread -Wl,--no-whole-archive \
                -static-libstdc++ -static-libgcc

CUDA_INSTALL_PATH ?= /usr/local/cuda
GPU_NVCC      ?= $(CUDA_INSTALL_PATH)/bin/nvcc
GPGPUSIM_CONFIG ?= $(PARADAG_ROOT)/backend/gpgpu-sim_distribution/configs/tested-cfgs/SM86_RTX3070/gpgpusim.config
GPGPUSIM_LIBDIR ?= $(PARADAG_ROOT)/backend/gpgpu-sim_distribution/lib/gcc-13.3.0/cuda-12080/release
GPGPUSIM_LIBCUDART ?= $(GPGPUSIM_LIBDIR)/libcudart.so
GPU_NVCCFLAGS ?= -O2 -std=c++17 -gencode arch=compute_86,code=compute_86 -cudart=none -Igpu -I../gpu_sim
GPU_LDFLAGS   ?= -L$(GPGPUSIM_LIBDIR) -lcudart

CPU_TARGETS = \
	$(BUILD)/cpu_image_preprocess_cpu \
	$(BUILD)/cpu_prompt_tokenize_cpu \
	$(BUILD)/cpu_prefill_host_setup_cpu \
	$(BUILD)/cpu_action_detokenize_cpu

# I/O: 28x28, prefill_seq=4, decode_steps=7.
GPU_TARGETS = \
	$(BUILD)/gpu_prefill_vision_dinov2_gpu \
	$(BUILD)/gpu_prefill_vision_siglip_gpu \
	$(BUILD)/gpu_prefill_projector_fusion_gpu \
	$(BUILD)/gpu_prefill_decoder_g0_gpu \
	$(BUILD)/gpu_prefill_decoder_g1_gpu \
	$(BUILD)/gpu_prefill_decoder_g2_gpu \
	$(BUILD)/gpu_prefill_decoder_g3_gpu \
	$(BUILD)/gpu_prefill_lm_head_gpu \
	$(BUILD)/gpu_decode1_bootstrap_gpu \
	$(BUILD)/gpu_decode1_decoder_g0_gpu \
	$(BUILD)/gpu_decode1_decoder_g1_gpu \
	$(BUILD)/gpu_decode1_decoder_g2_gpu \
	$(BUILD)/gpu_decode1_decoder_g3_gpu \
	$(BUILD)/gpu_decode1_lm_head_gpu \
	$(BUILD)/gpu_decode2_bootstrap_gpu \
	$(BUILD)/gpu_decode2_decoder_g0_gpu \
	$(BUILD)/gpu_decode2_decoder_g1_gpu \
	$(BUILD)/gpu_decode2_decoder_g2_gpu \
	$(BUILD)/gpu_decode2_decoder_g3_gpu \
	$(BUILD)/gpu_decode2_lm_head_gpu \
	$(BUILD)/gpu_decode3_bootstrap_gpu \
	$(BUILD)/gpu_decode3_decoder_g0_gpu \
	$(BUILD)/gpu_decode3_decoder_g1_gpu \
	$(BUILD)/gpu_decode3_decoder_g2_gpu \
	$(BUILD)/gpu_decode3_decoder_g3_gpu \
	$(BUILD)/gpu_decode3_lm_head_gpu \
	$(BUILD)/gpu_decode4_bootstrap_gpu \
	$(BUILD)/gpu_decode4_decoder_g0_gpu \
	$(BUILD)/gpu_decode4_decoder_g1_gpu \
	$(BUILD)/gpu_decode4_decoder_g2_gpu \
	$(BUILD)/gpu_decode4_decoder_g3_gpu \
	$(BUILD)/gpu_decode4_lm_head_gpu \
	$(BUILD)/gpu_decode5_bootstrap_gpu \
	$(BUILD)/gpu_decode5_decoder_g0_gpu \
	$(BUILD)/gpu_decode5_decoder_g1_gpu \
	$(BUILD)/gpu_decode5_decoder_g2_gpu \
	$(BUILD)/gpu_decode5_decoder_g3_gpu \
	$(BUILD)/gpu_decode5_lm_head_gpu \
	$(BUILD)/gpu_decode6_bootstrap_gpu \
	$(BUILD)/gpu_decode6_decoder_g0_gpu \
	$(BUILD)/gpu_decode6_decoder_g1_gpu \
	$(BUILD)/gpu_decode6_decoder_g2_gpu \
	$(BUILD)/gpu_decode6_decoder_g3_gpu \
	$(BUILD)/gpu_decode6_lm_head_gpu \
	$(BUILD)/gpu_decode7_bootstrap_gpu \
	$(BUILD)/gpu_decode7_decoder_g0_gpu \
	$(BUILD)/gpu_decode7_decoder_g1_gpu \
	$(BUILD)/gpu_decode7_decoder_g2_gpu \
	$(BUILD)/gpu_decode7_decoder_g3_gpu \
	$(BUILD)/gpu_decode7_lm_head_gpu

.PHONY: all cpu gpu clean

all: cpu gpu

cpu: $(CPU_TARGETS)

gpu: $(GPU_TARGETS) $(BUILD)/gpgpusim.config $(BUILD)/libcudart.so.12

$(BUILD)/cpu_image_preprocess_cpu: cpu/1.cpp | $(BUILD)
	$(CPU_CXX) $(CPU_CXXFLAGS) -o $@ $< $(CPU_LDFLAGS)

$(BUILD)/cpu_prompt_tokenize_cpu: cpu/2.cpp | $(BUILD)
	$(CPU_CXX) $(CPU_CXXFLAGS) -o $@ $< $(CPU_LDFLAGS)

$(BUILD)/cpu_prefill_host_setup_cpu: cpu/3.cpp | $(BUILD)
	$(CPU_CXX) $(CPU_CXXFLAGS) -o $@ $< $(CPU_LDFLAGS)

$(BUILD)/cpu_action_detokenize_cpu: cpu/4.cpp | $(BUILD)
	$(CPU_CXX) $(CPU_CXXFLAGS) -o $@ $< $(CPU_LDFLAGS)

$(BUILD)/%_gpu: gpu/%.cu | $(BUILD)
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
