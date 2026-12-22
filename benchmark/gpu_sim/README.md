# Qwen 和 OpenVLA 的共享 CUDA 算子

[Qwen2.5-0.5B](../qwen2_5_0_5b/gpu/)、[Qwen2.5-3B](../qwen2_5_3b/gpu/) 和 [OpenVLA-7B](../openvla_7b/gpu/) 的 GPU 阶段共用本目录的 CUDA 头文件。各阶段的 `.cu` 文件指定模型参数和执行计划，调用共享算子完成计算。每个阶段单独编译成一个可执行程序，供 GPGPU-Sim 仿真。

| 文件 | 用途 |
| --- | --- |
| [cuda_check.cuh](cuda_check.cuh) | 检查 CUDA API 返回值，提供 GPGPU-Sim 运行库识别标记 |
| [qwen2_kernels.cuh](qwen2_kernels.cuh) | 实现词嵌入、RMSNorm、RoPE、注意力、SwiGLU 和输出层等算子 |
| [openvla_kernels.cuh](openvla_kernels.cuh) | 实现视觉编码、特征融合与投影，语言解码部分复用 Qwen 的算子 |
| [generated_manifest.json](generated_manifest.json) | 按工作负载列出各 GPU 阶段的 CUDA 源文件 |

各基准的 Makefile 通过 `-I../gpu_sim` 引入这些头文件。准备好 CUDA 工具链和 GPGPU-Sim 运行库后，可从仓库根目录按需编译 GPU 阶段。

```bash
make -C benchmark/qwen2_5_0_5b gpu
make -C benchmark/qwen2_5_3b gpu
make -C benchmark/openvla_7b gpu
```

如果只修改了共享头文件，使用 `make -B -C benchmark/qwen2_5_3b gpu` 等命令强制重新编译受影响的基准。
