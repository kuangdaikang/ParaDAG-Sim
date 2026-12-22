# ParaDAG-Sim

ParaDAG-Sim 是面向异构多芯粒系统设计探索的仿真框架。它将工作负载表示为由计算阶段组成的有向无环图（DAG），并行仿真各阶段，再根据数据依赖、跨芯粒传输延迟和芯粒占用情况重建系统时间线。

通过这条时间线，可以分析端到端延迟、关键路径、芯粒利用率和功耗，判断一次设计调整能否缩短应用的执行时间。例如，更快的互连可以让数据提前到达，但如果目标 GPU 仍在执行其他任务，后续计算就无法提前开始。

## 快速开始

在 Linux 上准备 Git、CMake 3.16 或更高版本、支持 C++17 的编译器和 Python 3。构建核心框架和运行测试无需下载仿真后端。

```bash
git clone https://github.com/kuangdaikang/ParaDAG-Sim.git
cd ParaDAG-Sim
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
(cd build && ctest --output-on-failure)
```

[测试集](tests/)覆盖 DAG 校验、就绪时间调度、阶段缓存、后端错误处理、网络时序和系统报告。测试脚本会从仓库根目录下的 `build/` 查找可执行程序，请使用上面的构建目录。

想先了解调度过程，可以看[系统报告测试](tests/test_system_report.py)中的四阶段示例。A 和 B 没有数据依赖，但共用一颗芯粒，因此 B 需要等待 A 执行完毕。最终关键路径为 `A → B → D`，总延迟为 28 ns，其中 `A → B` 来自资源占用，`B → D` 来自数据依赖。

## 仿真流程

1. **解析工作负载**。[配置加载器](src/benchmark_loader.cc)读取芯粒、阶段和依赖关系，校验 DAG，并为各阶段绑定仿真输入。
2. **并行仿真阶段**。[阶段仿真器](src/parallel_stage_simulator.cc)通过[后端接口](src/bridge_scripts/)获取各阶段的执行时长和活动统计。只要输入已知，即使两个阶段存在依赖，也可以在主机上并行测量它们的执行时长。
3. **估算通信延迟**。启用 PopNet 时，框架先用分析模型进行初步调度，再把跨芯粒消息的注入时刻、起点、终点和字节数汇总为一条流量轨迹，交给 PopNet 模拟网络争用。
4. **重建系统时序**。[调度器](src/dag_scheduler.cc)使用更新后的传输延迟重新调度。每颗芯粒一次执行一个阶段。阶段需要等到全部输入到齐、目标芯粒空闲后才能开始。框架据此计算关键路径和利用率，并结合[功耗模型](src/power_model.cc)估算功耗与能耗。

这一流程适用于**阶段可分离**的工作负载，即输入和芯粒配置固定时，数据到达时间可以改变阶段何时开始，但不会改变阶段本身的执行时长。只改变互连拓扑时，可以复用已有的阶段结果。如果数据到达时刻会改变控制流或任务分配，固定的阶段时长就难以描述实际执行过程。

## 配置仿真后端

四个后端通过 Git 子模块管理。主仓库记录[版本清单](backend/manifest.json)和[适配补丁](backend/patches/)。在仓库根目录执行以下命令，检出固定版本并应用补丁。

```bash
git submodule update --init --depth 1 --jobs 4
python3 scripts/apply_backend_patches.py
```

[补丁脚本](scripts/apply_backend_patches.py)会先检查各子模块的提交和补丁状态，跳过已经应用的补丁。脚本不会编译后端。请根据工作负载选择所需的后端，并按各上游项目的说明安装构建依赖。

| 后端 | 用途 | 接入方式 |
| --- | --- | --- |
| [gem5](backend/gem5) | CPU 阶段 | 执行面向目标指令集编译的程序 |
| [GPGPU-Sim](backend/gpgpu-sim_distribution) | GPU 阶段 | 通过仿真运行库执行 CUDA 程序 |
| [SCALE-Sim](backend/SCALE-Sim) | DNN 加速器阶段 | 安装 Python 依赖后直接使用子模块源码 |
| [PopNet](backend/popnet_chiplet) | 跨芯粒通信 | 根据拓扑、路由和流量轨迹计算消息延迟 |

## 运行 SHViT-S1

[SHViT-S1](benchmark/shvit_s1/) 将推理划分为 3 个 CPU 阶段和 6 个 GPU 阶段，使用 PopNet 模拟跨芯粒传输。完成子模块初始化和补丁应用后，构建该示例所需的三个后端。

```bash
scons -C backend/gem5 build/ALL/gem5.opt -j8
(cd backend/gpgpu-sim_distribution && source ./setup_environment release && make -j8)
cmake -S backend/popnet_chiplet -B backend/popnet_chiplet/build
cmake --build backend/popnet_chiplet/build -j8
```

[基准程序的 Makefile](benchmark/shvit_s1/Makefile) 使用 `aarch64-linux-gnu-g++` 编译 CPU 程序，使用 CUDA 12 的 `nvcc` 编译 GPU 程序。请确认 `CUDA_INSTALL_PATH` 和 `GPGPUSIM_LIBDIR` 与本机的 CUDA 安装目录和 GPGPU-Sim 运行库目录一致。若修改 CPU 核数，请同步调整 `CTP_CPU_THREADS` 和[配置](benchmark/shvit_s1/config.yaml)中的 `power_model.cpu.num_cores`。

```bash
make -C benchmark/shvit_s1 cpu gpu
./run.sh shvit_s1 4
```

[run.sh](run.sh) 的前两个参数是基准目录名和主机仿真线程数，第三个参数可指定生成的 JSON 报告路径。上面的运行命令等价于：

```bash
./build/chiplet_sim --benchmark-dir benchmark/shvit_s1 --threads 4
```

`--threads` 控制主机并行仿真的线程数，不改变目标芯粒的数量或核数。直接调用 `chiplet_sim` 时，默认使用一个线程。可通过 `--report-json` 指定报告路径，或通过 `--stage-cache` 加载已有的阶段缓存。复用缓存前，请核对工作负载输入、阶段划分和芯粒配置。

## 工作负载配置

[benchmark/](benchmark/) 还提供了 [Qwen2.5-0.5B](benchmark/qwen2_5_0_5b/config.yaml)、[Qwen2.5-3B](benchmark/qwen2_5_3b/config.yaml) 和 [OpenVLA-7B](benchmark/openvla_7b/config.yaml) 的配置，可参考其中的阶段划分、芯粒映射与通信量设置。

每个基准目录使用 `config.yaml` 或 `config.yml` 描述工作负载。建议以现有配置为起点，按以下字段调整。

| 字段 | 含义 |
| --- | --- |
| `chiplets` | 每颗芯粒的编号、类型和名称 |
| `stages` | 每个阶段的标识、索引、目标芯粒和后端输入 |
| `depends_on` | 当前阶段的前驱列表，可按依赖边指定传输字节数 |
| `transfer_bytes` | 生产者向每个后继发送的默认字节数 |
| `interconnect` | 互连模式、拓扑、路由、时钟频率及芯粒到网络节点的映射 |
| `power_model` | 芯粒与互连的功耗模型参数 |

例如，`depends_on: [A:4096, B]` 表示当前阶段依赖 A 和 B。来自 A 的边传输 4096 字节，来自 B 的边使用 B 的 `transfer_bytes`。只有跨芯粒且字节数大于零的边才产生显式网络传输，其他边仍保留执行顺序约束。

## 解读仿真报告

先看 `parallel_total_ns` 和 `critical_path`，再沿关键路径查看每个阶段在等待数据还是等待芯粒。报告中的时间单位为 ns，功率单位为 mW，能量单位为 nJ。

| JSON 字段 | 含义 |
| --- | --- |
| `parallel_total_ns` | 目标系统从开始到最后一个阶段完成的时间，与主机运行仿真所耗的时间不同 |
| `stage_results` | 各阶段的时长、后端、结果来源和活动统计 |
| `timeline` | 数据就绪、芯粒可用、开始和结束时刻，以及资源等待时间 |
| `critical_path`、`critical_edges` | 一条决定总延迟的路径及其数据依赖边和资源约束边 |
| `critical_path_transfer_ns` | 该关键路径上跨芯粒传输的累计延迟 |
| `transfers` | 各次传输的字节数、初步调度的注入信息和最终重建的到达时刻 |
| `chiplets` | 各芯粒的忙碌时间、利用率和能耗估计 |
| `system_avg_power_mw`、`system_energy_nj` | 模型估算的系统平均功耗和总能耗 |

启用 PopNet 时，框架只对初步调度生成的流量轨迹执行一次网络仿真。最终调度会更新生产者完成时刻和数据到达时刻，但不会再次向 PopNet 提交流量。
