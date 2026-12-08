# 多芯粒异构集成系统性能功耗协同仿真框架

面向多芯粒异构系统的事务级性能/功耗协同仿真框架。

当前版本采用以下统一流程：
- CPU stage：编译 CPU 源码后交给 gem5 仿真
- GPU stage：直接运行预编译 CUDA 可执行文件，通过 GPGPU-Sim runtime interposition 获取仿真统计
- DNN stage：使用 SCALE-Sim 仿真 DNN 加速器层拓扑

## 目录和容器运行

ParaDAG-Sim 的日常编译和运行使用 `dafa1307cc37`（`orin_env`，挂载 `/workspace`），使用根目录 `build/`。当前可用模型为 gem5、GPGPU-Sim、SCALE-Sim 和 PopNet；CPU 时序仿真使用 gem5。
只有运行官方 LEGOSim 基线时才使用其原容器 `21b86405f742`，这不是 ParaDAG-Sim 的运行入口。头文件位于 `src/include/`；`backend/` 只保存 ParaDAG 实际调用的仿真器，LEGOSim 的模型和框架保留在原目录。
后端来源与入口见 [backend/README.md](backend/README.md)，论文差异与验收见 [PAPER_ALIGNMENT_TODO.md](PAPER_ALIGNMENT_TODO.md)。

首次克隆后先初始化四个后端 submodule，并应用主仓库保存的本地修改：

```bash
git submodule update --init --depth 1 --jobs 4
python3 scripts/apply_backend_patches.py
```

模型版本、补丁说明和后端构建步骤见 [backend/README.md](backend/README.md)。

```bash
# 主流程：进入现代容器
docker exec -it -w /workspace/ParaDAG-Sim dafa1307cc37 bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
make -C benchmark/qwen2_5_0_5b cpu gpu
./run.sh qwen2_5_0_5b 14 outputs/qwen2_5_0_5b_new.json
```

Sniper 后端及其专用 Python 2 运行时已移除。按用户要求，`benchmark/legosim_*` 等现有 benchmark 保持原样，未将其中原有 Sniper 配置迁移到 gem5；这些历史配置当前没有对应运行后端。其他模型的验证结果见 `outputs/sniper-removal/verification.json`。
MLP 的 JSON 头文件和 Transformer 的 LibTorch 是 benchmark 依赖，分别保存在各自 benchmark 的 `third_party/` 中，构建与运行均不再读取 LEGOSim 目录。后端来源清单中的原目录仅是迁移记录。

`benchmark/` 保存仿真输入、当前 stage 可执行文件和可追溯的原始后端统计；
`benchmark_orin/` 保存实机测量程序、原始功率日志与模型输入；`power-ubench/` 保存功耗校准。
`outputs/validation/`、`outputs/dse/` 和 LEGOSim 报告均保留，不以目录日期判断是否无用。
本轮删除了旧的根构建目录、重复探针、Python 缓存、备份 bridge、`ncu.log`、
`pacCountInfo.txt`、PopNet 大型调试日志与 GPU 提取中间文件；明细在 `outputs/cleanup_summary.json`。
`model.onnx`、外部权重和 `.engine` 是实机复现输入，不能作为历史编译垃圾删除。

## 核心设计

1. 每个 stage 只绑定一个 chiplet。
2. stage 仿真与 DAG 调度分离：
- 仿真阶段：所有 stage 完全并行获取各自 latency
- 调度阶段：结合依赖边和跨芯粒传输计算系统级关键路径
3. 跨芯粒传输自动推导：
- 若 A(stage, chiplet=X) 是 B(stage, chiplet=Y) 的前驱、X != Y，且 A.transfer_bytes > 0，则自动生成 X->Y 传输
- 传输字节数使用 A.transfer_bytes
- `transfer_bytes=0` 表示该依赖只建模执行顺序，不产生显式互联 payload

## 架构

```text
benchmark/<name>/config.yml(or config.yaml)
  ├─ cpu/*.cpp                           # CPU stage 源码
  └─ build/<gpu_binary>                  # GPU stage 预编译 CUDA 可执行文件

benchmark_loader
  ├─ 解析配置
  ├─ 绑定预编译 CPU stage 二进制
  └─ 绑定预编译 GPU CUDA binary + workdir + args

parallel_stage_simulator
  ├─ CPU stage -> src/bridge_scripts/gem5_runtime_bridge.py
  ├─ GPU stage -> src/bridge_scripts/gpgpusim_runtime_bridge.py (--gpu-binary, --gpu-workdir, --gpu-args)
  └─ DNN stage -> src/bridge_scripts/scalesim_runtime_bridge.py

dag_scheduler
  └─ stage latency + 传输延迟 + DAG 依赖 -> 系统指标
```

## 快速开始

### 构建

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
```

### 运行

```bash
# 标准流程：加载配置 -> 绑定预编译CPU/GPU二进制 -> 并行仿真 -> DAG调度
./build/chiplet_sim --benchmark-dir benchmark/qwen2_5_0_5b --threads 4

# 可选：指定 JSON 报告输出位置
./build/chiplet_sim --benchmark-dir benchmark/qwen2_5_0_5b --threads 4 --report-json outputs/report.json
```

### 命令行参数

| 参数 | 必选 | 说明 |
|------|------|------|
| `--benchmark-dir <path>` | 是 | 包含 `config.yml` 或 `config.yaml` 的目录 |
| `--threads <N>` | 否 | 并行仿真线程数，默认 1 |
| `--report-json <path>` | 否 | 覆盖默认输出路径（默认 `outputs/<benchmark>.json`） |

## 配置格式

支持 `config.yml` 或 `config.yaml`。

### 顶层字段

| 字段 | 必选 | 说明 |
|------|------|------|
| `name` | 是 | 基准名称 |
| `chiplets` | 是 | 芯粒定义 |
| `stages` | 是 | stage 定义 |
| `power_model` | 否 | 解析式功耗模型参数（CPU/GPU/互连） |

### stage 字段

通用字段：
- `id`
- `index`
- `chiplet`
- `transfer_bytes`
- `depends_on`

CPU stage 字段：
- `src`（必填，CPU 源码路径）

GPU stage 字段：
- `gpu_binary`（必填，预编译 CUDA 可执行文件）
- `gpu_workdir`（可选，默认 benchmark 目录；必须包含 `gpgpusim.config`，除非通过 `CTP_GPGPUSIM_CONFIG` 覆盖）
- `gpu_args`（可选，传给 CUDA 可执行文件的命令行参数）

注意：
- GPU stage 不允许声明 `src`
- `gpu_binary` 必须已经编译完成，并动态链接 CUDA runtime（`-lcudart`）
- GPGPU-Sim 通过 `LD_LIBRARY_PATH` 拦截 `libcudart.so`，应用通常无需为仿真重新编译

### power_model 字段（可选）

```yaml
power_model:
  cpu:
    retire_width: 4.0
    mem_bw_peak_gbps: 120
    coeff_compute_mw: 4200
    coeff_mem_mw: 1800
    coeff_miss_mw: 800
    coeff_ctrl_mw: 500
  gpu:
    dram_bw_peak_gbps: 204.8
    coeff_compute_mw: 5200
    coeff_dram_mw: 2300
    coeff_launch_mw: 350
  generic:
    coeff_util_mw: 900
  interconnect:
    default_epb_pj: 1.2
    txrx_overhead_nj: 50
    hop_energy_scale: 0.1
```

## 配置示例

```yaml
name: yolov5_detect

chiplets:
  - {id: 1, type: cpu, name: "arm_a78"}
  - {id: 2, type: gpu, name: "ampere_gpu"}

stages:
  - id: cpu_preprocess
    index: 1
    chiplet: 1
    src: cpu/1.cpp
    transfer_bytes: 4915200
    depends_on: []

  - id: gpu_stage1
    index: 2
    chiplet: 2
    gpu_binary: build/yolov5_stage1_gpu
    gpu_workdir: .
    gpu_args: "--batch 1 --stage 1"
    transfer_bytes: 4000000
    depends_on: [cpu_preprocess]

  - id: gpu_stage2
    index: 3
    chiplet: 2
    gpu_binary: build/yolov5_stage2_gpu
    gpu_workdir: .
    gpu_args: "--batch 1 --stage 2"
    transfer_bytes: 8568000
    depends_on: [gpu_stage1]

  - id: cpu_postprocess
    index: 4
    chiplet: 1
    src: cpu/2.cpp
    transfer_bytes: 4096
    depends_on: [gpu_stage2]
```

## 完整仿真流程

1. 加载 benchmark 配置并构建 stage/chiplet 模型。
2. 绑定预编译 CPU stage 二进制（默认读取 `benchmark/<name>/build/<stage_id>_cpu`）。
3. 绑定并校验 GPU stage 的预编译 CUDA 可执行文件：
- 解析 `gpu_binary`
- 解析 `gpu_workdir`（默认 benchmark 目录）
- 保留 `gpu_args` 作为执行参数
4. 并行仿真：
- CPU -> gem5 bridge 输出 duration_ns/ipc/cpi/`ctrl_spec_norm`/mem_bw_gbps/cache_miss_rate；`util_hint` = ipc / (num_cores × retire_width)
- GPU -> GPGPU-Sim bridge 输出 duration_ns/compute_util/dram_bw_gbps/cache_miss_rate/kernel_count/gpu_sim_cycles
5. 计算跨芯粒传输延迟。
6. 用解析式功耗模型计算各 stage 动态功耗：整芯片计算 / 访存（含 cache miss）/ 控制与 launch 分项，以及显式互连能耗。
7. DAG 时间线积分得到芯粒/系统平均功率、峰值功率、总能耗。
8. 输出控制台报告和 JSON 报告。

## 网络模型

传输延迟：

- transfer_ns = base_latency_us * 1000 + bytes * 8 / bandwidth_gbps * 1e6

默认参数：
- `bandwidth_gbps = 42.0`
- `base_latency_us = 4.0`

互连能耗（侧路，不影响时延）：

- `interconnect_energy_nj = bytes * 8 * default_epb_pj * hop_factor + txrx_overhead_nj`
- `hop_factor = 1 + (hops - 1) * hop_energy_scale`

## 功耗分解语义

用户通过 `--stage-cache <json>`（或 `CTP_STAGE_CACHE`）显式复用 stage 结果，是否适用由用户判断，框架不检查环境变化或自动失效。缓存同时保存时延、本地活动指标、功耗分项和能耗；命中时直接使用原功耗、能耗结果，不按当前功耗系数重算。当前报告的 `stage_results` 保存活动指标，`stage_power` 保存功耗和能耗，`scripts/build_stage_cache.py` 从中生成缓存，不补默认 IPC、利用率或带宽。旧报告缺失的活动指标保持缺失；功耗字段不完整的缓存按未命中处理，调用后端。互连能耗及系统总功耗按本次通信和调度重新组合。

框架输出的 stage 能耗不是“纯计算能耗”，而是每个 stage 在对应 chiplet 内部的动态活动：

- `dynamic_compute_mw`：CPU 或 GPU **整芯片**上与计算吞吐相关的动态项（IPC 或 occupancy 归一化后乘以 `coeff_compute_mw`）。
- `dynamic_mem_mw`：访存压力（DRAM 带宽 + cache miss 代理）。
- `dynamic_ctrl_mw`：前端停顿、kernel launch 密度等无法单独拆成计算/访存的校准项。
- `stage_energy_nj` / `system_stage_energy_nj`：上述 stage-local 动态功耗在 DAG 时间线上的积分。
- `interconnect_energy_nj` / `system_interconnect_energy_nj`：只针对显式跨 chiplet transfer 的 NoC/fabric 能耗。

因此系统总动态能耗按下面的语义相加：

```text
system_energy_nj = system_stage_energy_nj + system_interconnect_energy_nj
```

为避免和 `dynamic_mem_mw` 重叠，`transfer_bytes` 应只填写真实 CPU↔GPU 边界上发生的 H2D/D2H 或共享 payload 转移，不应填写 GPU stage 内部 activation/KV/cache 流动。

### PopNet 互联（两阶段主流程）

在 `config.yml` / `config.yaml` 中增加 `interconnect` 段，跨芯粒传输统一通过 `src/bridge_scripts/popnet_runtime_bridge.py` 调用 `popnet_chiplet` 仿真。若 PopNet 配置错误、可执行文件缺失或运行失败，程序会直接报错退出，不再回退到解析式结果。

典型字段：

- `mode`: 必须为 `popnet`
- `noc_freq_ghz`: NoC 频率，用于 cycle ↔ ns 换算（`ns = cycles / noc_freq_ghz`）
- `topology_file`: Graph 模式下的 `.gv` 拓扑（`-G`），相对路径相对 benchmark 目录解析
- `ary_number` / `cube_number`: 对应 PopNet `-A` / `-c`（如 16 节点 1 维：`A=16, c=1`）
- `routing` / `routing_alg`: 路由枚举（`graph` → `-R 4`）
- `flit_size_F`: PopNet `-F`，单 flit 字节数为 `F * 8`；增大 flit 会降低有效链路带宽（更多 payload 周期）
- `link_length`: PopNet `-L`，链路延迟参数
- 拓扑 `.gv` 中边的 `weight`：影响 graph 路由下的 hop 代价与争用
- `chiplet_<id>`: 该芯粒在 trace 中的源/目的坐标列表，长度须等于 `cube_number`（如 `chiplet_1: [0]`、`chiplet_2: [15]`）

流程：`chiplet_sim` 先按拓扑最短延迟路径、最慢链路、flit 数和 buffer 深度估算通信成本，做第一次 DAG 调度。生产者完成时间乘以 `noc_freq_ghz` 后向上取整，得到 trace 注入周期；仅在注入周期及源、目的均相同时顺延，以便匹配 PopNet 的逐报文结果。一次 PopNet 仿真返回含源端排队、序列化和路由的尾 flit 延迟，保留小数周期。边成本为 `ceil((inject_cycle + popnet_delay_cycles) / noc_freq_ghz) - initial_producer_finish_ns`，包含注入等待。最后使用该次边成本重建最终 DAG，不重复运行本地后端。

可执行文件查找顺序：`interconnect.popnet_binary` → `CTP_POPNET_BIN` 环境变量 → 项目内 `backend/popnet_chiplet/build/popnet`。

### 报告字段

成功报告包含 `status: success` 及 `units`。模拟时间为 ns，wall time 为 s，功率为 mW，能量为 nJ，流量为 bytes，带宽为 Gbit/s，利用率为 0–1 的比例。无效 DAG、后端失败或必要统计缺失时非零退出，不写成功报告；缓存是否适用仍由用户判断。

| 字段 | 含义 |
| --- | --- |
| `stage_results.result_source` / `backend` | 成本来源及后端身份；来源区分 `backend`、`cache`、`fixed`、`native`、`relay`、`analytical`。新缓存保留原后端身份。 |
| `timeline.dag_ready_ns` / `chiplet_ready_ns` / `resource_wait_ns` | 数据就绪时间、芯粒可用时间、芯粒资源导致的额外等待；后者为 stage 启动时间减数据就绪时间。 |
| `timeline.timing_parents` | 实际约束该 stage 启动的所有依赖边和芯粒资源边，包括并列绑定的父边。 |
| `critical_path` / `critical_edges` | 一条从起点到 makespan 终点的确定性路径及其依赖/资源边；`critical_path_transfer_ns` 只累计这条路径中的跨芯粒传输。 |
| `chiplets.busy_time_ns` / `utilization` | 各芯粒 stage 时长之和，以及忙碌时间除系统 makespan；区别于 stage 内部活动指标。 |
| `transfers.analytical_delay_ns` / `initial_producer_finish_ns` | 初始分析边成本及初始调度下的生产者完成时间。 |
| `transfers.inject_cycle` / `inject_time_ns` / `popnet_delay_cycles` / `popnet_delay_ns` | 实际输入 PopNet 的 trace 请求时刻，以及此次网络仿真返回的原始延迟。 |
| `transfers.producer_finish_ns` / `transfer_start_ns` / `final_inject_time_ns` / `transfer_arrival_ns` / `consumer_start_ns` | 最终重建时间线中的生产者完成、传输开始、计入注入等待后的请求时刻、数据到达及消费者启动时间。 |

关键路径的终点从 makespan 时刻完成且没有绑定后继的 stage 中按 index、声明顺序选择；父边并列时按父 stage index、依赖边优先于资源边、声明顺序选择。所有绑定边另保存在 `binding_edges`。因此路径通信时间不会把两个关键节点之间的非绑定边计入。

最终传输到达时间是最终生产者完成时间加本次 PopNet 边成本，消费者必须等待数据到达和芯粒可用。初始 trace 字段与最终重建字段分开保存；最终字段表达一次 refinement 后的组合模型，并非重新重放最终注入时间的网络结果。

### 框架检查

在 `orin_env` 中构建后执行 `ctest --test-dir build --output-on-failure`，检查后端失败传播、DAG 输入、资源调度与关键边、网络单位、完整缓存和报告接口。

## 关键目录

```text
ParaDAG-Sim/
  backend/                     # simulator sources and current runtime binaries
  src/
    include/
      benchmark_loader.h
      parallel_stage_simulator.h
      dag_scheduler.h
    benchmark_loader.cc
    parallel_stage_simulator.cc
    dag_scheduler.cc
    chiplet_sim_main.cpp
    bridge_scripts/
      gem5_runtime_bridge.py
      gpgpusim_runtime_bridge.py
      scalesim_runtime_bridge.py
      popnet_runtime_bridge.py
  scripts/
    run_dse_experiments.py
    summarize_dse_results.py
    ...
  benchmark/
    qwen2_5_0_5b/
      config.yaml
      cpu/
```

## 说明

- 框架默认在 Linux shell 环境调用 `src/bridge_scripts/` 下的 bridge 脚本；路径由 `chiplet_sim` 从 benchmark 目录向上解析项目根目录。
- Bridge 脚本路径可通过环境变量覆盖：`CTP_GEM5_BRIDGE`、`CTP_GPGPUSIM_BRIDGE`、`CTP_SCALESIM_BRIDGE`
- GPGPU-Sim 路径与配置可通过以下环境变量覆盖：
  - `CTP_GPGPUSIM_ROOT`：GPGPU-Sim 根目录，默认项目内 `backend/gpgpu-sim_distribution`
  - `CTP_GPGPUSIM_SETUP`：`setup_environment` 脚本路径
  - `CTP_GPGPUSIM_CONFIG`：要放入 GPU workdir 的 `gpgpusim.config`
  - `CTP_GPGPUSIM_BUILD`：`setup_environment` 的 build 参数，默认 `release`
  - `CTP_CUDA_INSTALL_PATH`：CUDA Toolkit 路径，默认 `/usr/local/cuda`
- gem5 可执行与配置可通过以下方式覆盖：
  - 环境变量：`CTP_GEM5_BIN`、`CTP_GEM5_CONFIG`
  - `config.yaml` 的 `power_model.cpu`：`num_cores`、`cpu_clock`、`cpu_type`、`retire_width`（与 gem5 Orin 脚本中 O3 `commitWidth` 一致；由 `chiplet_sim` 传给 `src/bridge_scripts/gem5_runtime_bridge.py`）；`benchmark/shvit_s1` 等多线程 stage 需 `make CTP_CPU_THREADS=<核数>` 重编译

## 现有 benchmark 迁移说明

仓库中部分历史 benchmark 仍保留旧的 trace 分段配置（如 `gpu_trace_path`、
`kernel_start`、`kernel_end`）。这些字段在当前执行型 GPU 后端中不会再被使用。
要重新启用这些 benchmark，需要为每个 GPU stage 提供对应的预编译 CUDA 可执行文件，
并在 `config.yaml` 中改为 `gpu_binary` / `gpu_workdir` / `gpu_args`。

CPU、DNN、stage DAG、`depends_on` 和 `transfer_bytes` 等配置仍可复用；需要重新定义的是
GPU stage 到 CUDA 程序的映射粒度。若一个 CUDA 程序内部已经包含完整 GPU 计算，可将其作为
单个 GPU stage；若仍需要 DAG 中的细粒度并行，需要拆成多个可独立运行的 CUDA executable。

