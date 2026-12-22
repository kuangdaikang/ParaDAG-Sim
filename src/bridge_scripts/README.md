# ParaDAG-Sim 运行时桥接脚本

本目录的 Python 3 脚本负责在 `chiplet_sim` 和仿真后端之间传递参数、调用程序并解析统计结果。运行基准时，框架会自动调用相应的脚本。框架构建、后端初始化和基准运行步骤见[项目首页](../../README.md)。

## 脚本与输入

[阶段仿真器](../parallel_stage_simulator.cc)按阶段获取执行时长和活动统计。[互连仿真器](../interconnect_simulator.cc)将跨芯粒传输汇总到同一个请求中，交给 PopNet 计算网络争用和传输延迟。

| 脚本 | 输入与职责 |
| --- | --- |
| [gem5_runtime_bridge.py](gem5_runtime_bridge.py) | 通过 gem5 的系统调用仿真模式运行 CPU 阶段程序，提取执行时长、IPC、CPI、内存带宽和缓存未命中率等指标。 |
| [gpgpusim_runtime_bridge.py](gpgpusim_runtime_bridge.py) | 根据 `gpu_binary`、`gpu_workdir` 和可选的 `gpu_args` 运行 CUDA 程序，从 GPGPU-Sim 统计中提取执行时长、计算利用率和显存带宽等指标。 |
| [scalesim_runtime_bridge.py](scalesim_runtime_bridge.py) | 将 `dnn_topology` 和加速器配置传给 SCALE-Sim，提取执行时长、计算利用率、SRAM 和 DRAM 带宽等指标。 |
| [native_runtime_bridge.py](native_runtime_bridge.py) | 在主机上直接运行 `ext_binary` 指定的程序，记录实际耗时，并按计时模式返回用于调度的阶段时长。 |
| [stage_cache_bridge.py](stage_cache_bridge.py) | 按阶段 ID 从 JSON 缓存中读取执行时长、活动统计和动态功耗数据。 |
| [popnet_runtime_bridge.py](popnet_runtime_bridge.py) | 读取网络请求中的拓扑、节点映射和消息列表，调用 PopNet，逐条返回注入时刻和传输延迟。 |

## 结果如何进入调度器

桥接脚本通过标准输出返回结果，每行一个 `key=value`。阶段时长使用 `duration_ns`，单位为纳秒。CPU、GPU 和 DNN 后端还需要返回各自的活动统计。后端执行失败或缺少必需指标时，框架会报告出错的阶段和调用命令。

- **固定时长**。普通计算阶段设置了大于零的 `fixed_duration_ns` 时，框架直接采用该值，跳过缓存查询和后端执行。
- **阶段缓存**。使用 `--stage-cache` 或 `CTP_STAGE_CACHE` 指定缓存，命令行参数优先。缓存未命中或读取失败时，框架会发出警告并尝试运行对应后端。可在报告的 `stage_results` 中查看 `result_source` 和 `backend`，确认各阶段的结果来源。
- **主机计时**。`CTP_NATIVE_DURATION_MODE` 默认为 `zero`，程序仍会执行，调度器按 1 ns 计时。设为 `wall` 时，调度器采用主机实测耗时，最小为 1 ns。两种模式均通过 `native_wall_s` 返回实际耗时，单位为秒。
- **网络延迟**。PopNet 桥接脚本按传输序号输出结果。以首条传输为例，`transfer_0_delay_ns` 是 PopNet 返回的延迟换算值，`transfer_0_transfer_ns` 还计入从生产者完成到实际请求注入之间的等待。调度器使用后者重建时间线。

## 路径与配置

[主程序](../chiplet_sim_main.cpp)从基准目录向上查找项目根目录，默认使用本目录的桥接脚本。四个仿真后端的默认位置在 [backend/](../../backend/) 下。需要替换脚本或指定后端安装位置时，可使用以下环境变量。

| 接口 | 桥接脚本路径 | 后端路径与配置 |
| --- | --- | --- |
| gem5 | `CTP_GEM5_BRIDGE` | `CTP_GEM5_BIN`、`CTP_GEM5_CONFIG` |
| GPGPU-Sim | `CTP_GPGPUSIM_BRIDGE` | `CTP_GPGPUSIM_ROOT`、`CTP_GPGPUSIM_SETUP`、`CTP_GPGPUSIM_CONFIG`、`CTP_GPGPUSIM_BUILD`、`CTP_CUDA_INSTALL_PATH` |
| SCALE-Sim | `CTP_SCALESIM_BRIDGE` | `CTP_SCALESIM_ROOT`、`CTP_SCALESIM_DEFAULT_CONFIG` |
| 主机执行 | `CTP_NATIVE_BRIDGE` | `CTP_NATIVE_DURATION_MODE` |
| 阶段缓存 | `CTP_STAGE_CACHE_BRIDGE` | `CTP_STAGE_CACHE` |
| PopNet | 固定使用本目录的脚本 | `CTP_POPNET_BIN` |

SCALE-Sim 优先使用阶段的 `dnn_config`，未指定时使用 `CTP_SCALESIM_DEFAULT_CONFIG`。PopNet 优先使用网络请求中的 `popnet_binary`，该字段为空时才使用 `CTP_POPNET_BIN` 或默认路径。
