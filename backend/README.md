# ParaDAG-Sim 调用的仿真器

本目录当前保留四个仿真器。CPU 时序仿真的可用后端为 gem5，运行容器为 `dafa1307cc37`（`orin_env`，挂载 `/workspace`），默认 `python` 和 `python3` 均为 Python 3。

| 仿真器目录 | ParaDAG 用途 | 运行入口 |
| --- | --- | --- |
| `gem5/` | Orin ARM 与 Occamy RISC-V CPU stage | `build/ALL/gem5.opt` |
| `gpgpu-sim_distribution/` | GPU stage | `lib/gcc-13.3.0/cuda-12080/release/libcudart.so` |
| `SCALE-Sim/` | DNN stage | 本地 Python 源码 |
| `popnet_chiplet/` | 跨芯粒互连 | `build/popnet` |

Bridge 位于 `../src/bridge_scripts/`，默认从项目内 `backend/` 解析模型路径。四个模型使用 Git submodule 管理，主仓库只记录上游版本和 `patches/` 中的本地修改，不直接提交整份模型源码。来源版本见 `manifest.json`；`copied_from` 和 `source_status` 仅记录历史来源，不是当前运行路径或状态。官方 LEGOSim 使用自身目录与原容器中的独立模型，日常 ParaDAG 验证只涉及 `orin_env`。

## 下载和应用本地修改

```bash
git clone git@github.com:kuangdaikang/ParaDAG-Sim.git
cd ParaDAG-Sim
git submodule update --init --depth 1 --jobs 4
python3 scripts/apply_backend_patches.py
```

固定版本如下；不要用 `git submodule update --remote` 替代上述命令。

| 模型 | 上游版本 | 本地补丁 |
| --- | --- | --- |
| gem5 | `7a2b0e413d06c5ce7097104abef3b1d9eaabca91` | Orin ARM 和 Occamy RISC-V stage 配置 |
| GPGPU-Sim | `a4ce3feac901c97a4b4601f679e43cf3589c79de` | CUDA 12+ 的 ptxas 输出解析 |
| SCALE-Sim | `9f98c4371055a54c75209c2e02b640b897550532` | 空 layout 与 NumPy 数组兼容 |
| PopNet | `b81012b35a704be9e3a0e6a2e1e7b74a2c8a1c88` | 路由、统计、构建配置与 Orin 拓扑输入 |

脚本先核对四个子模块的版本和补丁状态，再应用尚未应用的补丁；重复运行不会重复修改文件。遇到不同版本或冲突时会停止，不覆盖冲突文件。补丁只作用于本项目 `backend/` 下的源码。

应用后，子模块包含预期的本地改动；`.gitmodules` 中的 `ignore = dirty` 让主仓库状态只关注子模块提交指针变化。需要检查模型内部修改时，使用 `git -C backend/<模型目录> diff` 和 `git -C backend/<模型目录> status --short`。升级模型时应同时更新 gitlink、`manifest.json` 和相应补丁。

SCALE-Sim 的可选 Ramulator 子模块不属于当前运行依赖，因此这里不使用 `--recursive`。各模型的许可证仍由其上游仓库管理；补丁不改变这些许可证和使用限制。

## 构建

补丁脚本不编译模型。当前工作区已有的构建产物会保留；新克隆的工作区需要在 `orin_env` 中按各模型的说明安装依赖并构建：

```bash
scons -C backend/gem5 build/ALL/gem5.opt -j8
(cd backend/gpgpu-sim_distribution && source ./setup_environment release && make -j8)
cmake -S backend/popnet_chiplet -B backend/popnet_chiplet/build
cmake --build backend/popnet_chiplet/build -j8
```

SCALE-Sim 直接使用 Python 源码。模型构建完成后，再构建并运行 ParaDAG-Sim；现有 benchmark 输入保持原样。

## Sniper 清理范围

已删除 `snipersim/`（包括其中的 Pin、XED 和 Python kit）、Sniper bridge、Python 2 安装脚本，以及容器中的 `/opt/paradag-python2`。其他模型和通用依赖保留。

按用户要求，现有 benchmark 的配置、源码、二进制和历史结果均未迁移或重配。`benchmark/legosim_*` 中原有的 Sniper 配置仍作为历史实验输入保留，当前已没有对应的运行后端，不能视为 gem5 benchmark。

MLP 的 JSON 和 Transformer 的 LibTorch 仍保存在各自 benchmark 的 `third_party/` 中；它们属于保留的 benchmark 内容。

## 验证与历史记录

本次清理、依赖检查、benchmark 输入指纹与 gem5/GPU/DNN/PopNet 联调结果见 `../outputs/sniper-removal/verification.json`。旧 `outputs/migration-smoke/`、`outputs/backend-scope-check/`、`outputs/backend-independence/` 和 `outputs/sniper-python2-check/` 保留为历史记录，不代表当前仍安装了 Sniper 或 Python 2。
