# ParaDAG-Sim 调用的仿真器

本目录当前保留四个仿真器。

| 仿真器目录 | ParaDAG 用途 | 运行入口 |
| --- | --- | --- |
| `gem5/` | CPU stage | `build/ALL/gem5.opt` |
| `gpgpu-sim_distribution/` | GPU stage | `lib/gcc-13.3.0/cuda-12080/release/libcudart.so` |
| `SCALE-Sim/` | DNN stage | 本地 Python 源码 |
| `popnet_chiplet/` | 跨芯粒互连 | `build/popnet` |

Bridge 位于 `../src/bridge_scripts/`，默认从项目内 `backend/` 解析模型路径。四个模型使用 Git submodule 管理，主仓库只记录上游版本和 `patches/` 中的本地修改，不直接提交整份模型源码。来源版本见 `manifest.json`。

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

补丁脚本不编译模型。当前工作区已有的构建产物会保留；新克隆的工作区需要按各模型的说明安装依赖并构建：

```bash
scons -C backend/gem5 build/ALL/gem5.opt -j8
(cd backend/gpgpu-sim_distribution && source ./setup_environment release && make -j8)
cmake -S backend/popnet_chiplet -B backend/popnet_chiplet/build
cmake --build backend/popnet_chiplet/build -j8
```

SCALE-Sim 直接使用 Python 源码。模型构建完成后，再构建并运行 ParaDAG-Sim。