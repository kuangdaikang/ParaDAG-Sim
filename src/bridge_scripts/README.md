# Runtime bridge scripts

ParaDAG-Sim invokes these Python wrappers from `chiplet_sim` to run stage
binaries through vendored simulators under `backend/` and parse `key=value` stats on stdout.

| Script | Stage type | Backend |
|--------|------------|---------|
| `gem5_runtime_bridge.py` | CPU | gem5 SE (Orin O3) |
| `gpgpusim_runtime_bridge.py` | GPU | GPGPU-Sim |
| `scalesim_runtime_bridge.py` | DNN / CiM | SCALE-Sim |
| `native_runtime_bridge.py` | Native helper | Host execution or declared duration |
| `stage_cache_bridge.py` | Cached stage | Saved stage metrics |
| `popnet_runtime_bridge.py` | Interconnect | PopNet (`popnet_chiplet`) |

Paths are resolved from the ParaDAG-Sim project root (two levels above this
folder). Override with environment variables:

- `CTP_GEM5_BRIDGE`
- `CTP_GPGPUSIM_BRIDGE`
- `CTP_SCALESIM_BRIDGE`

PopNet uses `src/bridge_scripts/popnet_runtime_bridge.py` directly (no env override
today). Benchmark orchestration scripts live under `scripts/`.

Backend roots default to paths resolved from this directory. See `../../backend/README.md`.
ParaDAG-Sim uses dafa1307cc37 with Python 3. CPU stages use gem5.
The Sniper model, bridge and private Python 2 runtime have been removed.
Existing benchmark inputs remain unchanged; historical Sniper configurations
have no installed backend. Only the independent LEGOSim baseline uses its
original container.
