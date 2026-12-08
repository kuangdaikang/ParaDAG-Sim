"""Run after building chiplet_sim: python3 tests/test_backend_failures.py."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class BackendFailureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="backend-failures-", dir=ROOT / "build")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        (self.directory / "build").mkdir()
        self.report_path = self.directory / "report.json"

    def run_case(self, stages, overrides=None):
        config = ["name: backend_failure_test", "chiplets:"]
        for idx, (kind, _) in enumerate(stages):
            config.append(f"  - {{id: {idx}, type: {kind}, name: {kind}}}")
        config.append("stages:")
        for idx, (kind, fields) in enumerate(stages):
            config.extend((f"  - id: stage_{idx}", f"    index: {idx}",
                           f"    chiplet: {idx}", "    depends_on: []"))
            config.extend(f"    {key}: {value}" for key, value in fields.items())
            if kind == "cpu":
                binary = self.directory / "build" / f"stage_{idx}_cpu"
                if not binary.exists():
                    binary.symlink_to("/bin/true")
        (self.directory / "config.yaml").write_text("\n".join(config) + "\n")
        self.report_path.unlink(missing_ok=True)
        env = os.environ.copy()
        env.pop("CTP_STAGE_CACHE", None)
        env.update(overrides or {})
        return subprocess.run(
            [str(ROOT / "build/chiplet_sim"), "--benchmark-dir", str(self.directory),
             "--threads", "3", "--report-json", str(self.report_path)],
            cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, timeout=20,
        )

    def assert_failed(self, result, backend):
        self.assertGreater(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(self.report_path.exists(), result.stdout + result.stderr)
        self.assertIn("stage_0", result.stderr)
        self.assertIn(backend, result.stderr)
        self.assertIn("command:", result.stderr)

    def test_missing_gem5_fails_after_parallel_workers_finish(self):
        stages = [("cpu", {})] + [("native", {"ext_binary": "/bin/true"})] * 6
        missing = str(self.directory / "missing_gem5")
        result = self.run_case(stages, {"CTP_GEM5_BIN": missing})
        self.assert_failed(result, "gem5")
        self.assertIn(missing, result.stderr)

    def test_backend_exit_errors_are_not_replaced_with_latency(self):
        bridge = self.directory / "failed_bridge.py"
        bridge.write_text("import sys\nsys.stderr.write('backend diagnostic\\n')\nsys.exit(7)\n")
        for kind, backend, env_name, fields in (
            ("cpu", "gem5", "CTP_GEM5_BRIDGE", {}),
            ("gpu", "GPGPU-Sim", "CTP_GPGPUSIM_BRIDGE", {"gpu_binary": "/bin/true"}),
            ("dnn", "SCALE-Sim", "CTP_SCALESIM_BRIDGE", {"dnn_topology": "layers.csv"}),
            ("native", "native", "CTP_NATIVE_BRIDGE", {"ext_binary": "/bin/true"}),
        ):
            with self.subTest(backend=backend):
                result = self.run_case([(kind, fields)], {env_name: str(bridge)})
                self.assert_failed(result, backend)
                self.assertIn("backend diagnostic", result.stderr)
                self.assertIn(str(bridge), result.stderr)

    def test_missing_and_invalid_duration_are_required_statistics(self):
        bridge = self.directory / "invalid_stats.py"
        for output in ("ipc=1", "duration_ns=0", "duration_ns=not-a-number"):
            with self.subTest(output=output):
                bridge.write_text(f"print({output!r})\n")
                result = self.run_case([("cpu", {})], {"CTP_GEM5_BRIDGE": str(bridge)})
                self.assert_failed(result, "gem5")

    def test_gpgpusim_missing_activity_stat_reports_existing_log(self):
        executable = self.directory / "gpu_stage"
        executable.write_text("#!/bin/sh\nprintf 'gpu_tot_sim_cycle = 100\\n'\n")
        executable.chmod(0o755)
        setup = self.directory / "setup_environment"
        setup.write_text("")
        (self.directory / "gpgpusim.config").write_text("-gpgpu_clock_domains 1000:1000:1000:1000\n")
        result = self.run_case([("gpu", {"gpu_binary": str(executable)})], {
            "CTP_GPGPUSIM_BRIDGE": str(ROOT / "src/bridge_scripts/gpgpusim_runtime_bridge.py"),
            "CTP_GPGPUSIM_SETUP": str(setup),
        })
        self.assert_failed(result, "GPGPU-Sim")
        self.assertIn("missing GPGPU-Sim stat: gpu_occupancy", result.stderr)
        self.assertIn(str(self.directory / "gpgpusim_stage.log"), result.stderr)

    def test_scalesim_missing_reports_are_not_zero_cost_results(self):
        package = self.directory / "scalesim"
        package.mkdir()
        (package / "__init__.py").write_text("")
        (package / "scale_sim.py").write_text(
            "class scalesim:\n"
            "    def __init__(self, **kwargs): pass\n"
            "    def run_scale(self, top_path): pass\n")
        for name in ("layers.csv", "arch.cfg"):
            (self.directory / name).write_text("")
        result = self.run_case([("dnn", {
            "dnn_topology": "layers.csv", "dnn_config": "arch.cfg",
        })], {
            "CTP_SCALESIM_BRIDGE": str(ROOT / "src/bridge_scripts/scalesim_runtime_bridge.py"),
            "CTP_SCALESIM_ROOT": str(self.directory),
        })
        self.assert_failed(result, "SCALE-Sim")
        self.assertIn("COMPUTE_REPORT.csv", result.stderr)

    def test_explicit_and_native_costs_remain_valid(self):
        bridge = self.directory / "native_zero.py"
        bridge.write_text("print('duration_ns=0')\nprint('util_hint=0')\n")
        result = self.run_case([
            ("native", {"ext_binary": "/bin/true"}),
            ("native", {"fixed_duration_ns": "37"}),
            ("native", {"stage_role": "relay"}),
            ("native", {"stage_role": "rx", "transfer_bytes": "64"}),
            ("native", {"stage_role": "tx", "transfer_bytes": "64"}),
        ], {"CTP_NATIVE_BRIDGE": str(bridge)})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        results = json.loads(self.report_path.read_text())["stage_results"]
        self.assertEqual([item["result_source"] for item in results],
                         ["native", "fixed", "relay", "analytical", "analytical"])
        self.assertEqual([item["duration_ns"] for item in results[:3]], [0, 37, 1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
