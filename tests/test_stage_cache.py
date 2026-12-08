"""Run after building chiplet_sim: python3 tests/test_stage_cache.py."""

import contextlib
import copy
import importlib.util
import io
import json
import math
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = load_module("build_stage_cache", ROOT / "scripts/build_stage_cache.py")
bridge = load_module("stage_cache_bridge", ROOT / "src/bridge_scripts/stage_cache_bridge.py")


class StageCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="stage-cache-", dir=ROOT / "build")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        (self.directory / "build").mkdir()
        (self.directory / "build/cpu_stage_cpu").symlink_to("/bin/false")
        self.report = {"timeline": [], "stage_results": [], "stage_power": []}
        for index, chiplet_type in enumerate(("cpu", "gpu", "dnn", "native")):
            stage_id = f"{chiplet_type}_stage"
            duration = (1337, 2111, 3344, 0)[index]
            metrics = {key: 0 for key in builder.METRIC_KEYS}
            metrics.update({
                "ipc": 2.123456789012345,
                "cpi": 0.471234567890123,
                "cpu_ctrl_spec_norm": 0.123456789012345,
                "util": 0.712345678901234,
                "compute_util": 0.312345678901234,
                "mem_bw_gbps": 18.123456789012345,
                "dram_bw_gbps": 27.123456789012345,
                "cache_miss_rate": 0.0123456789012345,
                "dram_reads": 123456789,
                "dram_writes": 987654321,
                "dram_bytes": 35555555520,
                "mem_controller_bytes": 35555555648,
                "kernel_count": 7,
                "gpu_sim_cycles": 98765,
            })
            parts = (123.12345678901234, 17.23456789012345, 3.34567890123456)
            if chiplet_type == "native":
                parts = (0.0, 0.0, 0.0)
            power = dict(zip(builder.POWER_KEYS[:3], parts))
            power["dynamic_total_mw"] = sum(parts)
            power["dynamic_energy_nj"] = sum(parts) * duration / 1000
            base = {"stage": stage_id, "duration_ns": duration, "chiplet_type": chiplet_type}
            self.report["timeline"].append(dict(base))
            self.report["stage_results"].append({**base, **metrics})
            self.report["stage_power"].append({**base, **power})
        (self.directory / "config.yaml").write_text(
            "name: stage_cache_roundtrip\n"
            "power_model:\n"
            "  cpu:\n"
            "    coeff_compute_mw: 999999\n"
            "  gpu:\n"
            "    coeff_compute_mw: 888888\n"
            "  dnn:\n"
            "    coeff_compute_mw: 777777\n"
            "chiplets:\n"
            + "".join(f"  - {{id: {i}, type: {kind}, name: {kind}}}\n"
                      for i, kind in enumerate(("cpu", "gpu", "dnn", "native")))
            + "stages:\n"
            + "".join(f"  - id: {item['stage']}\n    index: {i}\n    chiplet: {i}\n"
                      "    depends_on: []\n"
                      + ("    gpu_binary: /bin/false\n" if i == 1 else "")
                      for i, item in enumerate(self.report["timeline"]))
        )

    def make_cache(self, report):
        source = self.directory / "source.json"
        source.write_text(json.dumps(report))
        return builder.extract_from_report("roundtrip", source)

    def run_cached(self, cache):
        cache_path = self.directory / "cache.json"
        report_path = self.directory / "result.json"
        cache_path.write_text(json.dumps(cache))
        result = subprocess.run(
            [str(ROOT / "build/chiplet_sim"), "--benchmark-dir", str(self.directory),
             "--threads", "4", "--stage-cache", str(cache_path),
             "--report-json", str(report_path)],
            cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("falling back", result.stderr)
        return json.loads(report_path.read_text())

    def test_complete_results_survive_two_cache_roundtrips(self):
        expected_power = {item["stage"]: item for item in self.report["stage_power"]}
        expected_metrics = {item["stage"]: item for item in self.report["stage_results"]}
        cache = self.make_cache(self.report)
        for _ in range(2):
            result = self.run_cached(cache)
            for item in result["stage_power"]:
                original = expected_power[item["stage"]]
                for key in ("duration_ns", *builder.POWER_KEYS):
                    self.assertEqual(item[key], original[key], (item["stage"], key))
            for item in result["stage_results"]:
                original = expected_metrics[item["stage"]]
                for key in ("duration_ns", *builder.METRIC_KEYS):
                    self.assertEqual(item[key], original[key], (item["stage"], key))
            expected_energy = sum(item["dynamic_energy_nj"] for item in expected_power.values())
            self.assertTrue(math.isclose(result["system_stage_energy_nj"], expected_energy,
                                         abs_tol=0.0001))
            cache = self.make_cache(result)

    def test_older_report_reuses_power_without_fabricating_activity(self):
        del self.report["stage_results"]
        cache = self.make_cache(self.report)
        for entry in cache["stages"].values():
            self.assertTrue(set(builder.METRIC_KEYS).isdisjoint(entry))
        result = self.run_cached(cache)
        for original, replayed in zip(self.report["stage_power"], result["stage_power"]):
            for key in builder.POWER_KEYS:
                self.assertEqual(original[key], replayed[key])
        for item in result["stage_results"]:
            self.assertTrue(set(builder.METRIC_KEYS).isdisjoint(item))

    def test_missing_power_is_not_replaced_with_defaults(self):
        del self.report["stage_power"][0]["dynamic_mem_mw"]
        with self.assertRaisesRegex(ValueError, "cpu_stage.*complete power"):
            self.make_cache(self.report)
        incomplete = {"stages": {"cpu_stage": {"duration_ns": 100}}}
        with self.assertRaisesRegex(KeyError, "dynamic_compute_mw"):
            bridge.resolve_stage("cpu_stage", incomplete)

    def test_bridge_preserves_float_precision(self):
        metrics = self.make_cache(self.report)["stages"]["gpu_stage"]
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            bridge.emit_kv(metrics)
        values = dict(line.split("=", 1) for line in output.getvalue().splitlines())
        for key, original in metrics.items():
            if isinstance(original, float):
                self.assertEqual(float(values[key]), original)

    def test_duration_extrapolation_keeps_power_and_energy_consistent(self):
        entry = self.make_cache(self.report)["stages"]["gpu_stage"]
        scaled = builder.scale_entry(copy.deepcopy(entry), 1.2345)
        for key in builder.POWER_KEYS[:-1]:
            self.assertEqual(scaled[key], entry[key])
        self.assertTrue(math.isclose(scaled["dynamic_energy_nj"],
                                     scaled["dynamic_total_mw"] * scaled["duration_ns"] / 1000))


if __name__ == "__main__":
    unittest.main(verbosity=2)
