"""Check the public report and invalid-input exit contract through chiplet_sim."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
CONFIG = """name: report_contract
chiplets:
  - {id: 0, type: native, name: c0}
  - {id: 1, type: native, name: c1}
stages:
  - id: A
    index: 1
    chiplet: 0
    fixed_duration_ns: 10
    depends_on: []
  - id: B
    index: 2
    chiplet: 0
    fixed_duration_ns: 15
    depends_on: []
  - id: C
    index: 3
    chiplet: 1
    fixed_duration_ns: 7
    depends_on: [A]
  - id: D
    index: 4
    chiplet: 1
    fixed_duration_ns: 3
    depends_on: [B, C]
"""


class SystemReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="report-contract-", dir=ROOT / "build")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.report = self.directory / "report.json"

    def run_case(self, config):
        (self.directory / "config.yaml").write_text(config)
        env = os.environ.copy()
        env.pop("CTP_STAGE_CACHE", None)
        return subprocess.run(
            [str(ROOT / "build/chiplet_sim"), "--benchmark-dir", str(self.directory),
             "--report-json", str(self.report)],
            env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20,
        )

    def test_binding_edges_wait_utilization_and_source(self):
        result = self.run_case(CONFIG)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads(self.report.read_text())
        self.assertEqual(report["status"], "success")
        self.assertEqual(report["units"]["time"], "ns")
        self.assertEqual(report["parallel_total_ns"], 28)
        self.assertEqual(report["critical_path"], ["A", "B", "D"])
        self.assertEqual([edge["kind"] for edge in report["critical_edges"]],
                         ["resource", "dependency"])
        self.assertEqual(report["critical_path_transfer_ns"], 0)
        timeline = {item["stage"]: item for item in report["timeline"]}
        self.assertEqual(timeline["B"]["resource_wait_ns"], 10)
        self.assertEqual(timeline["D"]["dag_ready_ns"], 25)
        self.assertEqual(timeline["D"]["chiplet_ready_ns"], 17)
        self.assertEqual(timeline["D"]["timing_parent"], "B")
        self.assertEqual(len(timeline["D"]["timing_parents"]), 1)
        self.assertAlmostEqual(report["chiplets"][0]["utilization"], 25 / 28)
        self.assertAlmostEqual(report["chiplets"][1]["utilization"], 10 / 28)
        self.assertTrue(all(item["result_source"] == "fixed" and
                            item["backend"] == "manual" and item["status"] == "success"
                            for item in report["stage_results"]))

    def test_invalid_graphs_fail_before_backend_binding_or_report(self):
        cases = [
            (CONFIG.replace("depends_on: []", "depends_on: [D]", 1), "cycle"),
            (CONFIG.replace("id: B", "id: A"), "duplicate"),
            (CONFIG.replace("    chiplet: 0", "    chiplet: 99", 1), "chiplet"),
            (CONFIG.replace("depends_on: [A]", "depends_on: [unknown]"), "unknown"),
        ]
        for config, error in cases:
            with self.subTest(error=error):
                result = self.run_case(config)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr.lower())
                self.assertNotIn("Binding prebuilt", result.stdout)
                self.assertFalse(self.report.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
