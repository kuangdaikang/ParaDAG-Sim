"""Focused tests for the PopNet process boundary and time conversion."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "popnet_bridge", ROOT / "src/bridge_scripts/popnet_runtime_bridge.py")
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)


class NetworkTimelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="network-timeline-")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.request = {
            "mode": "popnet", "cube_number": 1, "ary_number": 4,
            "noc_freq_ghz": 0.5, "routing_alg": 0,
            "work_dir": str(self.directory), "flit_size_F": 4,
            "sim_length": 100, "virtual_channels": 3,
            "buffer_size": 12, "outbuffer_size": 12, "link_length": 1000,
            "popnet_binary": "/configured/popnet",
            "chiplet_nodes": {"0": [0], "1": [1], "2": [2]},
            "transfers": [
                {"from_stage": "A", "to_stage": "B", "from_chiplet": 0,
                 "to_chiplet": 1, "bytes": 33, "producer_end_ns": 3},
                {"from_stage": "A", "to_stage": "C", "from_chiplet": 0,
                 "to_chiplet": 1, "bytes": 32, "producer_end_ns": 3},
                {"from_stage": "D", "to_stage": "E", "from_chiplet": 2,
                 "to_chiplet": 1, "bytes": 1, "producer_end_ns": 3},
            ],
        }

    def run_bridge(self, delay_lines):
        request_path = self.directory / "request.json"
        request_path.write_text(json.dumps(self.request))

        def fake_popnet(command, **kwargs):
            self.assertEqual(command[0], "/configured/popnet")
            (self.directory / "delayInfo.txt").write_text(delay_lines)
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        output = io.StringIO()
        with mock.patch("sys.argv", ["bridge", "--request-json", str(request_path)]), \
                mock.patch.object(bridge.subprocess, "run", side_effect=fake_popnet), \
                contextlib.redirect_stdout(output):
            bridge.main()
        return dict(line.split("=", 1) for line in output.getvalue().splitlines())

    def test_injection_rounds_up_and_only_colliding_keys_wait(self):
        # Records need not arrive in request order. Same endpoint/time packets
        # receive distinct request cycles; a different source keeps cycle 2.
        values = self.run_bridge("3 0 1 12.75\n2 2 1 1.25\n2 0 1 9.25\n")
        self.assertEqual((self.directory / "ctp_interconnect.trace").read_text(),
                         "2 0 1 2\n2 2 1 1\n3 0 1 1\n")
        self.assertEqual(values["transfer_0_inject_cycle"], "2")
        self.assertEqual(values["transfer_1_inject_cycle"], "3")
        self.assertEqual(values["transfer_2_inject_cycle"], "2")
        self.assertEqual(float(values["transfer_0_inject_time_ns"]), 4.0)
        self.assertEqual(float(values["transfer_0_delay_cycles"]), 9.25)
        self.assertEqual(float(values["transfer_0_delay_ns"]), 18.5)
        self.assertEqual(int(values["transfer_0_transfer_ns"]), 20)
        self.assertEqual(int(values["transfer_1_transfer_ns"]), 29)
        self.assertEqual(int(values["transfer_2_transfer_ns"]), 4)

    def test_missing_delay_record_fails_instead_of_zero_cost(self):
        with self.assertRaisesRegex(RuntimeError, "failed to match.*A -> B"):
            self.run_bridge("")

    def test_invalid_network_statistics_fail(self):
        for delay in ("0", "-1", "nan", "inf"):
            with self.subTest(delay=delay), \
                    self.assertRaisesRegex(RuntimeError, "invalid PopNet delay"):
                self.run_bridge(f"2 0 1 {delay}\n")


if __name__ == "__main__":
    unittest.main(verbosity=2)
