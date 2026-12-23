"""device_select: which device the app picks, and when the Apple GPU check runs.

Pure logic: no torch, no Qt. The child-process check itself is exercised with a
fake command (a Python one-liner that exits, errors, crashes or hangs).
"""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import device_select as ds  # noqa: E402


class _Probe:
    def __init__(self, ok=True, detail="passed"):
        self.calls = 0
        self.result = (ok, detail)

    def __call__(self):
        self.calls += 1
        return self.result


class _Store:
    def __init__(self, value=None):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


def decide(env=None, setting=None, cuda=False, mps=True, probe=None):
    probe = probe or _Probe()
    return ds.decide(env or {}, setting, cuda, mps, probe), probe


class DecideTests(unittest.TestCase):
    def test_auto_probe_pass_uses_mps(self):
        choice, probe = decide()
        self.assertEqual(choice.device, "mps")
        self.assertEqual(probe.calls, 1)

    def test_auto_probe_fail_falls_back_to_cpu_with_reason(self):
        choice, _ = decide(probe=_Probe(False, "check process crashed (SIGABRT)"))
        self.assertEqual(choice.device, "cpu")
        self.assertIn("Apple GPU failed a startup check", choice.reason)
        self.assertIn("SIGABRT", choice.reason)

    def test_ci_forces_cpu_without_probe(self):
        choice, probe = decide(env={"CI": "true"})
        self.assertEqual(choice.device, "cpu")
        self.assertEqual(probe.calls, 0)

    def test_ci_still_uses_cuda(self):
        choice, _ = decide(env={"CI": "true"}, cuda=True, mps=False)
        self.assertEqual(choice.device, "cuda")

    def test_setting_cpu(self):
        choice, probe = decide(setting="cpu", cuda=True)
        self.assertEqual(choice.device, "cpu")
        self.assertEqual(probe.calls, 0)

    def test_setting_mps_skips_probe(self):
        choice, probe = decide(setting="mps", probe=_Probe(False, "x"))
        self.assertEqual(choice.device, "mps")
        self.assertEqual(probe.calls, 0)

    def test_setting_mps_without_mps_is_cpu(self):
        choice, _ = decide(setting="mps", mps=False)
        self.assertEqual(choice.device, "cpu")

    def test_unknown_setting_is_auto(self):
        choice, probe = decide(setting="banana")
        self.assertEqual((choice.device, probe.calls), ("mps", 1))

    def test_env_overrides_setting_and_ci(self):
        for env_value, cuda, mps, expected in [
            ("cpu", True, True, "cpu"),
            ("mps", False, True, "mps"),
            ("mps", False, False, "cpu"),
            ("cuda", True, False, "cuda"),
            ("cuda", False, True, "cpu"),
            (" MPS ", False, True, "mps"),
        ]:
            with self.subTest(env=env_value, cuda=cuda, mps=mps):
                choice, probe = decide(env={"SHARKEYE_DEVICE": env_value, "CI": "true"},
                                       setting="cpu", cuda=cuda, mps=mps)
                self.assertEqual(choice.device, expected)
                self.assertEqual(probe.calls, 0)

    def test_env_auto_or_garbage_ignored(self):
        for value in ("auto", "gpu", ""):
            with self.subTest(value=value):
                choice, probe = decide(env={"SHARKEYE_DEVICE": value})
                self.assertEqual((choice.device, probe.calls), ("mps", 1))

    def test_no_gpu(self):
        choice, probe = decide(mps=False)
        self.assertEqual((choice.device, probe.calls), ("cpu", 0))

    def test_known_unsupported_skips_probe(self):
        probe = _Probe(True)
        choice = ds.decide({}, None, False, True, probe, mps_unsupported="torch 2.15 needs 15")
        self.assertEqual((choice.device, probe.calls), ("cpu", 0))
        self.assertIn("not supported", choice.reason)
        # Explicit choices still win.
        self.assertEqual(ds.decide({}, "mps", False, True, probe, "x").device, "mps")
        self.assertEqual(ds.decide({"SHARKEYE_DEVICE": "mps"}, None, False, True, probe, "x").device, "mps")

    def test_unsupported_reason(self):
        self.assertIsNotNone(ds.mps_unsupported_reason("2.15.0", "14.4.1"))
        self.assertIsNotNone(ds.mps_unsupported_reason("2.16.0+cpu", "14.7"))
        self.assertIsNone(ds.mps_unsupported_reason("2.15.0", "15.0"))
        self.assertIsNone(ds.mps_unsupported_reason("2.14.1", "14.4.1"))
        self.assertIsNone(ds.mps_unsupported_reason("2.15.0", "26.1"))
        self.assertIsNone(ds.mps_unsupported_reason("2.15.0", ""))

    def test_labels(self):
        self.assertEqual(ds.DeviceChoice("mps", "").label, "Apple GPU (MPS)")
        self.assertEqual(ds.DeviceChoice("cpu", "").label, "CPU")


class CacheTests(unittest.TestCase):
    def test_cached_per_key(self):
        store, probe = _Store(), _Probe(False, "crashed")
        self.assertEqual(ds.cached_probe(store, "k1", probe)[0], False)
        ok, detail = ds.cached_probe(store, "k1", probe)
        self.assertEqual((ok, probe.calls), (False, 1))
        self.assertIn("cached", detail)
        # New app or macOS version -> check again.
        probe.result = (True, "passed")
        self.assertEqual(ds.cached_probe(store, "k2", probe), (True, "passed"))
        self.assertEqual(probe.calls, 2)

    def test_corrupt_cache_rechecks(self):
        store, probe = _Store("{not json"), _Probe()
        self.assertTrue(ds.cached_probe(store, "k", probe)[0])
        self.assertEqual(probe.calls, 1)

    def test_key_has_versions(self):
        key = ds.probe_cache_key("abc123", "2.15.0")
        self.assertIn("abc123", key)
        self.assertIn("2.15.0", key)
        self.assertIn("macOS", key)


class RunProbeTests(unittest.TestCase):
    def _run(self, code, timeout=30):
        with mock.patch.object(ds, "probe_command", return_value=[sys.executable, "-c", code]):
            return ds.run_mps_probe(timeout=timeout)

    def test_pass(self):
        self.assertEqual(self._run("print('MPS_PROBE_OK')"), (True, "passed"))

    def test_reported_failure(self):
        ok, detail = self._run("print('MPS_PROBE_FAIL: wrong results'); raise SystemExit(3)")
        self.assertFalse(ok)
        self.assertEqual(detail, "wrong results")

    def test_native_crash(self):
        ok, detail = self._run("import os; os.abort()")
        self.assertFalse(ok)
        self.assertIn("crashed", detail)
        self.assertIn("SIGABRT", detail)

    def test_hang(self):
        ok, detail = self._run("import time; time.sleep(30)", timeout=1)
        self.assertFalse(ok)
        self.assertIn("no answer", detail)

    def test_command_from_source(self):
        cmd = ds.probe_command()
        self.assertTrue(cmd[-1].endswith("mps_probe.py"))
        with mock.patch.object(sys, "frozen", True, create=True):
            self.assertEqual(ds.probe_command(), [sys.executable, ds.PROBE_FLAG])


if __name__ == "__main__":
    unittest.main()
