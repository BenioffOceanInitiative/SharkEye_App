"""The headless batch CLIs give the GUI's answer (refactor step 6).

Runs ``headless_prediction.py`` and ``sharkeye_app.py --input_dir/--output_dir`` on
sample_data/example_footage.mp4 (CPU, app-default settings) in child processes and
checks each against the golden copy of the GUI run (tests/golden/example_footage/):
the per-video detection CSV cell by cell (only the directory of `video_name` may
differ) and frames/ byte for byte; output.csv must hold the same rows.

Also checks, without the stack, that the batch module imports no PyQt (build_logging
uses it) and that the detection CSV writer and the batch share one column list.

Skipped like the golden test: no weights, no PyQt6/torch, or SHARKEYE_SKIP_GOLDEN=1.
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))

import qt_isolation  # noqa: E402
from test_golden_pipeline import GOLDEN, VIDEO, _compare_csv, _md5, _pixel_diff, _read_csv  # noqa: E402

DRIVER = HERE / "golden" / "run_batch.py"
CSV_NAME = "example_footage.mp4.csv"


def run_batch(cli, work, timeout_s=900):
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", SHARKEYE_DEVICE="cpu")
    proc = subprocess.run([sys.executable, str(DRIVER), "--cli", cli, "--video", str(VIDEO),
                           "--work", str(work)],
                          capture_output=True, text=True, timeout=timeout_s, env=env)
    out = None
    for line in proc.stdout.splitlines():
        if line.startswith("BATCH_OUTPUT_DIR="):
            out = Path(line.split("=", 1)[1].strip())
    return (out if proc.returncode == 0 else None), f"rc={proc.returncode}\n{proc.stdout}{proc.stderr}"


class BatchImportTest(unittest.TestCase):
    def test_batch_imports_no_pyqt(self):
        code = ("import sys; sys.path.insert(0, %r); import sharkeye.pipeline.batch, "
                "sharkeye.pipeline.inference, headless_prediction; "
                "bad = [m for m in sys.modules if m.startswith('PyQt')]; "
                "print(bad); sys.exit(1 if bad else 0)") % str(ROOT / "src")
        try:
            import cv2  # noqa: F401
            import scipy  # noqa: F401
        except ImportError as e:
            self.skipTest(f"pipeline deps missing: {e}")
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                              timeout=300, cwd=str(ROOT / "src"))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_build_logging_uses_the_qt_free_batch(self):
        src = (ROOT / "src" / "build_logging.py").read_text()
        self.assertIn("from sharkeye.pipeline.batch import mass_prediction", src)
        self.assertNotIn("sharkeye_app", src)


class HeadlessBatchMatchesGuiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get("SHARKEYE_SKIP_GOLDEN") == "1":
            raise unittest.SkipTest("SHARKEYE_SKIP_GOLDEN=1")
        if not VIDEO.is_file():
            raise unittest.SkipTest(f"sample video missing: {VIDEO}")
        import weights_manager
        missing = weights_manager.missing_weights()
        if missing:
            raise unittest.SkipTest(f"model weights not downloaded: {missing}")
        ok, why = qt_isolation.qt_stack_available()
        if not ok:
            raise unittest.SkipTest(why)

    def _check(self, cli):
        with tempfile.TemporaryDirectory(prefix=f"sharkeye_batch_{cli}_") as work:
            out, log = run_batch(cli, work)
            self.assertIsNotNone(out, f"{cli} batch failed:\n{log[-4000:]}")
            rel = Path("detection_results") / CSV_NAME
            problems = _compare_csv(rel, GOLDEN / rel, out / rel)
            for g in sorted((GOLDEN / "frames").glob("*")):
                o = out / "frames" / g.name
                if not o.is_file():
                    problems.append(f"frames/{g.name}: missing")
                elif _md5(g) != _md5(o):
                    problems.append(f"frames/{g.name}: bytes differ ({_pixel_diff(g, o)})")
            got = sorted(p.name for p in (out / "frames").glob("*"))
            want = sorted(p.name for p in (GOLDEN / "frames").glob("*"))
            if got != want:
                problems.append(f"frames/: {got} vs golden {want}")
            self.assertEqual(problems, [], f"{cli} batch differs from the GUI golden run:\n  "
                             + "\n  ".join(problems))
            # output.csv: the same header and rows as the per-video CSV.
            self.assertEqual(_read_csv(out / "output.csv"), _read_csv(out / rel))
            self.assertTrue((out / "processing_logs.json").is_file())

    def test_headless_prediction_cli(self):
        self._check("headless")

    def test_sharkeye_app_batch_cli(self):
        self._check("app")


if __name__ == "__main__":
    unittest.main()
