"""Golden-output test: the full GUI pipeline on sample_data/example_footage.mp4.

Runs tests/golden/run_pipeline.py (the real MainWindow offscreen, via
src/headless_review_harness.py) in a child process and compares its experiment
folder against the committed copy in tests/golden/example_footage/:

* manifest.txt          every output file's relative path (catches added/lost outputs)
* detection_results/    the per-video CSV, cell by cell; the only tolerance is the
                        directory part of `video_name` (the absolute path of the clip)
* frames/               the best-confidence frame per track, byte for byte
* shark_frames_labels.txt  every YOLO label .txt under shark_frames/, verbatim

Runs on the CPU (SHARKEYE_DEVICE=cpu) because that is byte-identical run to run.
The copy was made with the venv in CLAUDE.md (torch 2.14.1, OpenCV < 5.1, fp16 SAM);
another OpenCV changes JPEG bytes, so a frames/ mismatch on a different stack may
be the stack, not the code: the failure prints the pixel difference.

Skipped when PyQt6/torch/ultralytics are missing, Qt cannot start, the model weights
are not downloaded, or SHARKEYE_SKIP_GOLDEN=1. About 20-40 s.

Regenerate the copy ONLY for an intended output change:
    SHARKEYE_UPDATE_GOLDEN=1 python -m unittest tests.test_golden_pipeline
"""
import csv
import hashlib
import os
import shutil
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

VIDEO = ROOT / "sample_data" / "example_footage.mp4"
GOLDEN = HERE / "golden" / "example_footage"
DRIVER = HERE / "golden" / "run_pipeline.py"
COMPARED_DIRS = ("detection_results", "frames")
PATH_COLUMNS = ("video_name",)


def _md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _manifest(exp_dir):
    exp_dir = Path(exp_dir)
    return sorted(str(p.relative_to(exp_dir)) for p in exp_dir.rglob("*") if p.is_file())


def _labels(exp_dir):
    """All shark_frames YOLO labels as one text block: '<relpath>\\t<content>' per file."""
    root = Path(exp_dir) / "shark_frames"
    lines = []
    for p in sorted(root.rglob("*.txt")):
        lines.append(f"{p.relative_to(exp_dir)}\t{p.read_text().strip()}")
    return "\n".join(lines) + "\n"


def _read_csv(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def _pixel_diff(a, b):
    try:
        import cv2
        import numpy as np
        ia, ib = cv2.imread(str(a)), cv2.imread(str(b))
        if ia is None or ib is None or ia.shape != ib.shape:
            return f"shapes {None if ia is None else ia.shape} vs {None if ib is None else ib.shape}"
        d = np.abs(ia.astype(int) - ib.astype(int))
        return f"max pixel diff {d.max()}, mean {d.mean():.3f}"
    except Exception as e:  # pragma: no cover
        return f"(could not diff pixels: {e})"


def compare_to_golden(out_dir, golden_dir=GOLDEN):
    """Return a list of human-readable differences (empty = identical)."""
    out_dir, golden_dir = Path(out_dir), Path(golden_dir)
    problems = []

    want = (golden_dir / "manifest.txt").read_text().split("\n")
    want = [x for x in want if x]
    got = _manifest(out_dir)
    if want != got:
        missing, extra = sorted(set(want) - set(got)), sorted(set(got) - set(want))
        problems.append(f"manifest: missing {missing[:10]} extra {extra[:10]}")

    if (golden_dir / "shark_frames_labels.txt").read_text() != _labels(out_dir):
        problems.append("shark_frames labels differ (diff shark_frames_labels.txt)")

    for sub in COMPARED_DIRS:
        for g in sorted((golden_dir / sub).rglob("*")):
            if not g.is_file():
                continue
            rel = g.relative_to(golden_dir)
            o = out_dir / rel
            if not o.is_file():
                problems.append(f"{rel}: missing from the run")
                continue
            if g.suffix == ".csv":
                problems += _compare_csv(rel, g, o)
            elif _md5(g) != _md5(o):
                problems.append(f"{rel}: bytes differ ({_pixel_diff(g, o)})")
    return problems


def _compare_csv(rel, golden_csv, out_csv):
    gh, grows = _read_csv(golden_csv)
    oh, orows = _read_csv(out_csv)
    if gh != oh:
        return [f"{rel}: header differs\n  golden {gh}\n  run    {oh}"]
    if len(grows) != len(orows):
        return [f"{rel}: {len(grows)} rows in golden, {len(orows)} in run"]
    problems = []
    for i, (g, o) in enumerate(zip(grows, orows)):
        for col in gh:
            gv, ov = g[col], o[col]
            if col in PATH_COLUMNS:
                gv, ov = os.path.basename(gv), os.path.basename(ov)
            if gv != ov:
                problems.append(f"{rel} row {i} [{col}]: golden {g[col]!r} run {o[col]!r}")
    return problems


def write_golden(out_dir, golden_dir=GOLDEN):
    out_dir, golden_dir = Path(out_dir), Path(golden_dir)
    if golden_dir.exists():
        shutil.rmtree(golden_dir)
    golden_dir.mkdir(parents=True)
    for sub in COMPARED_DIRS:
        shutil.copytree(out_dir / sub, golden_dir / sub)
    # Store the clip as a repo-relative path so the golden copy is not tied to a machine.
    for p in (golden_dir / "detection_results").glob("*.csv"):
        header, rows = _read_csv(p)
        for r in rows:
            for col in PATH_COLUMNS:
                r[col] = f"sample_data/{os.path.basename(r[col])}"
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=header)
            w.writeheader()
            w.writerows(rows)
    (golden_dir / "manifest.txt").write_text("\n".join(_manifest(out_dir)) + "\n")
    (golden_dir / "shark_frames_labels.txt").write_text(_labels(out_dir))


def run_pipeline(work_dir, timeout_s=900):
    """Run the driver in a child process; return (output_dir or None, log text)."""
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", SHARKEYE_DEVICE="cpu")
    proc = subprocess.run([sys.executable, str(DRIVER), "--video", str(VIDEO),
                           "--work", str(work_dir), "--timeout", str(timeout_s)],
                          capture_output=True, text=True, timeout=timeout_s + 120, env=env)
    log = proc.stdout + proc.stderr
    out = None
    for line in proc.stdout.splitlines():
        if line.startswith("GOLDEN_OUTPUT_DIR="):
            out = line.split("=", 1)[1].strip()
    if proc.returncode != 0:
        out = None
    return out, f"rc={proc.returncode}\n{log}"


class GoldenPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get("SHARKEYE_SKIP_GOLDEN") == "1":
            raise unittest.SkipTest("SHARKEYE_SKIP_GOLDEN=1")
        if not VIDEO.is_file():
            raise unittest.SkipTest(f"sample video missing: {VIDEO}")
        import weights_manager
        missing = weights_manager.missing_weights()
        if missing:
            raise unittest.SkipTest(f"model weights not downloaded: {missing} "
                                    f"(python model_weights/download_models_from_gcs.py)")
        ok, why = qt_isolation.qt_stack_available()
        if not ok:
            raise unittest.SkipTest(why)

    def test_example_footage_matches_golden(self):
        with tempfile.TemporaryDirectory(prefix="sharkeye_golden_") as work:
            out, log = run_pipeline(work)
            self.assertIsNotNone(out, f"pipeline run failed:\n{log[-4000:]}")
            if os.environ.get("SHARKEYE_UPDATE_GOLDEN") == "1":
                write_golden(out)
                self.skipTest(f"golden copy rewritten in {GOLDEN}; review the git diff")
            self.assertTrue((GOLDEN / "manifest.txt").is_file(),
                            "no golden copy; make one with SHARKEYE_UPDATE_GOLDEN=1")
            problems = compare_to_golden(out)
            self.assertEqual(problems, [], "output differs from the golden copy:\n  "
                             + "\n  ".join(problems)
                             + "\nIf the change is intended: SHARKEYE_UPDATE_GOLDEN=1 "
                               "python -m unittest tests.test_golden_pipeline")


class CompareToGoldenTest(unittest.TestCase):
    """The comparison itself, on a synthetic experiment folder (fast, no Qt)."""

    def _make_exp(self, root, video_path, length="8.08", frame=b"\xff\xd8jpeg"):
        exp = Path(root)
        (exp / "detection_results").mkdir(parents=True)
        (exp / "frames").mkdir()
        (exp / "shark_frames" / "v.mp4_1").mkdir(parents=True)
        with open(exp / "detection_results" / "v.mp4.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["video_name", "Length (ft)"])
            w.writerow([video_path, length])
        (exp / "frames" / "v.mp4_1.jpg").write_bytes(frame)
        (exp / "shark_frames" / "v.mp4_1" / "frame_0000.txt").write_text("0 0.5 0.5 0.1 0.1\n")
        return exp

    def test_identical_but_for_video_path_passes(self):
        with tempfile.TemporaryDirectory() as t:
            run = self._make_exp(Path(t) / "run", "/somewhere/else/v.mp4")
            golden = Path(t) / "golden"
            write_golden(run, golden)
            self.assertEqual(compare_to_golden(run, golden), [])
            other = self._make_exp(Path(t) / "run2", "C:\\other\\v.mp4".replace("\\", "/"))
            self.assertEqual(compare_to_golden(other, golden), [])

    def test_changes_are_reported(self):
        with tempfile.TemporaryDirectory() as t:
            golden = Path(t) / "golden"
            write_golden(self._make_exp(Path(t) / "run", "/a/v.mp4"), golden)
            changed = self._make_exp(Path(t) / "run2", "/a/v.mp4", length="9.00", frame=b"other")
            (changed / "frames" / "extra.jpg").write_bytes(b"x")
            (changed / "shark_frames" / "v.mp4_1" / "frame_0000.txt").write_text("")
            problems = "\n".join(compare_to_golden(changed, golden))
            self.assertIn("Length (ft)", problems)
            self.assertIn("frames/v.mp4_1.jpg: bytes differ", problems)
            self.assertIn("extra.jpg", problems)
            self.assertIn("labels differ", problems)
            renamed = self._make_exp(Path(t) / "run3", "/a/w.mp4")
            self.assertIn("video_name", "\n".join(compare_to_golden(renamed, golden)))


if __name__ == "__main__":
    unittest.main()
