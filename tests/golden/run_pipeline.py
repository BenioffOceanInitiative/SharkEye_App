"""Child process for the golden-output test: run the real GUI pipeline once.

Runs ``src/headless_review_harness.py`` (real ``MainWindow``, offscreen) on one
video with isolated settings, a temp results folder, the CPU device and no Review
interaction, then prints ``GOLDEN_OUTPUT_DIR=<experiment folder>`` for the parent.

    python tests/golden/run_pipeline.py --video sample_data/example_footage.mp4 --work <tmp>

Used by tests/test_golden_pipeline.py; also handy to run by hand.
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import qt_isolation  # noqa: E402

# Pipeline settings the golden copy was made with (passed to the harness).
DRONE = "Air 2S"
ALTITUDE = "40"
LOCATION = "Golden Test"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--work", required=True, help="scratch folder: settings/, results/, shots/")
    ap.add_argument("--timeout", default="900")
    args = ap.parse_args()

    work = Path(args.work).resolve()
    video = str(Path(args.video).resolve())
    # CPU gives byte-identical output run to run (MPS differs in the 7th decimal).
    os.environ["SHARKEYE_DEVICE"] = "cpu"

    qt_isolation.isolate(work / "settings", work / "results")
    os.chdir(qt_isolation.SRC)

    import headless_review_harness as h

    # Skip the harness's Review-screen label flip: it would edit the CSV we compare.
    def _no_interaction(window, snap, log, done_cb):
        done_cb()
    h.exercise_review = _no_interaction

    sys.argv = ["headless_review_harness.py", "--video", video, "--drone", DRONE,
                "--altitude", ALTITUDE, "--location", LOCATION,
                "--shots", str(work / "shots"), "--timeout", args.timeout,
                "--shot-interval", "3600"]
    rc = h.main()

    results = work / "results"
    # results/ also gets logs/ and a <video>_training_frames.zip; an experiment
    # folder is the one with detection_results/.
    exps = sorted(p for p in results.iterdir() if (p / "detection_results").is_dir()) \
        if results.is_dir() else []
    if len(exps) == 1:
        print(f"GOLDEN_OUTPUT_DIR={exps[0]}", flush=True)
    else:
        print(f"GOLDEN_ERROR expected 1 experiment folder in {results}, found {len(exps)}", flush=True)
        rc = rc or 4
    # os._exit: skip interpreter teardown of Qt/torch threads (can hang or segfault
    # after QApplication has quit); stdout is already flushed.
    sys.stdout.flush()
    os._exit(rc)


if __name__ == "__main__":
    main()
