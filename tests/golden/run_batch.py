"""Child process for the headless-batch test: run one headless batch CLI once.

    python tests/golden/run_batch.py --cli headless|app --video <clip> --work <tmp>

Copies the clip into <work>/input, isolates the settings (app defaults) and the
results folder, forces the CPU, then runs ``src/headless_prediction.py`` (``headless``)
or ``src/sharkeye_app.py --input_dir/--output_dir`` (``app``) with the golden run's
drone, altitude and location. The batch writes into <work>/out.
Used by tests/test_headless_batch.py.
"""
import argparse
import os
import runpy
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True  # keep tests/golden/ free of __pycache__
sys.path.insert(0, str(HERE.parent))

import qt_isolation  # noqa: E402
from run_pipeline import DRONE, ALTITUDE, LOCATION  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", choices=("headless", "app"), required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--work", required=True)
    args = ap.parse_args()

    work = Path(args.work).resolve()
    inp, out = work / "input", work / "out"
    inp.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.video, inp / Path(args.video).name)
    os.environ["SHARKEYE_DEVICE"] = "cpu"
    qt_isolation.isolate(work / "settings", work / "results")
    os.chdir(qt_isolation.SRC)

    common = ["--input_dir", str(inp), "--output_dir", str(out), "--drone", DRONE,
              "--altitude", ALTITUDE, "--location", LOCATION]
    rc = 0
    try:
        if args.cli == "headless":
            sys.argv = ["headless_prediction.py"] + common
            import headless_prediction
            headless_prediction.main()
        else:
            sys.argv = ["sharkeye_app.py"] + common
            runpy.run_path(str(qt_isolation.SRC / "sharkeye_app.py"), run_name="__main__")
    except SystemExit as e:
        rc = e.code or 0
    except BaseException:
        import traceback
        traceback.print_exc()
        rc = 1
    print(f"BATCH_OUTPUT_DIR={out}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)


if __name__ == "__main__":
    main()
