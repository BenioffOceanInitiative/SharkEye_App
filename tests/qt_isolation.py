"""Run the real SharkEye GUI code without touching the user's machine state.

Shared by the offscreen boot test and the golden-output pipeline driver. Call
``isolate()`` BEFORE importing ``sharkeye_app`` (or anything that imports it):

* QSettings("BOSL", "SharkEye_App") is redirected to a throwaway .ini file, so the
  user's real preferences are never read or written and every run starts from the
  app's defaults. (The app opens its store through ``sharkeye.settings.open_store()``,
  which looks ``QtCore.QSettings`` up at call time, so the redirect covers it.)
* ``utility.get_results_dir()`` returns a temp folder, so no experiment lands in
  the repo's ``results/``.
* Any custom ``QDialog.exec()`` (welcome/tutorial, upload prompts) is rejected at
  once instead of blocking forever offscreen; "reject" never starts an upload.

Nothing here changes app code; it is monkeypatching in the test process only.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


_STACK = {}


def qt_stack_available():
    """(ok, reason): True when PyQt6 + torch + ultralytics are installed and Qt starts.

    Qt is probed in a child process first: some Qt wheels abort the whole process
    (not an exception) when they cannot read the CPU features, e.g. inside a macOS
    sandbox ("Incompatible processor ... neon"), which would kill the test run.
    """
    if "result" in _STACK:
        return _STACK["result"]
    import importlib.util
    import subprocess

    missing = [m for m in ("PyQt6", "torch", "ultralytics", "cv2")
               if importlib.util.find_spec(m) is None]
    if missing:
        result = (False, f"not installed: {', '.join(missing)}")
    else:
        probe = subprocess.run([sys.executable, "-c", "import PyQt6.QtWidgets"],
                               capture_output=True, text=True, timeout=120)
        if probe.returncode != 0:
            msg = (probe.stderr or probe.stdout).strip().splitlines()
            result = (False, f"Qt cannot start in this environment (rc={probe.returncode}: "
                             f"{msg[0] if msg else ''})")
        else:
            result = (True, "")
    _STACK["result"] = result
    return result


def isolate(settings_dir, results_dir=None, log=print):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))

    from PyQt6 import QtCore
    from PyQt6.QtWidgets import QDialog

    _Orig = QtCore.QSettings
    if not getattr(_Orig, "_sharkeye_isolated", False):
        _Orig.setPath(_Orig.Format.IniFormat, _Orig.Scope.UserScope, str(settings_dir))

        class IniSettings(_Orig):
            _sharkeye_isolated = True

            def __init__(self, *a, **k):
                if len(a) >= 2 and all(isinstance(x, str) for x in a[:2]):
                    super().__init__(_Orig.Format.IniFormat, _Orig.Scope.UserScope, a[0], a[1])
                else:
                    super().__init__(*a, **k)

        QtCore.QSettings = IniSettings

        def _reject(self, *a, **k):
            log(f"[isolation] auto-rejected dialog {type(self).__name__} {self.windowTitle()!r}")
            return QDialog.DialogCode.Rejected

        QDialog.exec = _reject

    if results_dir is not None:
        import utility
        results_dir = str(results_dir)

        def _results_dir():
            os.makedirs(results_dir, exist_ok=True)
            return results_dir

        utility.get_results_dir = _results_dir
    return QtCore.QSettings


_SESSION = {}


def import_app():
    """Import ``sharkeye_app`` once per process behind ``isolate()``.

    Uses one temp folder per process for settings + results (removed at exit).
    Returns (module, tmp_root). Raise unittest.SkipTest yourself first if
    ``qt_stack_available()`` is False.
    """
    if "app" in _SESSION:
        return _SESSION["app"], _SESSION["tmp"]
    import atexit
    import shutil
    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="sharkeye_test_"))
    atexit.register(shutil.rmtree, tmp, ignore_errors=True)
    settings_cls = isolate(tmp / "settings", tmp / "results", log=lambda *_: None)
    import sharkeye_app

    # Belt and braces: if anything imported sharkeye_app before isolate() ran,
    # its by-name bindings still point at the real store; repoint them.
    sharkeye_app.QSettings = settings_cls
    import utility
    sharkeye_app.get_results_dir = utility.get_results_dir
    _SESSION.update(app=sharkeye_app, tmp=tmp)
    return sharkeye_app, tmp
