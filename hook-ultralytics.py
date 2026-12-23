# PyInstaller hook for ultralytics. PyInstaller only loads hooks named
# hook-<module>.py from `hookspath` (SharkEye.spec points it at the repo root); this
# file used to be called hooks-ultralytics.py and never ran, so the spec collected
# ultralytics itself. That collection now lives here, unchanged.
# No include_py_files: the .py sources were never bundled and the app does not need them.

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

hiddenimports = collect_submodules('ultralytics')
datas = collect_data_files('ultralytics')
