# Setup
SharkEye runs on Python 3.11 with the exact package versions the release build of your
platform uses (`requirements/lock-<platform>.txt`). With [uv](https://docs.astral.sh/uv/)
installed, one command creates the `ocean` virtual environment (uv fetches Python 3.11
if needed, whatever Python your system has):

macOS
```
requirements/setup-dev.sh
source ocean/bin/activate
```

Windows (PowerShell; `cu118` instead of `cpu` for an NVIDIA GPU)
```
uv venv --python 3.11 ocean
uv pip sync --python ocean\Scripts\python.exe --index-strategy unsafe-best-match requirements\lock-windows-cpu.txt
ocean\Scripts\activate
```

Without uv: `python3.11 -m venv ocean`, activate it, then
`pip install --no-deps -r requirements/lock-macos-arm64.txt` (or your platform's lock; `--no-deps` keeps pip from adding the desktop opencv-python that ultralytics asks for; Windows
locks need `--extra-index-url https://download.pytorch.org/whl/cpu`).

Where the versions come from: `requirements.txt` lists what the app imports,
`requirements/tools.txt` what building and the CI scripts need, and
`requirements/constraints-<platform>.txt` the deliberate pins (torch, OpenCV, PyQt6,
PyInstaller). `requirements/lock.sh` turns them into the lock files; CI installs from the
same locks. To change a version, edit an input, run `requirements/lock.sh`, and rebuild.

Install Model Weights
```
python model_weights/download_models_from_gcs.py
```

Optional: if the weights are missing, the app downloads the detector and SAM model (~420 MB) by itself on first launch and shows the progress. From source they go to `model_weights/`; the installed app keeps them in `~/Library/Application Support/SharkEye/model_weights` (macOS) or `%LOCALAPPDATA%\SharkEye\model_weights` (Windows).

Start App
```
python src/sharkeye_app.py
```

# PyInstaller app
Create an Executable App
```
pyinstaller SharkEye.spec --noconfirm
```

# Installing on macOS
The macOS build ships as a `.dmg`. Open it and drag **SharkEye** into your
**Applications** folder.

Because the app is not yet Apple-notarized, macOS quarantines it on first download.
On older macOS you can right-click the app → **Open**. On macOS 15 (Sequoia) that option
is gone, so run this once to clear the quarantine flag:
```
xattr -dr com.apple.quarantine /Applications/SharkEye.app
```
The app will then launch normally. (Notarizing the build with an Apple Developer ID would
remove this step for everyone — see the distribution notes in the build plan.)
