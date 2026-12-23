# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

SharkEye is a PyQt6 desktop app (Benioff Ocean Science Laboratory) that analyzes drone footage to detect, track, and measure sharks. It runs a YOLO detector per frame, links detections into per-object tracks, segments the best frame with SAM (Segment Anything) to estimate length, and presents a Review screen for humans to correct labels and export/upload results.

## Commands

Setup and run (README):
```bash
python -m venv ocean && source ocean/bin/activate   # the venv lives in ./ocean, not ./venv
pip install -r requirements.txt
python model_weights/download_models_from_gcs.py     # needs GCS auth or falls back to a signed-URL API
python src/sharkeye_app.py                            # launch the GUI
```

Headless batch prediction (no GUI, CLI over a directory of .mp4s):
```bash
python src/headless_prediction.py --sam_model_path model_weights/sam_vit_b_01ec64.pth \
    --input_dir <dir_of_mp4s> --output_dir ./headless_predictions
```
`sharkeye_app.py` also has an embedded headless batch path: passing **both** `--input_dir` and `--output_dir` runs `mass_prediction(...)` and never creates a `QApplication` (writes a single `output.csv` + `frames/bounding_boxes/masks/false_positives/`, a subset of the GUI outputs). With no `--input_dir` it launches the GUI; the `--testing` flag only affects that GUI path, forcing the `minimal` Qt platform for CI/no-display boot smoke-tests. There is **no `--headless` flag** — batch mode is triggered by the `--input_dir`/`--output_dir` pair. A third headless path, `src/headless_review_harness.py`, drives the *real* GUI offscreen (`QT_QPA_PLATFORM=offscreen`) end-to-end and is the only one with full pipeline parity.

Build the distributable app (PyInstaller):
```bash
pyinstaller SharkEye.spec --noconfirm      # bundles model weights + Qt/torch/cv2 data into dist/
```
`update_build_in_bucket.py` uploads a built `SharkEye_{macOS_Intel,macOS_Silicon,Windows,Windows_Setup,Windows_GPU,Windows_GPU_Setup}_<date>.{dmg,zip,exe}` to the `sharkeye-app-build` GCS bucket; each prefix replaces only its own previous build. CI equivalents live in `.github/workflows/` (per-platform compile jobs).

**Releases** run on a `v*` tag push (`git tag v1.2.3 && git push origin v1.2.3`), not on pushes to main. A manual run (`workflow_dispatch`) builds and smoke-tests, and publishes only with `publish` ticked. `latest_version.json` is written only after the bucket upload succeeds. Windows builds CPU-only torch by default; `torch_variant=cu118` builds the optional NVIDIA build (`..._GPU_...`), which does not touch `latest_version.json`.

`SharkEye --smoke-test [REPORT]` (the built app or `python src/sharkeye_app.py`) builds the main window on the `minimal` Qt platform, runs YOLO and SAM once, and exits 0, or 1 with a traceback; every compile workflow runs it on the frozen app before packaging.

### Build maintenance (things that expire or drift)

The CI builds depend on things outside this repo that change on their own schedule. When a build that used to work starts failing (or the built app crashes on launch) with no code change, check these first:

- **GitHub runner images get retired.** A job that fails instantly with `The configuration '<image>-...' is not supported` means the `runs-on:` image was retired, not that the code broke. Fix: bump `runs-on:` to the oldest image still hosted (smallest jump) and rebuild. Retirements are announced on the [GitHub changelog](https://github.blog/changelog/label/actions/) and in [actions/runner-images](https://github.com/actions/runner-images) with brownouts beforehand. History and known upcoming dates:
  - `macos-14` retired 2026-11-02 → Silicon build moved to `macos-15`.
  - `macos-15` / `macos-15-intel` retirement is expected around fall 2027. GitHub has signalled that Intel (x64) macOS runners are being phased out, so the **Intel build may have no hosted runner after that** — check whether a newer Intel image (e.g. `macos-26-intel`) is still offered; otherwise drop the Intel build or use a self-hosted Intel Mac.
  - `windows-latest` moves to new Windows Server versions without notice in this repo; pin a version if a move breaks the build.
- **torch and torchvision must be pinned as a matched pair** (`compile-app_macOS_M1.yaml`). `requirements.txt` is unpinned, and `ultralytics` pulls the latest torchvision, which upgrades torch past a torch-only pin. The workflow asserts the installed versions right after install. To upgrade: pick the pair from the [torchvision compatibility table](https://github.com/pytorch/vision#installation), change both the `pip install` line and the assert, rebuild, and launch the built app before releasing. The Intel and Windows workflows are not pinned; Intel is held back only because PyTorch stopped publishing Intel macOS wheels.
- **torchvision's native ops library is bundled by `SharkEye.spec`, not by PyInstaller's hook.** It is loaded via `torch.ops.load_library()`, which import analysis can't see; torchvision 0.29 renamed it (`_C.so` → `_C_stable.so`) and the stock hook silently bundled nothing, so the app died at startup with `operator torchvision::nms does not exist`. The spec now collects every native lib in the torchvision package by suffix and aborts the build if no `_C*` library is found. If that abort fires after a torchvision upgrade, look at what the new wheel ships in `site-packages/torchvision/` and update the check.
- **The Silicon app's minimum macOS is set by the bundled wheels, not by `runs-on:` or `MACOSX_DEPLOYMENT_TARGET`.** As of Dec 2026 it is **macOS 14**: torch (≥ 2.12), numpy, scipy and PyAV all resolve to `macosx_14_0_arm64` wheels, and OpenCV is held at `opencv-python-headless<5.1` (`macosx_13_0`; 5.1.0.95 ships only `macosx_15_0` wheels). pip picks the newest wheel tag the *runner's* OS allows, so a newer runner image or a new release can silently raise the floor — prefer the oldest hosted image. The Silicon workflow's "Check the minimum macOS of bundled native libraries" step fails the build if any `.so`/`.dylib` has `minos` above 14.0, and `SharkEye.spec` sets `LSMinimumSystemVersion` 14.0 on arm64 so older macOS refuses to open the app instead of crashing; change both together. To check a built app by hand: `otool -l <lib> | grep -A3 LC_BUILD_VERSION` (look at `minos`) across `Contents/Frameworks`. Lowering the floor means pinning older versions of all of those packages, not just torch.
- **torch ≥ 2.15 supports the Apple GPU (MPS) only on macOS 15+.** 2.15.0 still reports MPS as available on macOS 14 and then aborts natively on the first matmul (pytorch/pytorch#204594, fixed after 2.15.0 by #207537). The app therefore runs on the CPU on macOS 14 with torch ≥ 2.15 (see device selection below). The Apple Silicon build therefore pins torch 2.14.1 (+ torchvision 0.29.2, the only arm64 torchvision that accepts 2.14.x): same results and speed as 2.15.0 (measured 2026-12-23), and #204594 reports MPS works on macOS 14 with it. The startup MPS check still falls back to CPU if not. Move to a torch release that contains #207537 when one ships.
- **CI smoke-launches the built app** (`--smoke-test`, see above) and fails the job if it crashes, hangs (15 min) or cannot load a model. It does not process a real video or click through the UI, so still launch a new build once by hand before announcing it.

### Tests (the safety net for refactoring)

One command runs everything: `python -m unittest discover -s tests` (from the repo root, in the app's venv). ~30 s with the full stack and weights; tests whose requirements are missing **skip** with the reason, never fail. Run it before and after every refactor step; the golden test plus the boot test are the gate.

- **Pure-logic tests** (`test_review_status.py`, `test_weights_manager.py`, `test_device_select.py`): pandas + numpy only, no Qt/torch. `test_review_status` also covers the upload relabel and the detection-CSV writer from `src/sharkeye/`.
- **`test_app_helpers.py`**: ~25 pure helpers that moved out of `sharkeye_app.py` into `src/sharkeye/` (`format_time`, `format_experiment_date`, `validate_*`, experiment-note helpers, `get_experiment_video_names`, `add_experiment_info`, settings helpers, `add_drone_to_settings`, `label_to_yolo_class`, `_remove_partial_video_outputs`, upload state, `experiment_fingerprint`, `add_experiment_to_zip`, `upload_experiment` with mocked HTTP). They import `src/sharkeye/` directly (no Qt); `ReExportTest` and the settings tests import the GUI module and skip without PyQt6 + torch + ultralytics. They pin the behaviour, quirks included ("current behaviour" comments).
- **`test_experiment_store.py`**: `ExperimentStore` over temp results folders: paths, experiment listing, reading a legacy CSV without the review columns, manual length, label save outcomes, confirm-all, delete track (row archived to `deleted_tracks/`, last track removes the CSV / the experiment folder, an unreadable CSV never wipes the experiment) and notes. pandas + numpy only.
- **`test_app_boot.py`**: builds the real `MainWindow` offscreen and visits Home (queues a video) → every Settings page → Review Previous Experiments on a seeded experiment (track selected) → Home. Model loading, update check, docs sync and upload-retry prompt are stubbed; no weights or network needed. ~3 s.
- **`test_golden_pipeline.py`**: runs `src/headless_review_harness.py` (the real GUI pipeline, offscreen, CPU) on `sample_data/example_footage.mp4` in a child process (`tests/golden/run_pipeline.py`) and compares with `tests/golden/example_footage/`: the file manifest, the detection CSV cell by cell (only the directory part of `video_name` is ignored), `frames/` byte for byte, and every `shark_frames` YOLO label. Skipped when the weights are not downloaded or `SHARKEYE_SKIP_GOLDEN=1`. ~20 s. The copy was made with torch 2.14.1, OpenCV < 5.1 and the fp16 SAM; another OpenCV version changes JPEG bytes, and the failure prints the pixel difference so you can tell. Regenerate it **only for an intended output change**, and review the diff: `SHARKEYE_UPDATE_GOLDEN=1 python -m unittest tests.test_golden_pipeline`.
- `tests/qt_isolation.py` is what keeps the GUI tests off the user's machine state: QSettings go to a temp `.ini` (app defaults every run), `get_results_dir()` to a temp folder, and custom `QDialog.exec()` is auto-rejected. Use it (`isolate()` / `import_app()`) for any new GUI test, and import `sharkeye_app` only through it.
- Qt aborts the whole process (not an exception) inside a macOS sandbox that hides CPU features ("Incompatible processor ... neon"); the GUI tests probe Qt in a child process first and skip. Agents running these need the sandbox off.

Also run `python src/sharkeye_app.py --smoke-test` after a refactor step (loads YOLO + SAM once). The `*_test.yml` workflows are build/upload smoke checks, not unit tests; no CI job runs `tests/` yet.

## Architecture

### The processing pipeline
Video → YOLO detection (per frame) → `CustomTracker` → post-processing (segmentation, CSV, per-track `.mp4` clips, `shark_frames/` training export) → Review UI.

- **Detection**: `MainWindow.setup_model()` loads the YOLO weights (`MODEL_PATH`) onto CUDA/MPS/CPU and runs a dummy warm-up inference so the first real video doesn't stall.
- **`CustomTracker`** (`src/tracking.py`, shared by every inference path) links detections across frames using motion prediction + the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`). One track = one physical object. Tracks are never deleted mid-video; `min_frames`/`confidence_threshold` only gate the "significant"/"Shark Detected" count. See `docs/CUSTOM_TRACKER_BREAKDOWN.md` for the per-track data structures and cost function.
- **Length estimation** has one implementation, `src/sharkeye/domain/measurement.py`: `ground_pixel_size_m` (drone altitude + horizontal FOV projected onto the frame width) feeds both the SAM mask length (`calculate_shark_length_from_pixel`, re-exported by `segmentation_model`) and the tracker's box length (`CustomTracker._pixel_size_m`). `tracking.py` re-exports the constants and imports SAM/torch only inside `segment_track`, so importing it does not load torch.

### Threading model (important)
The app is single-window but heavily threaded — three distinct Qt concurrency mechanisms:
- **`VideoProcessingWorker(QObject)`** runs YOLO inference + tracking on a `QThread` (moved via `moveToThread`), communicating back to `MainWindow` via `pyqtSignal`s wired in `connect_worker_signals`. Videos are processed one at a time from `video_queue` (`process_next_video`).
- **`PostProcessJob(QRunnable)`** runs on `self.postproc_pool` (a `QThreadPool`) so per-video export (GIF/MP4 clip encoding, training-frame export) happens in the background while the *next* video's inference already begins. Dispatched via `dispatch_postproc_job`.
- **`UploadJob(QObject)`** (started via `start_background_upload`) uploads experiments on a daemon Python thread (so quitting mid-upload can't abort the process); results come back via the queued `upload_finished` signal. `upload_experiment` POSTs with a timeout and exponential-backoff retry and records each outcome in the experiment's `upload_state.json`; unfinished uploads are offered for retry at launch.

When editing the processing flow, respect the signal boundaries — never touch Qt widgets from a worker thread; emit a signal and update UI in the `MainWindow` slot.

### Segmentation
`src/segmentation/segmentation_model.py` wraps SAM. `SamPredictorCache` lazily loads and caches the SAM predictor (device via `_get_device()`); `release_sam_model()` frees it. SAM is the heavyweight dependency (`sam_vit_b` weight is ~375 MB). The app bundles an fp16 copy (`sam_vit_b_01ec64_fp16.pth`, ~188 MB) that `download_models_from_gcs.py` derives via `model_weights/make_fp16_sam.py`; it is cast back to fp32 at load, and falls back to the fp32 file when the fp16 one is absent. SAM, the CSV and the clip export run in `PostProcessJob`, sharing the GPU with YOLO through `utility.GPU_LOCK`. The job reports progress through `PostProcessSignals.progress` (a GUI-thread QObject, queued delivery): per track a small (≤960 px) preview with the SAM box and a zoom inset, then the mask overlay and length, then CSV/export/clips steps. `MainWindow.on_postproc_progress` shows it (throttled to ~10/s) only while no detection is running, so the detection preview keeps priority; never send full-res frames through it.

### Qt-free package `src/sharkeye/` (refactor in progress, audit Part B)
Logic is moving out of `sharkeye_app.py` into `src/sharkeye/`, which never imports PyQt widgets: `config.py` (URLs, playback speeds), `settings.py` (`AppSettings`), `formatting.py`, `domain/labels.py` (labels + YOLO class map), `domain/drones.py` (default drone map, resolution keys), `domain/measurement.py` (GSD/length), `storage/experiment.py` (experiment folder, notes, detection-CSV writer, and `ExperimentStore`: every detection-CSV read/write, deleted_tracks, notes and per-experiment paths; `MainWindow` gets one via `experiment_store()` and keeps only the dialogs), `services/upload.py` (upload state, zip, retrying POST). `sharkeye_app.py` re-exports every moved name, so `sharkeye_app.<name>` still works; new code should import from `sharkeye.*`.

### UI structure
`sharkeye_app.py` is a single ~6500-line file. `MainWindow` is a `QMainWindow` using a `QStackedWidget` to switch between Home (video selection), a live processing/preview view, and the Review screen. Custom widgets of note: `FramePlayer` (QLabel subclass that plays frame sequences / video / GIF for detection review), `DraggableListWidget`, and `SwitchControl`/`QComboBox` shadowing subclasses. Settings live in nested `QDialog` pages (`SettingsDialog` → `DroneSettingsPage`, `ConfidencePage`, `DetectionLabelsPage`, `AccessibilityPage`, `CloudUploadPage`, `HistoricalExperimentsPage`, etc.).

### Persistence & results
- **Settings**: `QSettings("BOSL", "SharkEye_App")`, opened only through `src/sharkeye/settings.py`: `AppSettings` has a typed property per preference, `Key` names every key and `DEFAULTS` is the one key/default table (drone/resolution→FOV map as JSON, confidence threshold, min_frames, detection labels, auto-upload flag, review and window state). Values are stored as strings exactly as earlier builds wrote them; `tests/test_settings.py` checks an old `.ini` reads the same. Defaults are seeded by `ensure_app_settings()` (`AppSettings.seed_defaults`). Drone resolution keys (`"(w, h)"`) are parsed with `domain.drones.parse_resolution_key`, never `eval`.
- **Results**: written under `results/<MMDDYYYY_HHMMSS>/` (one folder per experiment/run). Where `results/` lives (`utility.get_results_dir()`): the repo root in dev; in the built macOS app **always** `~/Library/Application Support/SharkEye/results` (never inside the `.app` — that would be wiped on update and breaks the code signature; older builds wrote to `Contents/MacOS/results`, which is moved across once on first launch); on Windows next to the exe, or `%LOCALAPPDATA%\SharkEye\results` when installed under Program Files. Per-video/per-track outputs, with where each is written:
  - `frames/<video>.mp4_<trackID>.jpg` — raw best-confidence frame per track.
  - `bounding_boxes/<video>.mp4_<trackID>.jpg` — same frame with a baked-in box + ID/conf/length label.
  - `masks/<video>.mp4_<trackID>.jpg` — SAM mask overlay, written **only for significant tracks** (sub-threshold tracks get a frame + box but no mask).
  - `detection_results/<video>.mp4.csv` — one CSV per video, one row per track (the file the Review screen edits).
    Schema 2 (`src/review_status.py`) appends `review_status` (unreviewed / confirmed / relabelled / deleted), `reviewed_at`, `model_label`, `model_version` (weights name + sha256 prefix), `app_version` and `schema_version`. Sub-threshold tracks are labelled `Low confidence`, not `Shark`. Legacy CSVs without these columns read as `unreviewed`. Only `confirmed`/`relabelled` rows are human-checked; training should use only those.
  - `deleted_tracks/<video>.mp4.csv` — rows of tracks a reviewer deleted, kept with `review_status=deleted` and uploaded, so training knows they were rejected.
  - `tracking_gifs/<video>_<trackID>.mp4` — the per-track clip. Despite the folder name these are **`.mp4` (mp4v)** files, not GIFs; GIFs only survive as a legacy *read* fallback in the Review player.
  - `shark_frames/<video>_<trackID>/` — every sampled frame at full res + a YOLO `.txt` label per frame (empty = negative) + `meta.json` + a top-level `classes.txt`. This is the **largest** output and feeds retraining/upload; it is written asynchronously by `PostProcessJob`.
  - `experiment_note.txt` — seeded with the video names, editable in Review.
  - `false_positives/` — created but **never populated** in the current pipeline (dead output, still listed in `UPLOAD_FOLDERS`).
  Frames/boxes/masks/CSV are written synchronously on the worker thread; `tracking_gifs/` and `shark_frames/` are written later on `postproc_pool`, so they can lag the CSV. The "Previous Experiments" history UI reads these folders back. `utility.get_results_dir()` / `resource_path()` resolve paths differently in dev vs. a frozen PyInstaller bundle (`sys._MEIPASS`, Mac `.app` Resources) — use these helpers rather than hardcoding paths.

### Cloud
Uploads go to the Google Cloud Function at `https://us-central1-sharkeye-329715.cloudfunctions.net/sharkeye-app-upload`. Model weights are pulled from the `sharkeye-app-models` GCS bucket; builds are pushed to `sharkeye-app-build`.

## Conventions & gotchas

- **`src/archive/` is dead code** — an older Kivy/earlier-architecture version. Ignore it unless explicitly asked.
- **Model weights and the `ocean/` venv are gitignored and huge** — never commit them. `model_weights/*.pt` and `*.pth` are downloaded, not versioned.
- **Missing weights are downloaded by the app itself** (`src/weights_manager.py`). `ModelLoader` checks for the detector + SAM at launch and, if absent, fetches them from the signed-URL API on its background thread (progress in the status bar and on the Process button), then loads and starts a pending Process click. Downloads go to `<name>.part` and are renamed only after the size and the bucket's MD5 (`x-goog-hash`) match. Location: `model_weights/` from source (if writable); in a frozen app `<user data dir>/model_weights` (macOS `~/Library/Application Support/SharkEye/model_weights`, Windows `%LOCALAPPDATA%\SharkEye\model_weights`), never inside the bundle. Always resolve weight paths through `weights_manager` (`detector_path()`, `sam_checkpoint_path()`), not `resource_path('model_weights/...')`. A failed download/load shows a dialog with Retry and the folder path; it must never leave the UI waiting. `SHARKEYE_WEIGHTS_API_URL` overrides the API URL (to test the failure path). `download_models_from_gcs.py` uses the same downloader for its fallback.
- `CustomTracker` lives once, in `src/tracking.py` (GUI, `mass_prediction`, `headless_prediction` all import it); the GSD/length math lives once, in `sharkeye/domain/measurement.py`.
- Length/measurement math assumes a specific source resolution (`ORIGINAL_WIDTH, ORIGINAL_HEIGHT = 2688, 1512`) and downscaled model input (640×640).
- **Device selection goes through `utility.select_torch_device()` / `get_device_choice()`** (logic in `src/device_select.py`), decided once per process. Order: `SHARKEYE_DEVICE=cpu|mps|cuda`, then CUDA, then `CI=true` → CPU, then Settings → Processing Device (Automatic / Apple GPU / CPU, QSettings `processing_device`), then Automatic: on a Mac, MPS only if a startup check passes. The check (`src/mps_probe.py`) runs a small MPS workload in a child process (frozen: the app re-launched with `--probe-mps`, handled at the top of `sharkeye_app.py` before Qt loads), because MPS failures are often native crashes. Crash, hang (120 s), error or wrong numbers → CPU. The result is cached in QSettings `mps_probe_result`, keyed by app version + macOS + torch; saving Automatic in Settings clears it. `SHARKEYE_MPS_PROBE_SIMULATE=crash|hang|error|wrong` fakes a failure. The device and reason show in the status bar and log. `PYTORCH_MPS_HIGH_WATERMARK_RATIO` is left at PyTorch's default (0.0 removes the memory cap). Native crashes leave a Python stack in `<user data dir>/logs/crash.log` (faulthandler, enabled before the heavy imports).
- **Frame sampling** is shared across all three inference loops via generators with a `send(had_detection)` feedback contract. `frame_sampling.iter_sampled_frames` is the grab-through (decode-every-frame) sampler; `keyframe_sampling` decodes only keyframes over empty water and goes dense around detections (`SHARKEYE_KEYFRAME_SAMPLING`, default **on**) — on 5.3K HEVC drone footage it is ~5–10x faster than grab-through with equal recall. In keyframe mode, detection timestamps come from `frame_num/fps`, not `cap.get(POS_MSEC)` — the shared `cap` is not advanced by reads.
