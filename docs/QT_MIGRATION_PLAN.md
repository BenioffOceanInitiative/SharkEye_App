# SharkEye Qt Migration Plan

Target: one Qt 6 application that runs on **macOS**, **Windows**, and **iPadOS** with the same
pipeline, outputs, and interactions as the current PyQt6 app.

## Why this is a rewrite of the UI and a port of the pipeline, not a translation

The current app is Python end to end: PyQt6 for the UI, PyTorch/ultralytics for YOLO,
`segment_anything` for SAM, PyAV/cv2 for decode. None of that runs on iPadOS. There is no
PyTorch runtime for iOS and Qt for Python does not support iOS. Any iPad target therefore
forces the pipeline into native code. Once the pipeline is C++, the UI framework is a free
choice; this plan chooses Qt Quick.

Much of the pipeline port already exists in `flutter_migration/sharkeye_native/`:

| Component | File | Status |
|---|---|---|
| Keyframe sampler (port of `keyframe_sampling.py`) | `src/keyframe_sampler.cpp` | done |
| Tracker + Hungarian assignment (port of `CustomTracker`) | `src/tracker.cpp` | done, best-frame-only |
| YOLO + SAM via ONNX Runtime | `src/models.cpp` | done |
| Per-video loop, CSV, frame/box/mask JPEGs | `src/pipeline.cpp` | partial |
| Prefetching frame source | `src/prefetching_frame_source.cpp` | done |
| Apple decode (VideoToolbox, keyframe skip) | `darwin/Classes/AVFrameSource.mm` | done |
| Windows decode (Media Foundation + D3D11) | `windows/mf_frame_source.cpp` | written, not built |
| macOS parity CLI | `tools/run_pipeline_cli.mm` | builds and runs |
| ONNX exports (YOLO w/ NMS, SAM encoder + decoder) | `flutter_migration/export_models.py` | done |

That core is framework-agnostic and is reused as-is. The Flutter-specific parts
(Pigeon API, Dart UI, Swift/C++ plugin glue) are not reused.

## Decisions to make before writing UI code

1. **Qt Quick only.** Qt Widgets runs on iOS but has no touch polish and desktop metaphors
   (menu bars, file dialogs) do not fit. One Qt Quick UI for all three platforms.
2. **License.** Default to Qt under LGPLv3 (free). On macOS and Windows, ship Qt as dynamic
   libraries; that satisfies the LGPL. On iPad, Qt links statically and the App Store does
   not allow library replacement, so compliance rests on SharkEye's source being public
   (it is Apache 2.0 on GitHub) plus published iPad build instructions. Confirm this reading
   with UCSB's licensing office. Buy a commercial Qt license (per developer, per year) only
   if they reject it.
3. **Qt version and platform floors.** Qt 6.8 LTS or newer. Suggested floors: macOS 13,
   Windows 10 22H2 x64, iPadOS 17.
4. **iPad processing model.** iPadOS does not allow long ML jobs in the background.
   Processing runs in the foreground with the idle timer disabled. Confirm the field team
   accepts this.
5. **Inference backend per platform.** ONNX Runtime with the CoreML execution provider on
   Apple and DirectML on Windows (any DirectX 12 GPU; replaces today's CUDA-only path).
   CPU fallback everywhere.
6. **Decode strategy.** Keep the native decoders from the sketch (VideoToolbox, Media
   Foundation). FFmpeg is the fallback if HEVC on Windows proves a deployment problem, at
   the cost of shipping and licensing FFmpeg in an App Store build.

## What will differ from the current app

These are platform realities, not Qt limitations.

- **iPad file access** goes through the document picker and the Files app. Results are
  written to the app sandbox and exposed to Files via `UIFileSharingEnabled`.
- **iPad memory** must stay well under the current 3.6 GB desktop peak (target ≤ 2 GB).
  The C++ tracker keeps only the best frame per track; the `shark_frames/` training export
  becomes a re-decode post-pass over the track's frame range instead of held frames.
- **iPad storage.** `shark_frames/` export at full resolution is heavy; make it optional
  and default off on iPad.
- **Touch.** Hover, right-click and drag-between-lists get touch equivalents. iPadOS
  pointer support means hover still works with a trackpad.
- **`false_positives/`** is dropped; it is never populated today.
- **Thermal throttling** will slow long batches on iPad.

## Architecture

```
qt_app/
├── core/                      shared C++ (moved from flutter_migration/sharkeye_native/src)
│   ├── keyframe_sampler, tracker, models (ORT), pipeline, image_util, prefetching_frame_source
│   ├── exporters/             clip export (.mp4), shark_frames/ re-decode export, CSV
│   └── platform/
│       ├── apple/AVFrameSource.mm
│       └── windows/mf_frame_source.cpp
├── app/
│   ├── ProcessingController   QObject; signals mirror connect_worker_signals today
│   ├── PostProcessJob         QRunnable on QThreadPool (same shape as today)
│   ├── Uploader               QNetworkAccessManager + signed URLs (replaces google-cloud-storage)
│   ├── ModelDownloader        HTTP to GCS signed URL into app data dir
│   ├── ResultsModel / TrackModel   QAbstractListModel over results/<run>/
│   ├── PreviewItem            QQuickItem; texture from native frame buffer, no copy
│   ├── FrameLineEditorItem    custom Quick item: zoom, pan, pinch, line drawing
│   └── qml/
│       ├── Home, Processing, Review, History
│       ├── settings/ Drone, Confidence, Playback, DetectionLabels, Accessibility, CloudUpload
│       ├── tutorial/ overlay + tooltips
│       └── help/ Qt WebView (WKWebView / WebView2)
├── cli/                       parity CLI, all platforms
└── CMakeLists.txt
```

Threading keeps the current three mechanisms: a worker `QThread` for decode + inference +
tracking, a `QThreadPool` for per-video post-processing, and async networking for uploads.
The rule from the sketch carries over: **pixels never cross a signal.** Progress signals
carry numbers; the preview frame reaches the UI as a GPU texture.

Persistence is unchanged in shape: `QSettings("BOSL", "SharkEye_App")` with the same keys,
and the same `results/<MMDDYYYY_HHMMSS>/` layout (`frames/`, `bounding_boxes/`, `masks/`,
`detection_results/`, `tracking_gifs/`, `shark_frames/`, `experiment_note.txt`).

## Phases

Each phase ends at a gate. Do not start the next phase until the gate passes.

### Phase 0: Decisions
Resolve the six decisions above. Create the `qt_app/` CMake project and a CI job that
installs Qt (aqtinstall) and builds an empty app on all three targets.

**Gate:** empty Qt Quick app launches on macOS, Windows, and an iPad.

### Phase 1: Core parity (no Qt involved)
- Move the C++ core out of `flutter_migration/` into `qt_app/core/`.
- Finish `pipeline.cpp`: CSV columns identical to `detection_results/<video>.csv`, frame /
  box / mask JPEG outputs, `experiment_note.txt`.
- Add exporters: per-track `.mp4` clip (≤1080p, mp4v) and `shark_frames/` with YOLO
  `.txt` labels, `meta.json`, `classes.txt`, implemented as a re-decode post-pass.
- Length math: single source of truth for `DRONE_ALTITUDE_M`, `SENSOR_WIDTH_MM`,
  focal length, `ORIGINAL_WIDTH/HEIGHT`, driven by the drone/resolution→FOV settings map.
- Build the parity CLI on Windows with `mf_frame_source.cpp`; validate HEVC decode.
- Unit tests for the tracker against fixtures captured from `tracking.py`.

**Gate:** CLI output on the lab's test corpus matches the Python app: same track count,
same labels, lengths within tolerance, CSVs diff clean. Both macOS and Windows.

### Phase 2: Processing path in Qt
- `ProcessingController`, worker thread, video queue, `PostProcessJob` on `QThreadPool`.
- `PreviewItem` fed from the native buffer at ~10 Hz.
- Home screen (video selection, drone/resolution pick) and Processing screen (live
  preview, progress, per-video status).
- `ModelDownloader` with first-run download of the ONNX files.

**Gate:** a run started from the Qt UI produces a `results/<run>/` folder identical to the
Phase 1 CLI output. Preview does not add measurable time to the run.

### Phase 3: Review, history, settings
- Review screen: track list, clip player (Qt Multimedia or JPEG-sequence player with the
  legacy GIF read fallback), label correction writing back to the CSV, experiment note
  editing, upload trigger.
- History (`HistoricalExperimentsPage` equivalent) reading `results/` back.
- All settings pages backed by `QSettings` with the same keys and defaults as
  `MainWindow.initialize_settings()`.
- `Uploader` posting to the existing Cloud Function via signed URLs; `UPLOAD_FOLDERS`
  without `false_positives/`.

**Gate:** a reviewer can complete the full correct → export → upload loop on all three
platforms, and the uploaded payload matches what the Python app sends.

### Phase 4: Frame line editor, tutorial, help
- `FrameLineEditorItem` with zoom, pan, pinch, and line drawing; length recompute via the
  shared length math.
- Tutorial overlay, tooltips, replay and skip.
- Help docs via Qt WebView, with the existing docs sync.

**Gate:** feature parity checklist against the PyQt6 app is complete on desktop.

### Phase 5: iPad hardening
- Document picker import, Files app export, security-scoped bookmarks.
- Idle-timer disable during processing; graceful stop on backgrounding.
- Increased-memory entitlement; measure peak on real 5.3K footage.
- CoreML execution-provider model compile caching for fast second launch.
- Thermal behavior on long batches; `shark_frames/` off by default.
- Touch pass over every screen.

**Gate:** the field team processes a real flight's footage on an iPad end to end.

### Phase 6: Packaging and cutover
- macOS universal binary, signed and notarized.
- Windows x64 installer; DirectML requirement documented.
- iPad via TestFlight, then App Store or ad hoc distribution.
- GitHub Actions per platform; `update_build_in_bucket.py` adapted to the new artifacts.
- Run Python and Qt side by side on the corpus one final time, then retire the
  PyInstaller build and `SharkEye.spec`.

**Gate:** all three builds published from CI and accepted by the field team.

## Parallelism

After Phase 2, UI screens (Phases 3 and 4) and iPad hardening (Phase 5) are independent
and can proceed in parallel. Phase 1 blocks everything and should not be rushed.

## Risks

| Risk | Mitigation |
|---|---|
| Qt LGPL compliance on iOS (static linking, App Store) | Public source + build docs; legal confirmation in Phase 0; commercial license as fallback |
| HEVC decode on Windows via Media Foundation needs the HEVC extension | FFmpeg-based `FrameSource` fallback; core unchanged |
| iPad memory kill | Best-frame-only tracker, ≤1080p artifacts, `shark_frames/` off; measure in Phase 5 |
| SAM encoder speed on iPad | Runs once per significant track, off the hot path; fp16 via CoreML |
| Qt WebView availability (WebView2 on Windows) | WebView2 runtime ships with Windows 11; bundle the evergreen installer for Windows 10 |
| Drift between C++ core and `tracking.py` during the transition | Parity CLI in CI, fixture tests; freeze Python pipeline changes once Phase 1 passes |

## Status (as of 2026-10-13)

`qt_app/` exists and builds on macOS (Qt 6.12, Homebrew). Done: Phase 1 core parity on the
sample clip (same track, same detection count, lengths within 1%, CSV columns identical),
Phase 2 (processing path, live preview, run folder), most of Phase 3 (Review with clip
playback and overlay, label edits, deletes, notes, history, all settings pages, cloud
upload) and the Phase 4 frame line editor and the interactive guided tour (same 21 steps and
texts as `tutorial.GuidedTour`, spotlight + bubble, click-gated steps). Help is a condensed
page rather than the synced docs window. Not yet done: Windows build (`mf_frame_source.cpp`
is unbuilt), iPad build and hardening (Phase 5), update check, model download on first run,
CI packaging (Phase 6), and a multi-video parity sweep over the lab's corpus. Build, test and
deployment steps per platform are in `docs/QT_DEPLOYMENT.md`.

## Out of scope

- Retraining or changing the YOLO/SAM models.
- Server-side changes to the upload Cloud Function.
- `src/archive/` (already dead).
