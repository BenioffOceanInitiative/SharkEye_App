# SharkEye Qt — remaining work

Split by who has to do it. "Agent" items are code or docs a development agent can complete
in this repo; "Human" items need a machine, account, device, license or decision the agent
does not have. Order within each section is the suggested order. See
`../docs/QT_MIGRATION_PLAN.md` (phases and gates) and `../docs/QT_DEPLOYMENT.md`
(build/test/deploy steps) for context.

## Human / manual

### Decisions
- [ ] **Qt license route for iPad.** LGPL (publish build instructions, confirm with UCSB
      licensing) or a commercial Qt subscription. Blocks App Store submission, not development.
- [ ] **iPad processing model.** Confirm the field team accepts foreground-only processing
      (screen stays on; backgrounding the app pauses the run).
- [ ] **Model distribution.** Bundle the ~450 MB of ONNX models in the app, or download them on
      first run from GCS (as the Python app does). Affects installer size and the App Store.
- [ ] **Keep writing `tracking_gifs/*.mp4`?** The Qt app does not; both apps review from the
      `shark_frames/` JPEG sequence. Only needed if something else consumes the mp4s.

### Accounts, hardware, certificates
- [ ] Apple Developer ID (macOS) and App Store Connect access (iPad) for the lab.
- [ ] A Windows 10/11 x64 machine (or VM with a DirectX 12 GPU) for the Windows build.
- [ ] A test iPad (M-series preferred) with real 5.3K footage on it.
- [ ] Windows code-signing certificate.
- [ ] GitHub Actions secrets: signing identities, notarization API key, GCS credentials.

### Manual testing (macOS, now)
- [ ] Build and run the checklist in `../docs/QT_DEPLOYMENT.md` §1 on your own footage.
- [ ] Run the guided tour end to end; confirm every highlighted control is the right one.
- [ ] Open a Qt-produced run in the PyQt6 app and a PyQt6 run in the Qt app; edit labels in
      each and confirm the other reads them.
- [ ] Upload one experiment and confirm it arrives in the bucket / Cloud Function logs.
- [ ] Parity sweep: run 5–10 representative clips (different drones, resolutions, day/glare,
      multi-shark) through both apps; compare track counts and lengths. Report any clip
      where they disagree so the agent can investigate.
- [ ] Check memory of a long 5.3K clip with Activity Monitor (target: well under the
      Python app's 3.6 GB).

## Agent (code/docs)

### macOS polish and parity (can be done now)
- [ ] Update check on startup against `UPDATE_ENDPOINT` (`sign-up` Cloud Function), using a
      `version.json` written at build time (mirror `build_logging.get_build_info`).
- [ ] First-run model download: signed-URL fetch into `<app data>/models` with a progress
      dialog (mirror `model_weights/download_models_from_gcs.py`'s fallback API).
- [ ] Synced help docs window (`help_docs_window.py` + `DocsSyncThread`): render
      `docs/USER_GUIDE_VISUAL.md` with images via Qt WebView or rich `TextArea`, with the
      same remote docs sync and version check.
- [ ] Bake the "ID / conf / length" text label into `bounding_boxes/*.jpg` (needs a small
      bitmap font in the core, e.g. stb_easy_font or an embedded 8×8 font).
- [ ] Optional `tracking_gifs/*.mp4` writer (AVAssetWriter on Apple, Media Foundation sink
      writer on Windows) if the decision above says yes.
- [ ] Review: legacy fallback that plays an old run's `tracking_gifs/*.mp4` when there is no
      `shark_frames/` sidecar (Qt Multimedia `MediaPlayer`).
- [ ] Review: "Experiment" and "ID" hidden columns and the `playback_min_frames` filter
      (`PlaybackSettingsPage`) are not applied yet.
- [ ] Settings → Past Experiments: show the note in the display name (done) and the
      per-experiment detection breakdown by label as the Python page does.
- [ ] Accessibility page: the preview should render with the exact thickness/scale the
      export uses, as the Python page does (currently approximate).
- [ ] Native file dialogs: `QtQuick.Dialogs` picks the platform dialog on macOS; verify on
      Windows and add `.MP4/.MOV` upper-case filters there.
- [ ] Multi-video runs: per-video status icons on the Home table are implemented; add the
      Python app's "Finalizing" +10 % progress step and the per-video log line in the dialog.
- [ ] Keyboard shortcuts on Review are implemented (Space, ←/→, J/K); add Esc to cancel the
      frame line editor and Enter to save.
- [ ] Unit tests: tracker fixtures captured from `tracking.py` (same detections in → same
      tracks out), CSV round-trip tests for `ResultsStore`, and a headless smoke test that
      runs `SHARKEYE_AUTORUN` on `sample_data/` and asserts the CSV.
- [ ] CMake `install()`/CPack targets so `macdeployqt` + notarization are one command.
- [ ] Bundle `sample_data/example_footage.mp4` and the models into the app bundle
      (`Contents/Resources/{sample_data,models}`) in the install step.

### Windows (needs the machine above; agent can prepare, human must run)
- [ ] Compile `core/platform/windows/mf_frame_source.cpp` for the first time; fix API
      details (`MFCreateSourceReaderFromURL`, D3D11 device manager, NV12→BGRA, keyframe
      seeking).
- [ ] If HEVC decode needs the Store "HEVC Video Extensions" on target PCs, add an
      FFmpeg-based `FrameSource` (libavcodec + d3d11va + `skip_frame=NONKEY`) behind the
      same interface.
- [ ] Verify the DirectML execution provider actually binds (log the EP list at startup).
- [ ] Parity diff of the Windows CLI vs macOS/Python on the same clips.
- [ ] `windeployqt`, ORT/DirectML DLLs beside the exe, Inno Setup or MSIX installer,
      signing. Extend `update_build_in_bucket.py` to the new artifact names.

### iPadOS (needs Qt for iOS + device; agent can prepare, human must run)
- [ ] Qt for iOS install and first Xcode build from `cmake -G Xcode -DCMAKE_SYSTEM_NAME=iOS`.
- [ ] `platform/ios/Info.plist`: document types for video, launch screen, privacy strings.
- [ ] Document picker import (copy into the sandbox before decoding); results folder in
      Documents so the Files app shows it (`UIFileSharingEnabled` is already set).
- [ ] Idle-timer disable during processing; pause/resume on backgrounding.
- [ ] Increased-memory entitlement; measure peak on real footage; keep ≤ ~2 GB.
- [ ] `shark_frames/` export off by default on iPad (storage), toggle in Settings.
- [ ] Touch pass: hit-target sizes on Review, pinch-zoom in the line editor (handler exists),
      no hover-only affordances.
- [ ] CoreML model compile caching so second launch is fast; thermal test on a long batch.
- [ ] TestFlight distribution.

### CI (agent can write; human must add secrets/runners)
- [ ] GitHub Actions: macOS (brew qt, build, run CLI on `sample_data/`, notarize, upload),
      Windows (aqtinstall, DirectML ORT, build, run CLI), iOS (xcodebuild archive).
- [ ] Cache the ONNX export (`flutter_migration/export_models.py`) from the GCS weights.

### Cleanup
- [ ] Decide what to do with `flutter_migration/`: the Qt app vendors its C++ core and the
      ONNX Runtime xcframework from there. Either move the xcframework and `models/` into
      `qt_app/third_party/` and delete the Flutter sketch, or keep it as the documented
      source. `qt_app/cmake/FindOnnxRuntime.cmake` has the default path to update.
- [ ] Commit: `qt_app/`, `docs/QT_MIGRATION_PLAN.md`, `docs/QT_DEPLOYMENT.md`, the CLAUDE.md
      section. Do not commit `qt_app/build*/` (gitignored) or model files.
