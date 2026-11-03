# SharkEye Flutter — remaining work to replace the PyQt6 app

This is everything left between today's Flutter app and a release that can retire the PyQt6
app (`src/sharkeye_app.py`) on macOS, Windows and iPad. Each item says **what** to do, **why**
it matters, **where** the work lives, and **done when** it can be ticked off.

Owners:

- **[agent]** — code or docs a development agent can complete in this repo.
- **[you]** — needs a decision, an account, hardware, a certificate, or hands-on testing.
- **[agent → you]** — the agent prepares it; a person has to run or confirm it.

Current state (see `README.md` § Status): macOS debug builds run end to end from the repo. The
iPad simulator runs end to end. Windows has never been compiled. Nothing in `flutter_migration/`,
`qt_app/` or the new docs is committed yet.

Order of work: settle **§1 Decisions** first, because several items depend on them. Then
**§2 Cross-app parity**, which is the biggest functional gap. Then the platform sections in any
order.

---

## 1. Decisions [you]

These block or reshape the work below. Write the answer into this file when you decide.

- [ ] **Flutter or Qt.** There are now two full rewrites: `qt_app/` (Qt Quick) and
  `flutter_migration/` (Flutter). Both sit on one C++ core, `qt_app/core`, which the Flutter
  plugin reaches through the `sharkeye_native/core` symlink. Keeping both doubles every UI
  change.
  - *If Flutter:* move `qt_app/core` (plus `cmake/FindOnnxRuntime.cmake` and `third_party/`)
    into `flutter_migration/sharkeye_native/core`, replace the symlink with the real
    directory, delete `qt_app/`, and update `CLAUDE.md` and `docs/QT_*.md` (see §9).
  - *If Qt:* this whole file is moot. Delete `flutter_migration/app` and keep
    `export_models.py`.
- [ ] **Model distribution: bundle or download.** The three ONNX files total about 450 MB.
  - *Bundle* (simplest, offline-safe): bigger installers and App Store binary.
  - *Download on first run* (what the Python app does with `.pt` weights): needs the ONNX
    files in the `sharkeye-app-models` bucket and a signed-URL endpoint. See §3.2 and §8.
- [ ] **Keep writing `tracking_gifs/*.mp4`?** The Python app's Review needs these clips to play
  a run. The Flutter and Qt apps don't write them. Pick one:
  1. the C++ core writes them, so old Python installs can review new runs, or
  2. the Python app learns to play the `shark_frames/` JPEG sequence (a small change, but only
     new Python builds benefit), or
  3. neither, once the Python app is retired.

  See §2.1.
- [ ] **Bundle identifier.** The Flutter app uses `org.bosl.sharkeye`; the Qt app uses
  `edu.ucsb.bosl.sharkeye`. Choose one before any signed build, because it is baked into
  signing, App Store Connect and the per-user data folder.
- [ ] **Results location in installed builds.**
  - The frozen Python app writes `results/` beside the executable, or
    `~/Library/Application Support/SharkEye/results` (macOS) and
    `%LOCALAPPDATA%\SharkEye\results` (Windows).
  - Installed Flutter builds would use `~/Library/Application Support/org.bosl.sharkeye/results`
    and the Windows equivalent.
  - Decide whether to share the Python location so both apps see the same history (see §3.4).
- [ ] **iPad processing model.** Is foreground-only processing acceptable (screen stays on,
  switching apps pauses or cancels)? Or is background processing via iOS continued-processing
  tasks required? The second needs an entitlement and device testing (§4.4).
- [ ] **Update-check identity.** Flutter builds will stamp `version.json` with an `os` key. Should
  they reuse the Python keys (`macos_silicon`, `macos_intel`, `windows`) and so replace Python
  builds in the bucket? Or get new keys (for example `macos_flutter`) during a side-by-side
  period? This affects the Cloud Function and `update_build_in_bucket.py`.
- [ ] **iPad only, or iPhone too?** The iOS project currently targets both
  (`TARGETED_DEVICE_FAMILY = "1,2"`). The UI is laid out for tablet and desktop widths.

---

## 2. Cross-app parity [agent]

### 2.1 The Python app can't review runs made by Flutter or Qt
- **Why.** `MainWindow.show_historical_gif` only plays `tracking_gifs/<video>_<id>.mp4` (or a
  legacy `.gif`); otherwise it shows "Video not found". The C++ core writes only
  `shark_frames/<stem>_<id>/` JPEG sequences.
- **Option A — core writes the clips.** Add a per-track clip writer at the end of
  `Pipeline::Run` (`qt_app/core/pipeline.cpp`):
  - Use AVAssetWriter (H.264) on Apple, behind a small `ClipWriter` interface like
    `FrameSource`, and the Media Foundation sink writer on Windows.
  - Feed it the JPEGs already held in `AsyncClipEncoder` histories.
  - Write `tracking_gifs/<video.ext>_<id>.mp4` at 10 fps, ≤1080p, raw (no baked box).
- **Option B — Python plays the JPEG sequence.** In `show_historical_gif`, when no mp4 or gif
  exists, fall back to `shark_frames/<video.ext>_<id>/` and then `shark_frames/<stem>_<id>/`.
  Build a `_JpegFrameSequence` from the `frame_*.jpg` files; `_load_clip_frames` already
  contains that logic.
- **Done when** a run made by the Flutter app opens and plays in the PyQt6 Review screen, with
  boxes.

### 2.2 Clip-folder naming differs between the apps
- **Why.** Python writes `shark_frames/<video.ext>_<id>/` (for example
  `DJI_0033.MP4_1/`); the C++ core writes `<stem>_<id>/` (`DJI_0033_1/`). The Flutter reader
  and uploader accept both. Python's `refresh_yolo_labels_from_csv` and `_apply_overlay_boxes`
  only look for the Python form, so uploads of Flutter runs keep class 0 for relabelled tracks.
- **Fix.** Make the core write `<video.ext>_<id>` (in `pipeline.cpp`, change `video_stem` to
  `video_file` for the `shark_frames` directory name and `meta.json` `"video"`). Keep the
  Flutter reader's fallback for runs already written.
- **Done when** Python's upload of a Flutter run rewrites YOLO classes from the CSV labels.

### 2.3 Clips are written for every track; Python writes only significant ones
- **Why.** `VideoProcessingWorker` passes `significant_tracks` to `PostProcessJob`. The core
  exports `shark_frames/` for all tracks, which makes uploads larger and changes the retraining
  set.
- **Fix.** In `pipeline.cpp`'s export loop, skip tracks with `!tr.significant`. Check that
  Review still shows sub-threshold tracks: it falls back to the `frames/` still.
- **Done when** `shark_frames/` folder counts match Python on the same clip.

### 2.4 Parity sweep against Python [agent → you]
- Run 5–10 representative clips through both apps: different drones and resolutions, glare,
  multi-shark, and long 5.3K HEVC.
- Diff the CSVs: track count, labels, lengths within ±5%, confidences, and timestamps.
- An agent can write `flutter_migration/tools/parity_diff.py` (CSV vs CSV, report per clip),
  but you need to supply the corpus and run it (§10).

---

## 3. Features missing compared with the PyQt6 app [agent]

### 3.1 Log files
- **Why.** Python writes rotating logs to `results/logs/sharkeye_<date>_<pid>.log`
  (`src/log_config.py`), which matters for support. Flutter prints to the console only.
- **Fix.**
  - Add `lib/core/logging.dart` that tees `debugPrint` and native `onLog` lines to
    `<results>/logs/sharkeye_<MMddyyyy_HHmmss>_<pid>.log`.
  - Rotate at about 5 MB and keep about 10 files.
  - Route `[sharkeye]`, `[upload]`, `[settings]` and `[native]` lines through it.
- **Done when** a run leaves a readable log beside the results.

### 3.2 First-run model download
- **Depends on:** §1 model decision, and the ONNX files existing in the bucket (§8.2).
- **Fix.** Mirror `model_weights/download_models_from_gcs.py`'s signed-URL fallback:
  - On startup, if `Paths.modelsPresent` is false, show a download dialog with progress.
  - Fetch the three `.onnx` files into `<app data>/models` (iPad: `Documents/models`) via
    temp-file-then-rename, and verify size or hash.
  - Then call `Engine.load()`.
- **Done when** a clean install with no models gets to "Process Videos" without manual copying.

### 3.3 Training-frames zip
- **Why.** `PostProcessJob` also calls `export_training_frames_locally`, which writes
  `<results>/<video_stem>_training_frames.zip` (images plus YOLO labels with `track<id>_frame<n>`
  names) at the results root.
- **Fix.** Confirm whether anyone uses these zips. If so, port the function to Dart and run it
  on a background isolate after each video, from `ProcessingController._onCompleted`.
- **Done when** the zip appears and matches Python's layout, or the item is dropped with a
  note here.

### 3.4 Results location for installed builds
- **Depends on:** §1.
- **Fix.** In `lib/core/paths.dart` `resultsDir`, when not in the dev tree, use the agreed
  location. Today that is `<app support>/results`; Python uses `~/Library/Application
  Support/SharkEye/results` on macOS and `%LOCALAPPDATA%\SharkEye\results` on Windows.
- **Done when** an installed Flutter build and an installed Python build list the same past
  experiments.

### 3.5 Headless batch mode
- **Why.** `sharkeye_app.py --input_dir X --output_dir Y` runs `mass_prediction` with no GUI.
  The Qt `sharkeye_cli` covers this today; if `qt_app/` is deleted (§1) the capability goes
  with it.
- **Fix.** Keep a standalone CLI built from the core (move `qt_app/cli/main.cpp` with the core),
  or add a Flutter-free Dart CLI over FFI. The first is less work.
- **Done when** a documented command processes a folder of videos into `results/`-style output.

### 3.6 Tutorial fallback sample results
- **Why.** When the guided tour's run finds no detections, both apps copy
  `sample_data/sample_results/` into the run folder so the review steps have something to
  show. That folder doesn't exist in the repo or bucket (`sample_data/` holds only
  `example_footage.mp4`).
- **Fix.** Generate it from a known-good run of `example_footage.mp4` (any app), commit or
  bundle it alongside the video, and bundle both into release builds (§5).
- **Done when** the tour completes on a machine where detection is forced to find nothing.

### 3.7 Baked label in `bounding_boxes/`
- **Why.** Python bakes "ID / conf / length" text into `bounding_boxes/*.jpg`. The core draws
  only the box (no font rasteriser).
- **Fix.** Add a tiny bitmap font (stb_easy_font or an embedded 8×8 font) to
  `qt_app/core/image_util.cpp`, and draw the label in `pipeline.cpp`.
- **Note.** Upload excludes `bounding_boxes/`, so this only matters to people browsing the folder.

### 3.8 Cancel latency
- **Why.** Cancelling during segmentation waits for the current track's SAM encoder: about 6 s
  on a Mac and 18 s on the simulator. The Python app terminates the thread after 1 s.
- **Fix.** Check `cancelled_` between SAM preprocess, encoder and decoder. Optionally set an
  ORT `RunOptions` terminate flag from `Pipeline::Cancel()`.
- **Done when** cancel returns to Home within about 1 s at any stage.

### 3.9 Smaller behaviour differences to review
- **Video picker filter.** Python accepts `.avi`; the Flutter picker lists
  `mp4/avi/mov/m4v`. AVFoundation can't decode most AVI. Either drop `.avi` from the filter
  or show a clear "unsupported format" error from `probeVideos`.
- **Confirm-mode labels.** Python's `toggle_banner_buttons` hides Home while confirming only if
  there are tracks; Flutter matches this. Re-check after any Review change.
- **Accessibility settings.** In Python, box thickness, text thickness and text scale only
  affect the baked labels (§3.7) and the preview. Once §3.7 lands, drive the baked label from
  these settings.

---

## 4. iPad [agent unless marked]

### 4.1 Project configuration
- **Device family.** Set `TARGETED_DEVICE_FAMILY = 2` (iPad only) in
  `ios/Runner.xcodeproj/project.pbxproj`, if §1 says iPad only.
- **Display name.** Set `CFBundleDisplayName` to `SharkEye` (currently `Sharkeye`) and
  `CFBundleName` in `ios/Runner/Info.plist`.
- **Document types.** Add a `CFBundleDocumentTypes` / `UTImportedTypeDeclarations` entry for
  `public.mpeg-4` and `com.apple.quicktime-movie`, so "Open in SharkEye" works from Files.
- **App icon** — see §6.1.

### 4.2 Models on device
- Until §3.2 lands, document copying the models into **On My iPad › Sharkeye › models** (done
  in `README.md`).
- After §3.2, the iPad downloads into `Documents/models`. Exclude it from iCloud backup by
  setting `NSURLIsExcludedFromBackupKey` on the folder, so 450 MB isn't backed up.

### 4.3 Large video imports
- **Why.** `FilePicker.pickFiles` copies each picked file into the app's temp folder. A 5.3K
  drone clip can be several GB, so that costs time and disk.
- **Fix.**
  - Show a progress indicator during import (`onFileLoading`).
  - Call `FilePicker.clearTemporaryFiles()` after a batch finishes or is cancelled.
  - Consider opening files in place via security-scoped bookmarks to avoid the copy.
- **Done when** a 2 GB clip can be imported and processed without filling storage with leftovers.

### 4.4 Background and long runs
- **Code exists.** `sharkeye_native/darwin/Classes/ProcessingKeepAlive.swift` disables the idle
  timer and requests an iOS continued-processing task.
- **To do:**
  - Add the `BGTaskSchedulerPermittedIdentifiers` value (already in `Info.plist`:
    `org.bosl.sharkeye.process.*`).
  - Add any required entitlements, plus the background GPU entitlement if wanted.
  - Handle expiry: today it cancels the run and deletes the folder; decide whether to keep
    partial results instead.
- **[you]** Test on a device: start a long batch, switch apps, lock the screen, and confirm
  the outcome matches §1.

### 4.5 Memory [agent → you]
- **Done:** the pipeline fits on a 4 GB A12X iPad, peaking at 1,689 MB on a 54 s, 10-track 5.5K
  stress clip against a limit of about 3 GB. See `docs/MEMORY_PROFILE.md` § Native pipeline.
- Dispose `ui.Image`s and codecs in `frame_player.dart` and `frame_line_editor.dart`, and decode
  masks and stills at display size. Measure Review on the device.
- **[you]** Run real 5.3K footage and a multi-video batch on the iPad and watch the `[mem]` lines.
- Add the `com.apple.developer.kernel.increased-memory-limit` entitlement only for extra margin
  on larger iPads. It can't add much on a 4 GB one.

### 4.6 Storage
- `shark_frames/` at ≤1080p is the largest output. Add a Settings toggle ("Save training
  frames"), default off on iPad. Wire it to `ProcessRequest.exportSharkFrames`, which already
  exists, and fall back to the `frames/` still in Review.

### 4.7 Touch pass [agent → you]
- Hit targets ≥ 44 pt on Review:
  - the trash icons (currently 28 px),
  - the edit-frame button,
  - the mask switch,
  - the label combos.
- Tooltips are long-press only on iPad. Make sure nothing essential is tooltip-only (for
  example the speed button's meaning).
- Frame line editor: confirm one-finger draw, two-finger pan and zoom, and the R shortcut with a
  hardware keyboard.
- **[you]** Use it with a finger and an Apple Pencil on a device.

### 4.8 Dev hooks on iOS
- Environment variables don't reach iOS apps; only `--dart-define` works (documented). An
  optional improvement is to also read hooks from a `Documents/devhooks.json` file, so
  simulator tests don't need a rebuild per hook.

### 4.9 Cleanup caches
- `<app support>/clip_cache/` (legacy mp4 decode cache, `lib/ui/review_page.dart`) is never
  pruned. Delete entries for experiments that no longer exist, and cap the total size.

---

## 5. macOS release [agent unless marked]

- [ ] **Bundle resources.** A `Run Script` build phase, or a post-build step in a release
  script, should copy these into `SharkEye.app/Contents/Resources/`:
  - `models/*.onnx` (if §1 says bundle),
  - `sample_data/example_footage.mp4`, and `sample_results/` (§3.6),
  - `version.json`.

  `Paths` already looks in `Resources/models` and `Resources/sample_data`.
- [ ] **Stamp `version.json`** at build time with `{os, commit, committed_at}`, as
  `SharkEye.spec` / `build_logging.get_build_info` do. Write a `tools/stamp_version.sh` that
  the release build and CI call.
- [ ] **Release build.** Run `flutter build macos --release` and smoke-test it outside the repo
  (copy the .app to `/Applications`). Check models, results location (§3.4), help docs
  seeding, and the update check.
- [ ] **Universal binary.** Confirm the release binary is `arm64 x86_64`
  (`lipo -info .../SharkEye`), or decide Apple-silicon-only. Flutter is moving to arm64-only
  release builds.
- [ ] **[you]** Sign with a Developer ID Application certificate, then notarize and staple:
  `xcrun notarytool submit … --wait` and `xcrun stapler staple`. The app is unsandboxed, so it
  can't go on the Mac App Store; distribution is a direct download.
- [ ] **Menu bar.** `app/macos/Runner/Base.lproj/MainMenu.xib` still has the `APP_NAME`
  placeholders from `flutter create` (6 occurrences). Check in a release build that the menu
  bar shows "SharkEye" (About, Hide, Quit items). If not, replace the placeholders.

---

## 6. All platforms [agent]

### 6.1 App icon and names
- Every platform still has the default Flutter icon from `flutter create`. Generate icons from
  `assets/images/shark_detected_icon.png` for macOS (`AppIcon.appiconset`), iOS
  (`AppIcon.appiconset`) and Windows (`windows/runner/resources/app_icon.ico`).
  `flutter_launcher_icons` can do all three.
- Windows window title is `L"sharkeye"` and the default size is 1280×720
  (`windows/runner/main.cpp`). Change it to "SharkEye" with a 900 px minimum width, matching
  `MainWindow.setMinimumWidth(900)`.

### 6.2 Swift Package Manager
- Every build warns that `sharkeye_native` doesn't support SwiftPM, and that this will become an
  error in a future Flutter version.
- The plugin mixes Swift, ObjC++ and C++ in one CocoaPods pod. SwiftPM needs separate targets:
  1. a C++ target for the core,
  2. an ObjC++ target for `SKEngine`,
  3. a Swift target for the plugin.

  ONNX Runtime also needs a binary target: the `onnxruntime-c` pod's xcframework, or an
  official SwiftPM package if one exists.
- **Done when** `enable-swift-package-manager: false` can be removed from `pubspec.yaml` and
  iOS and macOS still build.

### 6.3 Dependency hygiene
- `pigeon` is pinned to `^22.0.0`; newer majors exist. Upgrade, regenerate, and rebuild all
  three platforms.
- `file_picker` was moved to `^13.1.0` and the call sites were ported. The iOS Photos-library
  options (`DarwinOptions`) are unused; fine unless a Photos picker is wanted.
- Run `flutter pub outdated` and review the major upgrades.

### 6.4 Tests
Today `test/core_test.dart` has 12 unit tests over CSV, results store, settings, length math,
help parsing and YOLO relabelling. To add:

- **Widget tests.**
  - Home validation messages (no location, no altitude, wrong resolution).
  - Review edit flow: label change, then Save, then CSV updated; delete, then Save, then row
    gone; Cancel Changes discards.
  - Settings pages' validation messages, matching the Python strings.
  - Frame line editor: px to ft conversion and Confirm writing `manual_length_*`.
- **Integration test** (`integration_test/`) on macOS: launch with `SHARKEYE_AUTORUN` on the
  sample clip, wait for completion, and assert the CSV row (track count 1, length within 5% of
  9.6 ft).
- **Core tests (C++).** Tracker fixtures captured from `tracking.py` (same detections in, same
  tracks out). These live with the core.

### 6.5 CI [agent → you]
Write GitHub Actions workflows under `.github/workflows/`:

- `flutter-macos.yml`: `flutter test`, `flutter build macos --release`, the integration test on
  the sample clip (models from a cache or bucket), and sign plus notarize on tags.
- `flutter-ios.yml`: `flutter build ios --simulator` on PRs, and an archive plus TestFlight
  upload on tags.
- `flutter-windows.yml`: install the DirectML ONNX Runtime, `flutter build windows --release`,
  `flutter test`, and package.
- Extend `update_build_in_bucket.py` for the new artifact names.
- **[you]** Add secrets: Apple signing identity and notarization API key, App Store Connect
  key, Windows signing certificate, and GCS service account.

---

## 7. Windows [agent → you; needs a Windows machine]

None of this has been compiled. Expect a first-build fix cycle.

- [ ] **Plugin registration is missing.** `pubspec.yaml` declares
  `pluginClass: SharkeyeNativePluginCApi`, but `sharkeye_native/windows/` has no
  `include/sharkeye_native/sharkeye_native_plugin_c_api.h` and no
  `sharkeye_native_plugin_c_api.cpp`. Add both: the standard `flutter create --template=plugin`
  shape, with `SharkeyeNativePluginCApiRegisterWithRegistrar` calling
  `SharkeyeNativePlugin::RegisterWithRegistrar`.
- [ ] **CMake.** `sharkeye_native/windows/CMakeLists.txt` expects `ONNXRUNTIME_DIR`:
  - Pass it in, or fetch the `Microsoft.ML.OnnxRuntime.DirectML` NuGet package in CMake.
  - Ship `onnxruntime.dll` and `DirectML.dll` through `sharkeye_native_bundled_libraries`.
  - The plugin target already exports `windows/include` as its interface include dir; that is
    where the missing C-API header above goes. stb is reached through the core dir, so no
    extra include path is needed.
- [ ] **Symlink.** `sharkeye_native/core` is a symlink. Clone with `git config core.symlinks
  true` (needs Developer Mode or admin), or resolve §1 and replace the symlink with the real
  directory.
- [ ] **First compile of the core's Windows pieces.**
  - `qt_app/core/platform/windows/mf_frame_source.cpp`: Media Foundation source reader, D3D11
    device manager, NV12 → BGRA, keyframe seeking.
  - DirectML execution provider selection in `models.cpp`; log the chosen EP at startup.
- [ ] **Plugin pieces never run.**
  - `PushPreview` (CPU pixel-buffer texture).
  - `RunOnPlatformThread` message pump.
  - `ExtractClipFrames`.
  - `LoadPreferences` / `SetPreference` (registry `HKCU\Software\BOSL\SharkEye_App`).

  Check that the Python app on Windows reads the same keys. Qt's native Windows format stores
  strings as `REG_SZ`, which is what the plugin writes.
- [ ] **HEVC.** Many PCs need Microsoft's "HEVC Video Extensions" for 5.3K drone footage. If
  that's unacceptable, add an FFmpeg-based `FrameSource` (libavcodec + d3d11va +
  `skip_frame=NONKEY`) behind the same interface.
- [ ] **Packaging.** Choose Inno Setup or MSIX, sign with the code-signing certificate, and
  include the models (or download), sample data and `version.json`. Update the
  `compile-app-windows*.yaml` workflows.
- [ ] **[you]** Provide a Windows 10/11 x64 machine (or VM with a DirectX 12 GPU) with Visual
  Studio 2022 (Desktop C++), Flutter, and Git with symlinks enabled. Then run the §10
  checklist on it.

---

## 8. Cloud and server-side [you, with agent help]

- [ ] **8.1 Verify the upload path end to end.** From Settings → Cloud Features, upload one
  experiment. Confirm it arrives intact in the bucket or Cloud Function logs: CSV, frames,
  masks, `shark_frames/` with relabelled YOLO classes, images ≤1080p. The zip is built in
  Dart (`lib/core/uploader.dart`) and hasn't hit the real endpoint yet.
- [ ] **8.2 ONNX models in the bucket.**
  1. Run `flutter_migration/export_models.py` from the release weights.
  2. Upload the three `.onnx` files to `sharkeye-app-models`.
  3. Extend the signed-URL API to serve them (needed by §3.2).
  4. Record the export command and versions here.
- [ ] **8.3 Update check.** Per the §1 decision, register the Flutter build's `os` keys with
  the `sign-up` Cloud Function so `?request=check_version` and `?user_os=` work for them.
- [ ] **8.4 Feedback endpoint.** Submit one Report a Problem from the Flutter app and confirm
  it arrives with `commit_hash` and `help_docs_version`.
- [ ] **8.5 Help docs sync.** Confirm `?request=check_docs` returns signed URLs the app can
  fetch. The macOS and iPad runs pulled `doc_version` 6, so this appears to work; confirm
  after the next docs publish (`utility.post_help_docs`).

---

## 9. Repository cleanup [agent, after §1]

- [ ] **Commit the work.** `flutter_migration/`, `qt_app/`, `docs/QT_DEPLOYMENT.md`,
  `docs/QT_MIGRATION_PLAN.md`, `.gitignore` and `CLAUDE.md` are all uncommitted. Commit on a
  branch, not `main`; the current branch is `memory-optimizations`, which is unrelated. Never
  commit `flutter_migration/models/`, `build/`, `Pods/` or `.dart_tool/` (already in
  `.gitignore`).
- [ ] **Resolve the duplicate core** per §1. If Flutter wins:
  - move `qt_app/core`, `qt_app/third_party`, `qt_app/cmake/FindOnnxRuntime.cmake` and the CLI
    into `flutter_migration/`,
  - fix `darwin/Classes/core/*` forwarders and `windows/CMakeLists.txt`,
  - delete `qt_app/`.
- [ ] **Docs.** Fold `docs/QT_MIGRATION_PLAN.md` and `docs/QT_DEPLOYMENT.md` into a
  Flutter-specific plan and deployment guide, or delete them. Update `CLAUDE.md`, which still
  describes both rewrites.
- [ ] **Retire the Python app** (last). Once all three Flutter builds ship from CI and pass
  §10:
  - remove `SharkEye.spec` and the PyInstaller workflows,
  - keep `src/` only if the headless Python path is still wanted.

---

## 10. Manual test checklist [you]

Run on each platform: macOS release build, iPad device, Windows. Tick per platform.

| Area | Test | macOS | iPad | Windows |
|---|---|---|---|---|
| Launch | First launch shows Welcome; Skip Tutorial marks it done; second launch goes straight to Home | ☐ | ☐ | ☐ |
| Tour | Get Started → complete all 21 steps on the sample clip; Back/Next/Skip work; Tutorial Complete dialog | ☐ | ☐ | ☐ |
| Home | Select several videos; remove one; Remove All; 🔎/✅ status during a batch | ☐ | ☐ | ☐ |
| Home | Validation: empty location, empty altitude, wrong-resolution video, unreadable file | ☐ | ☐ | ☐ |
| Home | "➕ Add New Drone…" from the dropdown adds and selects the drone | ☐ | ☐ | ☐ |
| Processing | Live preview with green boxes; progress; timer; Running Inference → Segmentation | ☐ | ☐ | ☐ |
| Processing | Cancel → confirm → run folder deleted, back to Home | ☐ | ☐ | ☐ |
| Processing | Multi-video batch of 3+ clips | ☐ | ☐ | ☐ |
| Processing | Long 5.3K clip; watch memory (Activity Monitor / Instruments / Task Manager) | ☐ | ☐ | ☐ |
| Review | Confirm Detections flow; Home hidden until confirmed | ☐ | ☐ | ☐ |
| Review | Play/pause, speed cycle, scrubber; Space ←/→ J/K (hardware keyboard on iPad) | ☐ | ☐ | ☐ |
| Review | Mask toggle jumps to the length frame; edit-frame draws a line; Confirm saves ft and px to CSV | ☐ | ☐ | ☐ |
| Review | Edit Tracks → relabel + delete → Save → CSV updated; Cancel Changes discards | ☐ | ☐ | ☐ |
| Review | Unsaved changes → Home prompts Save/Discard/Cancel | ☐ | ☐ | ☐ |
| Review | Experiment note edit and clear | ☐ | ☐ | ☐ |
| Review | Low-confidence warning on a < 0.65 track | ☐ | ☐ | ☐ |
| Settings | Every page: save, reset, validation messages | ☐ | ☐ | ☐ |
| Settings | Past Experiments: export combined CSV (sharks only), delete | ☐ | ☐ | ☐ |
| Settings | Changes visible in the Python app on the same machine (macOS/Windows) | ☐ | n/a | ☐ |
| Cloud | Manual upload; auto-upload after Save (confirm dialog when enabling) | ☐ | ☐ | ☐ |
| Help | Pages, search, images, Replay Tutorial; works offline on first launch | ☐ | ☐ | ☐ |
| Report | Submit feedback; name and email remembered | ☐ | ☐ | ☐ |
| Updates | Stamped older build shows Update Available; "Don't check again" sticks | ☐ | n/a | ☐ |
| Cross-app | Python run opens in Flutter Review; Flutter run opens in Python Review (after §2.1) | ☐ | n/a | ☐ |
| Parity | §2.4 corpus: track counts and lengths agree with Python | ☐ | ☐ | ☐ |

---

## Done in the current pass (for reference)

- **Native plugin.** Rebuilt over the shared core. It has preview-frame detections, legacy-clip
  extraction (AVAssetReader for mp4v), probing, and QSettings-compatible preferences on Apple.
  Windows has the same, uncompiled.
- **Screens.** Every PyQt6 screen and dialog is built in Flutter (see `README.md`). The macOS
  and iPad-simulator runs are verified end to end.
- **Shared settings.** The app uses the `com.bosl.SharkEye_App` store, shared with the Python
  and Qt apps on macOS.
- **Python-style runs.** Review reads `<video.ext>_<id>` folders, `tracking_gifs/*.mp4` and
  `boxes.json`.
- **Fixes.** The iPad safe area, the bundled help-docs seeding (now via `AssetManifest`) and the
  file_picker 13 port.
- **Tests.** 12 unit tests in `app/test/core_test.dart`.
