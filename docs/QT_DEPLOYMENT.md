# SharkEye Qt: building, testing and deploying

Companion to `docs/QT_MIGRATION_PLAN.md` and `qt_app/README.md`. Everything below is for the
native app in `qt_app/`.

## 1. What to test now (macOS)

Prerequisites once per machine:

```bash
brew install cmake ninja qt
python -m venv ocean && source ocean/bin/activate && pip install -r requirements.txt
python model_weights/download_models_from_gcs.py        # .pt / .pth weights
ocean/bin/python flutter_migration/export_models.py     # -> flutter_migration/models/*.onnx
```

Build and launch:

```bash
cd qt_app
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/homebrew/opt/qt
cmake --build build
open build/SharkEye.app
```

Manual test checklist (mirror what you do in the PyQt6 app):

1. **First launch**: the welcome dialog offers the guided tour. Run it end to end: it loads
   `sample_data/example_footage.mp4`, processes it, and walks through Review. Verify every
   highlighted control is the right one and that "click" steps only advance when you click it.
2. **Home**: add two or more of your own clips, pick the drone, altitude and location, Process.
   Try a clip whose resolution is not configured for the drone and confirm the
   "Resolution Mismatch" message. Cancel a run and confirm the results folder is deleted.
3. **Processing dialog**: live preview updates, progress spans all videos, elapsed timer runs,
   status reads "Running Inference" then "Finalizing: segmenting track i/N".
4. **Review (confirm mode)**: clip plays without flicker, box/confidence overlay follows the
   shark, mask toggle shows the SAM overlay, Edit Frame lets you draw a line and saves a
   manual length, label combo changes, Confirm Detections writes the CSV.
5. **History**: Review Previous Experiments lists runs newest first with the same display
   names as the Python app; Edit Tracks → change label / delete → Save Changes persists.
   Open the same run in the PyQt6 app and confirm it reads the edits.
6. **Settings**: every page saves; add a drone and a resolution; export a combined CSV;
   delete an experiment; upload one experiment to the cloud (check the Cloud Function logs).
7. **Parity**: run the same clip through both apps and compare `detection_results/*.csv`:
   track count, detections per track, confidences and lengths (expect lengths within ~1%,
   confidences within ~0.01: ORT/CoreML vs torch/MPS round differently).

Headless hooks for automated checks (also used by CI later):

```bash
SHARKEYE_AUTORUN=<video> SHARKEYE_SCREENSHOT=out.png,25000 ./build/SharkEye.app/Contents/MacOS/SharkEye
SHARKEYE_START_PAGE=review|settings|tour|tour<N> SHARKEYE_SCREENSHOT=out.png ./build/SharkEye.app/Contents/MacOS/SharkEye
./build/sharkeye_cli <video> <out_dir> flutter_migration/models [hfov_deg] [altitude_m]
```

## 2. macOS distribution

1. **Universal binary**: configure with `-DCMAKE_OSX_ARCHITECTURES="arm64;x86_64"`. The
   CocoaPods ONNX Runtime xcframework's macOS slice is already universal.
2. **Bundle Qt**: `macdeployqt build/SharkEye.app -qmldir=qt_app/qml` copies the Qt
   frameworks and QML modules into the bundle.
3. **Bundle models and sample clip**: copy `yolo.onnx`, `sam_vit_b_*.onnx` into
   `SharkEye.app/Contents/Resources/models/` and `sample_data/example_footage.mp4` into
   `Contents/Resources/sample_data/` (the app looks there first). The models add ~450 MB; the
   Python app downloads weights at first run instead, and the same approach (signed GCS
   URL → `<app data>/models`) is the Phase 6 item "model download".
4. **Sign and notarize** with the lab's Developer ID certificate:
   ```bash
   codesign --deep --force --options runtime --sign "Developer ID Application: ..." build/SharkEye.app
   ditto -c -k --keepParent build/SharkEye.app SharkEye_macOS.zip
   xcrun notarytool submit SharkEye_macOS.zip --keychain-profile bosl --wait
   xcrun stapler staple build/SharkEye.app
   ```
5. Upload the zip with `update_build_in_bucket.py` (adapt the artifact name) or attach it to a
   GitHub release, matching how the PyInstaller builds ship today.

## 3. Windows distribution

Not yet built. Steps, in order:

1. On a Windows 10/11 x64 machine install Visual Studio 2022 (C++), CMake, Qt 6.8+ (MSVC
   kit, via the Qt online installer or `aqtinstall`), and the ONNX Runtime **DirectML**
   release (`Microsoft.ML.OnnxRuntime.DirectML` NuGet; extract `onnxruntime.dll`,
   `DirectML.dll`, headers and `onnxruntime.lib` into one folder).
2. Build the parity CLI first (`-DSHARKEYE_BUILD_APP=OFF`) and run it on HEVC and H.264 clips.
   This is the first time `core/platform/windows/mf_frame_source.cpp` compiles; expect to
   fix Media Foundation details. HEVC needs the "HEVC Video Extensions" from the Microsoft
   Store on many machines; if that is unacceptable, swap in an FFmpeg-based FrameSource.
3. Diff the CLI's CSV against macOS/Python on the same clips.
4. Build the app, run `windeployqt --qmldir qt_app\qml build\Release\SharkEye.exe`, copy the
   ORT DLLs (the CMake post-build step does this), models and sample clip beside the exe.
5. Package with Inno Setup or MSIX; sign with the lab's code-signing certificate.

## 4. iPadOS distribution

Not yet built. Steps:

1. Install Qt for iOS (online installer, same version as desktop) and Xcode. Decide the
   license route first (see the plan: LGPL + published build instructions, or commercial).
2. Configure: `cmake -S qt_app -B build-ios -G Xcode -DCMAKE_SYSTEM_NAME=iOS
   -DCMAKE_OSX_DEPLOYMENT_TARGET=17.0 -DCMAKE_PREFIX_PATH=~/Qt/<ver>/ios -DSHARKEYE_BUILD_CLI=OFF`.
   The ONNX Runtime `ios-arm64` slice is picked automatically from the vendored xcframework.
3. In Xcode set the team, bundle id (`edu.ucsb.bosl.sharkeye`) and add
   `platform/ios/Info.plist` keys as needed (document types for video, file sharing is
   already on). Add a launch screen.
4. Phase 5 work before TestFlight: document-picker import (`QFileDialog` maps to
   `UIDocumentPickerViewController` but copy the file into the sandbox before decoding),
   idle-timer disable during processing (`UIApplication.shared.isIdleTimerDisabled`), the
   increased-memory entitlement, thermal testing on real 5.3K footage, `shark_frames/`
   export off by default (storage), and touch sizing of the Review controls.
5. Archive in Xcode → TestFlight → App Store or ad hoc distribution to the lab's iPads.

## 5. CI

Add per-platform jobs beside the existing `.github/workflows/*`:

- `macos-latest`: `brew install qt ninja`, build, run the CLI on `sample_data/`, upload the
  notarized zip.
- `windows-latest`: `aqtinstall` for Qt, download the DirectML ORT, build, run the CLI.
- iOS: `xcodebuild` archive on a macOS runner with Qt for iOS from `aqtinstall`; TestFlight
  upload via `xcrun altool`/`notarytool` with App Store Connect API keys.

Models are not committed; CI pulls them from the `sharkeye-app-models` bucket the same way
`download_models_from_gcs.py` does, then exports ONNX once and caches the result.
