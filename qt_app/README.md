# SharkEye (Qt)

Native rewrite of the PyQt6 app: a Qt Quick UI over the shared C++ pipeline
(`core/`: keyframe sampler, tracker, ONNX Runtime YOLO + SAM, exporters). One code base for
macOS, Windows and iPadOS. See `../docs/QT_MIGRATION_PLAN.md` for the plan and gates.

## Build (macOS, dev)

```bash
brew install cmake ninja qt                        # Qt 6.5+ (6.12 tested)
cd qt_app
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
open build/SharkEye.app                            # or ./build/sharkeye_cli <video> <out> <models>
```

ONNX Runtime is picked up from the CocoaPods xcframework already under
`../flutter_migration/app/ios/Pods/` (CoreML execution provider included). Pass
`-DONNXRUNTIME_DIR=...` to use another build (see `cmake/FindOnnxRuntime.cmake`).

Models: `yolo.onnx`, `sam_vit_b_encoder.onnx`, `sam_vit_b_decoder.onnx`, produced by
`../flutter_migration/export_models.py` from the `.pt`/`.pth` weights. The app looks in
`$SHARKEYE_MODELS_DIR`, then the bundle's `Resources/models`, then
`../flutter_migration/models`.

### Windows

Install Qt 6 (MSVC) and the DirectML ONNX Runtime release
(`Microsoft.ML.OnnxRuntime.DirectML` NuGet, or `onnxruntime-win-x64-*` + `DirectML.dll`):

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -DONNXRUNTIME_DIR=C:\onnxruntime -DCMAKE_PREFIX_PATH=C:\Qt\6.8.0\msvc2022_64
cmake --build build --config Release
```

### iPadOS

Needs Qt for iOS (online installer) and the `ios-arm64` xcframework slice:

```bash
cmake -S . -B build-ios -G Xcode -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_PREFIX_PATH=~$HOME/Qt/6.12.0/ios_device \
      -DSHARKEYE_BUILD_CLI=OFF
open build-ios/SharkEyeQt.xcodeproj
```

`platform/ios/Info.plist` (document types, file sharing, idle timer) is still to be written —
see the plan's Phase 5.

## Layout

```
core/        shared C++ pipeline (no Qt). platform/{apple,windows}/ hold the decoders.
cli/         parity CLI: same results/<run>/ layout as the GUI, for diffing against Python.
app/         Qt C++: Engine (models), ProcessingController (queue + worker), ResultsStore
             (CSV/notes/edits), Uploader (zip + POST), AppSettings (QSettings facade).
qml/         Qt Quick UI: Main, Banner, HomePage, ProcessingDialog, ReviewPage,
             FramePlayer, FrameLineEditor, SettingsDialog, dialogs.
third_party/ miniz (zip).
```

## Status and gaps vs. the PyQt6 app

Implemented: Home, processing dialog with live preview, Review (clip playback via a C++
`ClipPlayer` with pre-decoded frames, box/confidence overlay, mask toggle, label edits,
deletes, notes, history), frame line editor, all Settings pages, cloud upload, the guided
tour (same steps as `tutorial.py`), help, report-a-problem.

Not implemented yet: update check on startup, first-run model download, the synced help docs
window (`help_docs_window.py`; a condensed page is shown instead), `tracking_gifs/*.mp4`
output, baked text labels in `bounding_boxes/`, Windows and iPad builds. See
`../docs/QT_DEPLOYMENT.md` for the per-platform build/test/deploy steps.

## Output parity

The run folder matches the Python app (`results/<MMDDYYYY_HHMMSS>/`): `frames/`,
`bounding_boxes/`, `masks/`, `detection_results/<video>.csv` (same 19 columns),
`shark_frames/<video>_<id>/frame_NNNN.{jpg,txt}` + `meta.json` + `classes.txt`,
`experiment_note.txt`. Differences:

- `tracking_gifs/*.mp4` are not written. The Review player (in both apps) plays the
  `shark_frames/` JPEG sequence, which the Python app already prefers.
- `bounding_boxes/` images have the box but not the baked-in text label (no font
  rasteriser in the core; the Review overlay draws confidence/length live instead).
- `false_positives/` is not created (never populated by the Python app either).
- SAM runs on CPU (ORT's CoreML partitioning of ViT-B is slower than CPU; see models.cpp).
