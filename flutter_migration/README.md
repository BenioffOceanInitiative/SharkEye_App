# SharkEye — Flutter app

One Dart/Flutter UI for **macOS**, **iPadOS** and **Windows** over the native C++ pipeline
(`qt_app/core`: keyframe sampler, tracker, ONNX Runtime YOLO + SAM, exporters). It mirrors the
PyQt6 app screen for screen and writes the same `results/<MMDDYYYY_HHMMSS>/` layout and
19-column CSV, so the Python, Qt and Flutter apps can review each other's runs.

What it covers, matching `src/sharkeye_app.py`:

- **Home**: video queue with per-video 🔎/✅ status, drone dropdown with "➕ Add New Drone…",
  altitude, flight location, resolution validation against the drone's FOV profiles, and
  start-while-models-load ("Loading model…").
- **Processing Preview**: live frame (a zero-copy Flutter `Texture`) with the green
  "Shark: 0.87" boxes, progress, status, timer, confirm-to-cancel (deletes the run), and the
  "Processing Complete" popup.
- **Review**: confirm mode for a fresh run and history mode with the experiment dropdown and
  note editor. It has clip playback with live box/confidence overlay, the mask toggle (seeks to
  the length frame), play/pause/speed/scrubber, Space ←/→ J/K shortcuts, and the low-confidence
  warning. Label combos, Edit Tracks / Save Changes / Cancel Changes, queued deletes, Confirm
  Detections, the unsaved-changes prompt on Home, and auto-upload after saving are included.
- **Frame line editor** in place of the player: zoom/pan/pinch, tap/click to add polyline
  points, drag to move (with a magnifier), tap a point to delete, Undo/Clear, live feet HUD from the drone FOV + altitude, and Confirm/Cancel writing
  `manual_length_px/ft` and `Length (ft)`.
- **Settings**, all seven pages: Drone Settings (tree, Edit/Delete Resolution, Add/Delete
  Drone), Past Experiments (export combined CSV, sharks only, delete), Confidence Threshold,
  Detection Labels, Cloud Features (manual upload, auto-upload confirm, update-check toggle),
  Accessibility (color, thickness, scale, live preview), and Playback Settings.
- **Cloud**: experiment zip with ≤1080p images and YOLO labels relabelled from the CSV, POSTed
  to the upload Cloud Function. Also the startup update check and download prompt, help-docs
  sync, and Report a Problem (JSON feedback).
- **Help** window over `docs/USER_GUIDE_VISUAL.md`, with a page tree, search, images, and
  Replay Tutorial.
- **Tutorial**: the Welcome dialog, the 21-step guided tour (spotlight, click-gated steps,
  sample video, sample-results seeding when it finds nothing), and Tutorial Complete.
- **Settings shared with the Python and Qt apps**: the app reads and writes
  `QSettings("BOSL", "SharkEye_App")` with the same keys and string encodings. On macOS that is
  the `com.bosl.SharkEye_App` preferences domain; on Windows it is
  `HKCU\Software\BOSL\SharkEye_App`.
- **Legacy runs**: Python-style `shark_frames/<video.ext>_<id>/` folders are read, and
  `tracking_gifs/*.mp4` clips are decoded once into a cache, with the `boxes.json` overlay.
  Legacy `.gif` clips also play.

## Layout

```
flutter_migration/
├── app/                       Flutter application
│   ├── lib/main.dart          window shell: banner, Home/Review stack, startup tasks, dev hooks
│   ├── lib/core/              settings (QSettings store), paths, CSV, results store,
│   │                          processing queue, uploader, cloud tasks, engine
│   ├── lib/ui/                one file per screen/dialog
│   └── test/core_test.dart    unit tests for the Dart core
├── sharkeye_native/           Flutter plugin
│   ├── pigeons/sharkeye_api.dart   Dart <-> native schema
│   ├── core -> ../../qt_app/core   symlink: the ONE pipeline shared with the Qt app
│   ├── darwin/Classes/        SharkeyeNativePlugin.swift, SKEngine.{h,mm}, core/ forwarders
│   └── windows/               plugin + CMake (written, not yet compiled)
├── models/                    yolo.onnx, sam_vit_b_{encoder,decoder}.onnx (gitignored)
└── export_models.py           produces the ONNX files from the .pt/.pth weights
```

## Build and run (macOS)

```bash
cd flutter_migration/app
flutter pub get
flutter run -d macos          # or: flutter build macos --debug
flutter test                  # Dart core unit tests
```

You need Flutter 3.24+, Xcode and CocoaPods. The plugin mixes Swift, ObjC++ and C++, so Swift
Package Manager is disabled in `pubspec.yaml`. ONNX Runtime comes from the `onnxruntime-c` pod
(CoreML execution provider). On Windows, clone with `core.symlinks=true` so the `core` link
resolves.

The app looks for the models in this order:

1. `$SHARKEYE_MODELS_DIR`
2. the bundle's `Resources/models`
3. `<repo>/flutter_migration/models`
4. `<app data>/models`

Results go to `<repo>/results/` when the app runs from the repo, and to the per-user app data
folder otherwise. On iPad that is the app's Documents folder, which the Files app shows.

After editing `pigeons/sharkeye_api.dart`, regenerate the glue:

```bash
cd flutter_migration/sharkeye_native && dart run pigeon --input pigeons/sharkeye_api.dart
```

## Run on the iPad simulator

Requires Xcode with an iOS simulator runtime that matches its SDK (Xcode 27.1 with iOS 27.x
was used). If the build fails with `No simulator runtime version ... available to use with
iphonesimulator SDK`, install the runtime: `xcodebuild -downloadPlatform iOS`, or Xcode →
Settings → Components.

```bash
cd flutter_migration/app
xcrun simctl list devices available | grep iPad          # pick a device
flutter run -d "iPad Pro 13-inch (M5)"                   # build, install, launch, attach
```

Or build and install without attaching:

```bash
flutter build ios --simulator --debug
xcrun simctl boot "iPad Pro 13-inch (M5)"                # if not already booted
xcrun simctl install booted build/ios/iphonesimulator/Runner.app
xcrun simctl launch booted org.bosl.sharkeye
```

The simulator window lives in **Device Hub**, the app that replaces Simulator.app in Xcode 27
(`Xcode.app/Contents/Applications/DeviceHub.app`, or Xcode → Open Developer Tool).
`open -a Simulator` no longer finds it. Headless runs work without it.
`xcrun simctl io booted screenshot shot.png` grabs the screen.

### Models on the simulator (and on an iPad)

On iOS the app looks for the ONNX models only in its own **Documents/models** folder; there is
no repo to walk up to. On the simulator, link the repo's models into the app's container
(simulator apps can read host paths). Do this once after the first install; reinstalling keeps
the app's data container, but erasing the simulator or using a new one needs it again:

```bash
DATA=$(xcrun simctl get_app_container booted org.bosl.sharkeye data)
ln -sfn "$PWD/../models" "$DATA/Documents/models"        # from flutter_migration/app
```

Without it, Home shows `Model files not found in …/Documents/models`. On a physical iPad the
symlink can't work: copy the three `.onnx` files into **On My iPad › Sharkeye › models** with the
Files app or Finder file sharing, until bundling or first-run download exists (see `TODO.md`).

Use models exported by the current `export_models.py`. An encoder exported before the per-head
attention change needs about 3.8 GB and gets the app killed on a 4 GB iPad (see
`docs/MEMORY_PROFILE.md`). To rebuild only that file:
`ocean/bin/python flutter_migration/export_models.py --encoder-only`.

### Getting videos onto the simulator

The app's Documents folder is shared with the Files app (`UIFileSharingEnabled` and
`LSSupportsOpeningDocumentsInPlace`), so the reliable route is to copy the video there:

```bash
cp ../../sample_data/example_footage.mp4 \
   "$(xcrun simctl get_app_container booted org.bosl.sharkeye data)/Documents/"
```

Then in the app: **Select Video(s) › Browse › On My iPad › Sharkeye › example_footage.mp4**. Use
a device ID instead of `booted` if several simulators are running.

Two routes that don't fit:

- `xcrun simctl addmedia booted video.mp4` imports into **Photos**. SharkEye's picker browses
  Files, so it won't see videos added that way.
- Dragging a file from Finder onto the simulator window historically opens a save sheet. Its
  behaviour in Device Hub hasn't been checked.

### What to expect on the simulator

- **Speed.** The simulator has no Neural Engine, so YOLO runs on the CPU at about 570 ms per
  sampled frame and the SAM encoder at about 18 s per track. The 5.4 s sample clip takes about
  a minute, against about 9 s on an Apple-silicon Mac.
- **Results** go to the app's Documents/results, not the repo's `results/`. Inspect them at
  `$(xcrun simctl get_app_container booted org.bosl.sharkeye data)/Documents/results`.
- **Settings** are the app's own. iOS has no shared QSettings store, so the Welcome dialog
  appears on first launch.
- **Dev hooks** must be passed with `--dart-define`, for example
  `flutter build ios --simulator --debug --dart-define=SHARKEYE_START_PAGE=review`.
  Environment variables, including `SIMCTL_CHILD_*`, don't reach the app.
- A debug build shows a white screen for several seconds at launch while the Dart VM starts.

## Dev hooks

These use the same names as the Qt app. On macOS and Windows set them as environment
variables or with `--dart-define`; on iOS only `--dart-define` works.

| Hook | Effect |
|---|---|
| `SHARKEYE_AUTORUN=<video>` | Queue the video and process it once the models load. A relative path is under the app data folder (iOS Documents). Blank location and altitude are filled in. |
| `SHARKEYE_AUTORUN_DRONE=<name>` | Drone profile for the autorun video. |
| `SHARKEYE_START_PAGE=review[:<run>]\|settings\|help\|editor\|tour\|tour<N>` | Open a screen on start. |
| `SHARKEYE_SCREENSHOT=<png>[,ms]` | Grab the window after `ms` milliseconds (default 2500), then quit. This also skips the update prompt. |
| `SHARKEYE_MODELS_DIR`, `SHARKEYE_REPO_ROOT` | Override where models and results are found. |

## Status

Verified with `sample_data/example_footage.mp4`:

- **macOS (Apple silicon), debug build.** A full run writes the run folder, CSV, frames, masks
  and the `shark_frames/` clip. Review, the line editor, Settings, Help, the tour's first step,
  legacy-clip playback and shared settings were each checked.
- **iPad simulator (iPad Pro 13-inch M5, iOS 27.0), debug build.** Launch, Home, the processing
  preview with live boxes, the completion popup and Review with clip playback were checked. The
  run gives the same track and length as macOS (9.58 ft against 9.59 ft).
- **Windows.** Not compiled.
- `flutter test` passes.

Everything left to finish the migration, split into work for a developer agent and work only a
person can do, is in [`TODO.md`](TODO.md).
