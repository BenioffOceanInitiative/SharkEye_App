// Home (MainWindow.setup_home_page): video queue, drone/altitude/location, Process Videos,
// the processing preview dialog and the completion popup.
import 'dart:io';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:path/path.dart' as p;

import '../core/engine.dart';
import '../core/paths.dart';
import '../core/processing_controller.dart';
import '../core/results_store.dart';
import '../core/settings.dart';
import 'processing_dialog.dart';
import 'settings_dialog.dart' show showNewDroneDialog;
import 'theme.dart';
import 'widgets.dart';

class HomeKeys {
  static final selectVideos = GlobalKey(debugLabel: 'home.select');
  static final droneCombo = GlobalKey(debugLabel: 'home.drone');
  static final altitude = GlobalKey(debugLabel: 'home.altitude');
  static final process = GlobalKey(debugLabel: 'home.process');
}

class HomePage extends StatefulWidget {
  const HomePage({
    super.key,
    required this.settings,
    required this.engine,
    required this.controller,
    required this.onRunFinished,
    required this.onTutorialAction,
  });
  final AppSettings settings;
  final Engine engine;
  final ProcessingController controller;
  /// Called after the completion popup with the new experiment id.
  final void Function(String experimentId) onRunFinished;
  final void Function(String action) onTutorialAction;

  @override
  State<HomePage> createState() => HomePageState();
}

class HomePageState extends State<HomePage> {
  final List<String> _videos = [];
  String? _drone;
  late final TextEditingController _altitude = TextEditingController(text: '40');
  late final TextEditingController _location = TextEditingController(text: widget.settings.lastFlightLocation);
  bool _pendingStart = false;
  bool tutorialMode = false;
  bool _tutorialCancelLocked = false;
  BuildContext? _progressDialogContext;

  AppSettings get settings => widget.settings;
  ProcessingController get controller => widget.controller;
  bool get isProcessing => controller.running;

  @override
  void initState() {
    super.initState();
    _drone = _preferredDrone(settings.lastDroneType);
    settings.addListener(_onSettingsChanged);
    widget.engine.addListener(_onEngineChanged);
    controller.addListener(_onControllerChanged);
    controller.onFinished = _onFinished;
    controller.onCancelled = _onCancelled;
  }

  @override
  void dispose() {
    settings.removeListener(_onSettingsChanged);
    widget.engine.removeListener(_onEngineChanged);
    controller.removeListener(_onControllerChanged);
    _altitude.dispose();
    _location.dispose();
    super.dispose();
  }

  String? _preferredDrone(String? preferred) {
    final names = settings.droneNames;
    if (preferred != null && names.contains(preferred)) return preferred;
    return names.isEmpty ? null : names.first;
  }

  void _onSettingsChanged() {
    if (!mounted) return;
    setState(() {
      if (_drone == null || !settings.droneNames.contains(_drone)) _drone = _preferredDrone(settings.lastDroneType);
    });
  }

  void _onEngineChanged() {
    if (!mounted) return;
    setState(() {});
    if (_pendingStart && widget.engine.ready) {
      _pendingStart = false;
      _startProcessing();
    } else if (_pendingStart && !widget.engine.loading && !widget.engine.ready) {
      _pendingStart = false;
      showMessage(context, 'Model Load Failed', 'The detection model could not be loaded. Please restart the app.');
    }
  }

  void _onControllerChanged() {
    if (mounted) setState(() {});
  }

  // ---- video queue ---------------------------------------------------------------------------

  /// Adds paths to the queue, skipping duplicates (add_video_paths).
  void addVideoPaths(Iterable<String> paths) {
    setState(() {
      for (final f in paths) {
        if (!_videos.contains(f)) _videos.add(f);
      }
    });
  }

  Future<void> _selectVideos() async {
    if (tutorialMode) {
      final sample = Paths.sampleVideoPath;
      if (sample == null) {
        await showMessage(context, 'Failed to Start Processing', 'Could not find example_footage.mp4 under sample_data/.');
        return;
      }
      setState(() => _videos.clear());
      addVideoPaths([sample]);
      widget.onTutorialAction('selectVideos');
      return;
    }
    final picked = await FilePicker.pickFiles(
      dialogTitle: 'Select Video Files',
      type: FileType.custom,
      allowedExtensions: const ['mp4', 'avi', 'mov', 'MP4', 'MOV', 'm4v'],
    );
    addVideoPaths(picked.map((f) => f.path).whereType<String>());
  }

  /// Dev autorun: fill whatever is blank so validation passes, and optionally pick a drone.
  void prepareAutorun({String drone = ''}) {
    setState(() {
      if (_location.text.trim().isEmpty) _location.text = 'autorun';
      if (_altitude.text.trim().isEmpty) _altitude.text = '40';
      if (settings.droneNames.contains(drone)) _drone = drone;
    });
  }

  /// GUIDED tour: drone Air 2S, altitude 40, location Goleta.
  void setupTutorialRun() {
    setState(() {
      if (settings.droneNames.contains('Air 2S')) _drone = 'Air 2S';
      _altitude.text = '40';
      _location.text = 'Goleta';
    });
  }

  // ---- processing ----------------------------------------------------------------------------

  Future<void> toggleProcessing() async {
    if (_location.text.trim().isEmpty) {
      return showMessage(context, 'Failed to Start Processing', 'Please enter the flight location for the selected videos');
    }
    if (_altitude.text.trim().isEmpty) {
      return showMessage(context, 'Failed to Start Processing', 'Please enter the flight altitude for the selected videos');
    }
    if (_drone == null) {
      return showMessage(context, 'Failed to Start Processing', 'Please select a drone model for the selected videos');
    }
    if (controller.running) return _confirmCancel();
    if (!widget.engine.ready) {
      // Background model load hasn't finished; auto-start once it does.
      setState(() => _pendingStart = true);
      if (!widget.engine.loading) widget.engine.load();
      return;
    }
    await _startProcessing();
  }

  Future<void> _startProcessing() async {
    final drone = _drone!;
    final altitude = double.tryParse(_altitude.text.trim()) ?? 40.0;
    final location = _location.text.trim();
    final videos = List<String>.from(_videos);
    if (videos.isEmpty) return;

    // Validate the files + resolution against the drone's FOV profiles before processing.
    final probes = await controller.probeVideos(videos);
    if (!mounted) return;
    final openErrors = probes.where((x) => !x.ok).map((x) => p.basename(x.path)).toList();
    if (openErrors.isNotEmpty) {
      return showMessage(context, 'Video Error', 'Could not open video(s):\n${openErrors.join('\n')}');
    }
    final valid = settings.droneResolutions(drone);
    final fovByPath = <String, double>{};
    final mismatches = <String>[];
    for (final pr in probes) {
      final fov = settings.fovRadians(drone, pr.width, pr.height);
      if (fov == null) {
        mismatches.add('${p.basename(pr.path)}: ${pr.width}x${pr.height}');
      } else {
        fovByPath[pr.path] = fov;
      }
    }
    if (mismatches.isNotEmpty) {
      return showMessage(
        context,
        'Resolution Mismatch',
        'The following video(s) have resolutions not valid for the selected drone:\n\n'
        '${mismatches.join('\n')}\n\n'
        "Valid resolutions for '$drone':\n${valid.map((r) => '${r.width}x${r.height}').join('\n')}",
      );
    }

    settings.lastFlightLocation = location;
    settings.lastDroneType = drone;

    final ok = await controller.start(
      videos: videos,
      drone: drone,
      altitudeM: altitude,
      flightLocation: location,
      fovByPath: fovByPath,
      confidenceThreshold: settings.confidenceThreshold,
      minFrames: settings.minFrames,
      exportSharkFrames: true,
    );
    if (!ok || !mounted) return;
    widget.onTutorialAction('process');
    _showProgressDialog();
  }

  void _showProgressDialog() {
    showDialog<void>(
      context: context,
      barrierDismissible: false,
      builder: (ctx) {
        _progressDialogContext = ctx;
        return ListenableBuilder(
          listenable: controller,
          builder: (_, __) => ProcessingDialog(
            controller: controller,
            cancelEnabled: !_tutorialCancelLocked,
            onCancelRequested: _confirmCancel,
          ),
        );
      },
    ).then((_) => _progressDialogContext = null);
  }

  /// The tour disables Cancel while the sample video runs.
  void setTutorialCancelLocked(bool locked) => setState(() => _tutorialCancelLocked = locked);

  void _closeProgressDialog() {
    final ctx = _progressDialogContext;
    if (ctx != null && ctx.mounted) Navigator.of(ctx).pop();
    _progressDialogContext = null;
  }

  Future<void> _confirmCancel() async {
    final ctx = _progressDialogContext ?? context;
    final yes = await showQuestion(ctx, 'Confirm Cancellation', 'Are you sure you want to cancel?');
    if (yes) await controller.cancel();
  }

  void _onCancelled() {
    _closeProgressDialog();
    if (mounted) setState(() {});
  }

  Future<void> _onFinished(String experimentDir, String experimentId, int tracks, String elapsedText) async {
    _closeProgressDialog();
    var total = tracks;
    if (total == 0) total = ResultsStore.instance.countTracks(experimentDir);
    // Tutorial with no detections: install bundled sample_results so the walkthrough still
    // has a reviewable track.
    if (tutorialMode && total == 0) {
      final src = Paths.sampleResultsPath;
      if (src != null) {
        try {
          _copyTree(Directory(src), Directory(experimentDir));
          total = ResultsStore.instance.countTracks(experimentDir);
        } catch (e) {
          debugPrint('[sharkeye] Failed to seed tutorial sample results: $e');
        }
      }
    }
    if (!mounted) return;
    final problems = [...controller.failures, ...controller.warnings];
    await showMessage(context, 'Processing Complete',
        'Processing completed!\n\nSharks detected: $total\nTime taken: $elapsedText'
        '${problems.isEmpty ? '' : '\n\n${problems.join('\n')}'}');
    if (!mounted) return;
    setState(() {});
    widget.onRunFinished(experimentId);
  }

  static void _copyTree(Directory src, Directory dst) {
    dst.createSync(recursive: true);
    for (final e in src.listSync()) {
      final target = p.join(dst.path, p.basename(e.path));
      if (e is Directory) {
        final d = Directory(target);
        if (d.existsSync()) d.deleteSync(recursive: true);
        _copyTree(e, d);
      } else if (e is File) {
        e.copySync(target);
      }
    }
  }

  /// go_to_home resets the queue after a run is reviewed.
  void resetAfterReview() {
    setState(() {
      _videos.clear();
      _pendingStart = false;
    });
    clearPickedVideoCopies();
  }

  /// On iPad the picker copies each video into the app's temp folder. Once nothing is queued those
  /// copies, which can be several GB each, are just using up storage.
  static Future<void> clearPickedVideoCopies() async {
    if (!Platform.isIOS) return;
    try {
      await FilePicker.clearTemporaryFiles();
    } catch (e) {
      debugPrint('[sharkeye] Could not clear picked video copies: $e');
    }
  }

  // ---- UI ------------------------------------------------------------------------------------

  Future<void> _onDroneSelected(String? v) async {
    if (v == null) return;
    if (v != AppSettings.addDroneItemText) {
      setState(() => _drone = v);
      return;
    }
    // Trailing "Add New Drone…" entry: open the dialog, select the new drone on success.
    final added = await showNewDroneDialog(context, settings);
    if (!mounted) return;
    setState(() {
      if (added != null) _drone = added;
    });
  }

  String _prefix(String path) {
    switch (controller.stateOf(path)) {
      case VideoState.running:
        return '🔎 ';
      case VideoState.done:
        return '✅ ';
      case VideoState.failed:
        return '❌ ';
      case VideoState.pending:
        return '';
    }
  }

  @override
  Widget build(BuildContext context) {
    final processing = controller.running;
    final hasItems = _videos.isNotEmpty;
    final engine = widget.engine;
    final droneItems = [...settings.droneNames, AppSettings.addDroneItemText];
    final processText = processing
        ? 'Cancel Processing'
        : (_pendingStart ? 'Loading model…' : 'Process Videos');
    return Padding(
      padding: const EdgeInsets.fromLTRB(20, 12, 20, 20),
      child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
        QButton('Select Video(s)', key: HomeKeys.selectVideos, expand: true, onPressed: processing ? null : _selectVideos),
        if (hasItems) ...[
          const SizedBox(height: 8),
          QButton('Remove All Videos', expand: true, onPressed: processing ? null : () => setState(_videos.clear)),
        ],
        const SizedBox(height: 10),
        TableFrame(
          maxHeight: 250,
          minHeight: 48,
          child: _videos.isEmpty
              ? Padding(
                  padding: const EdgeInsets.all(14),
                  child: Center(child: Text('No videos selected', style: TextStyle(color: subtleText(context)))),
                )
              : ListView.builder(
                  shrinkWrap: true,
                  itemCount: _videos.length,
                  itemBuilder: (context, i) {
                    final path = _videos[i];
                    return Container(
                      height: 32,
                      padding: const EdgeInsets.only(left: 10, right: 4),
                      decoration: BoxDecoration(border: Border(bottom: BorderSide(color: borderColor(context).withValues(alpha: 0.5)))),
                      child: Row(children: [
                        Expanded(child: Text('${_prefix(path)}${p.basename(path)}', overflow: TextOverflow.ellipsis)),
                        FlatIconButton(
                          icon: svgIcon('x-lg.svg', color: iconTint(context), size: 14),
                          tooltip: 'Remove',
                          onPressed: processing ? null : () => setState(() => _videos.removeAt(i)),
                        ),
                      ]),
                    );
                  },
                ),
        ),
        const SizedBox(height: 14),
        FormGrid(rows: [
          (
            'Select Drone Model:',
            ComboBox<String>(
              key: HomeKeys.droneCombo,
              value: _drone,
              items: droneItems,
              enabled: !processing,
              onChanged: _onDroneSelected,
            ),
          ),
          (
            'Enter Drone Altitude (m):',
            TextField(
              key: HomeKeys.altitude,
              controller: _altitude,
              enabled: !processing,
              inputFormatters: [FilteringTextInputFormatter.allow(RegExp(r'[0-9.]'))],
            ),
          ),
          ('Enter Flight Location:', TextField(controller: _location, enabled: !processing)),
        ]),
        const SizedBox(height: 14),
        QButton(
          processText,
          key: HomeKeys.process,
          expand: true,
          primary: true,
          onPressed: (hasItems && !_pendingStart) || processing ? toggleProcessing : null,
        ),
        if (engine.error != null) ...[
          const SizedBox(height: 10),
          Text(
            engine.modelsPresent ? 'Model load failed: ${engine.error}' : engine.error!,
            style: const TextStyle(color: dangerColor),
          ),
        ],
        const Spacer(),
      ]),
    );
  }
}
