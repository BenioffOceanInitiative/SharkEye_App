// Review screen (setup_review_widget & co): confirm a fresh run's detections, or browse and
// edit past experiments. One clip player with live overlays, the in-place line editor, the
// playback strip, the detection table (label combos + delete), and the action buttons.
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;
import 'package:path/path.dart' as p;
import 'package:sharkeye_native/sharkeye_native.dart';

import '../core/paths.dart';

import '../core/results_store.dart';
import '../core/settings.dart';
import '../core/uploader.dart';
import 'frame_line_editor.dart';
import 'frame_player.dart';
import 'theme.dart';
import 'widgets.dart';

class ReviewKeys {
  static final framePlayer = GlobalKey(debugLabel: 'review.player');
  static final maskSwitch = GlobalKey(debugLabel: 'review.mask');
  static final editFrame = GlobalKey(debugLabel: 'review.editFrame');
  static final gear = GlobalKey(debugLabel: 'review.gear');
  static final headerVideo = GlobalKey(debugLabel: 'review.hVideo');
  static final headerTime = GlobalKey(debugLabel: 'review.hTime');
  static final headerConfidence = GlobalKey(debugLabel: 'review.hConf');
  static final headerLength = GlobalKey(debugLabel: 'review.hLen');
  static final headerLabel = GlobalKey(debugLabel: 'review.hLabel');
  static final confirm = GlobalKey(debugLabel: 'review.confirm');
}

class ReviewPage extends StatefulWidget {
  const ReviewPage({super.key, required this.settings, required this.onConfirmed, required this.onTutorialAction, required this.onModeChanged});
  final AppSettings settings;
  /// Confirm Detections finished: the shell shows the Home button again.
  final VoidCallback onConfirmed;
  final void Function(String action) onTutorialAction;
  /// confirming / track count changed (the banner's Home button depends on both).
  final VoidCallback onModeChanged;

  @override
  State<ReviewPage> createState() => ReviewPageState();
}

class ReviewPageState extends State<ReviewPage> {
  final _store = ResultsStore.instance;
  final _player = FramePlayerController();
  final _focus = FocusNode();

  List<Experiment> _experiments = [];
  String? _experimentId;
  List<TrackRow> _rows = [];
  int _currentRow = -1;
  bool confirming = false;
  bool reviewingHistory = false;
  bool _editMode = false;
  bool _maskActive = false;
  /// key -> new label, or "Delete" (historical_label_changes).
  final Map<String, String> _pending = {};
  final Map<String, TrackRow> _pendingRows = {};
  bool _editorOpen = false;
  Uint8List? _editorBytes;
  String? _editorDrone;
  double? _editorAltitude;
  (int, int)? _editorCapture;

  AppSettings get settings => widget.settings;
  bool get hasUnsavedChanges => _pending.isNotEmpty;
  int get trackCount => _rows.length;
  bool get hasItems => _rows.isNotEmpty;
  TrackRow? get _current => (_currentRow >= 0 && _currentRow < _rows.length) ? _rows[_currentRow] : null;
  bool get maskActive => _maskActive;

  @override
  void initState() {
    super.initState();
    _applyOverlayPrefs();
    _player.setSpeed(settings.playbackSpeed);
    settings.addListener(_onSettings);
    _player.addListener(_onPlayer);
  }

  @override
  void dispose() {
    settings.removeListener(_onSettings);
    _player.removeListener(_onPlayer);
    _player.dispose();
    _focus.dispose();
    super.dispose();
  }

  void _onSettings() {
    if (!mounted) return;
    setState(() {
      _applyOverlayPrefs();
      _player.setSpeed(settings.playbackSpeed);
    });
  }

  void _onPlayer() {
    if (mounted) setState(() {});
  }

  void _applyOverlayPrefs() {
    _player.showBoxes = settings.reviewShowBoxes;
    _player.showConfidence = settings.reviewShowConfidence;
    _player.boxColor = settings.annotationColor;
  }

  // ---- entry points (MainWindow) -------------------------------------------------------------

  /// go_to_review_history: newest experiment, normal review mode.
  void loadHistory({String? select}) {
    confirming = false;
    reviewingHistory = true;
    _editMode = false;
    _pending.clear();
    _pendingRows.clear();
    _refreshExperiments(select: select, selectNewest: select == null);
    _renderExperiment();
  }

  /// processing_complete: open the fresh run in confirm mode.
  void loadForConfirmation(String experimentId) {
    confirming = true;
    reviewingHistory = false;
    _editMode = false;
    _pending.clear();
    _pendingRows.clear();
    _refreshExperiments(select: experimentId);
    _renderExperiment();
  }

  void reset() {
    _pending.clear();
    _pendingRows.clear();
    _editMode = false;
    confirming = false;
    reviewingHistory = false;
    _rows = [];
    _currentRow = -1;
    _experimentId = null;
    _closeEditor();
    _player.clear();
    if (mounted) setState(() {});
    widget.onModeChanged();
  }

  void _refreshExperiments({String? select, bool selectNewest = false}) {
    final preserve = _experimentId;
    _experiments = _store.experiments();
    if (select != null && _experiments.any((e) => e.id == select)) {
      _experimentId = select;
    } else if (selectNewest && _experiments.isNotEmpty) {
      _experimentId = _experiments.first.id;
    } else if (preserve != null && _experiments.any((e) => e.id == preserve)) {
      _experimentId = preserve;
    } else {
      _experimentId = _experiments.isEmpty ? null : _experiments.first.id;
    }
  }

  /// render_historical_experiments
  void _renderExperiment() {
    _closeEditor();
    final id = _experimentId;
    _rows = id == null ? [] : _store.tracks(id);
    // Apply queued (unsaved) label changes / deletions to the visible table.
    _rows.removeWhere((r) => _pending[r.key] == 'Delete');
    for (final r in _rows) {
      final q = _pending[r.key];
      if (q != null && q != 'Delete') r.label = q;
    }
    _currentRow = _rows.isEmpty ? -1 : 0;
    if (mounted) setState(() {});
    widget.onModeChanged();
    _showSelected();
  }

  // ---- selection + playback --------------------------------------------------------------------

  void selectRow(int i) {
    if (i < 0 || i >= _rows.length || i == _currentRow) return;
    setState(() => _currentRow = i);
    _showSelected();
  }

  void _selectAdjacent(int delta) {
    if (_rows.isEmpty) return;
    final cur = _currentRow < 0 ? 0 : _currentRow;
    selectRow((cur + delta).clamp(0, _rows.length - 1));
  }

  /// show_historical_gif: load the clip for the selected row.
  Future<void> _showSelected() async {
    _closeEditor();
    _maskActive = false;
    final row = _current;
    if (row == null) {
      _player.showText('No detections available');
      return;
    }
    final minFrames = settings.playbackMinFrames;
    final clipDir = row.clipDir;
    if (clipDir != null) {
      final clip = _store.loadClip(clipDir);
      if (clip != null && clip.frames.isNotEmpty) {
        await _player.loadClip(clip, maskPath: row.maskPath, playbackMinFrames: minFrames);
        return;
      }
    }
    final legacy = row.legacyClipPath;
    if (legacy != null && legacy.toLowerCase().endsWith('.gif')) {
      await _player.loadGif(legacy, playbackMinFrames: minFrames);
      return;
    }
    if (legacy != null && legacy.toLowerCase().endsWith('.mp4')) {
      // Older runs (and the Python app) store the review clip as tracking_gifs/*.mp4 with no
      // JPEG sequence: decode it once natively into a cache, then play it like a clip.
      _player.showText('Loading clip…');
      final clip = await _decodeLegacyClip(row, legacy);
      if (!mounted || _current != row) return;
      if (clip != null && clip.frames.isNotEmpty) {
        await _player.loadClip(clip, maskPath: row.maskPath, playbackMinFrames: minFrames);
        return;
      }
    }
    // No JPEG sequence (older run or export off): show the saved best frame as a still.
    await _player.loadStill(
      row.framePath,
      message: File(row.framePath).existsSync() ? null : 'Video not found:\n${row.videoBase}_${row.trackId}.mp4 or ${row.videoBase}_${row.trackId}.gif',
    );
  }

  Future<Clip?> _decodeLegacyClip(TrackRow row, String mp4) async {
    final cache = Directory(p.join(Paths.appDataDir, 'clip_cache', row.experimentId, p.basenameWithoutExtension(mp4)));
    try {
      final stamp = File(p.join(cache.path, '.source'));
      final source = '${File(mp4).lengthSync()}:${File(mp4).lastModifiedSync().millisecondsSinceEpoch}';
      if (!stamp.existsSync() || stamp.readAsStringSync() != source) {
        if (cache.existsSync()) cache.deleteSync(recursive: true);
        cache.createSync(recursive: true);
        await SharkeyeNative.instance.extractClipFrames(mp4, cache.path);
        stamp.writeAsStringSync(source);
      }
      final frames = cache.listSync().whereType<File>().map((f) => f.path).where((f) => f.endsWith('.jpg')).toList()..sort();
      if (frames.isEmpty) return null;
      final size = _stillSize(frames.first) ?? (0, 0);
      return _store.clipFromFrames(frames, size.$1, size.$2, row.sidecarDir);
    } catch (e) {
      debugPrint('[review] could not decode $mp4: $e');
      return null;
    }
  }

  /// toggle_display_mode: the mask overlay (pauses on the length-source frame).
  Future<void> _toggleMask(bool on) async {
    if (!_player.hasMask) {
      setState(() => _maskActive = false);
      await showMessage(context, 'Alert', 'Error: No mask drawn for this track');
      return;
    }
    setState(() {
      _maskActive = on;
      _player.setMaskVisible(on);
    });
    widget.onTutorialAction(on ? 'maskOn' : 'maskOff');
  }

  void _cycleSpeed() {
    final speeds = AppSettings.playbackSpeeds;
    final i = speeds.indexOf(settings.playbackSpeed);
    final next = speeds[(i + 1) % speeds.length];
    settings.playbackSpeed = next;
    _player.setSpeed(next);
  }

  // ---- labels / deletion / saving -------------------------------------------------------------

  void _updateLabel(TrackRow row, String? label) {
    if (label == null) return;
    setState(() {
      row.label = label;
      final original = _store.tracks(row.experimentId).where((t) => t.key == row.key).firstOrNull?.label;
      if (original == label) {
        _pending.remove(row.key);
        _pendingRows.remove(row.key);
      } else {
        _pending[row.key] = label;
        _pendingRows[row.key] = row;
      }
    });
    widget.onModeChanged();
  }

  Future<void> _markForDeletion(int i) async {
    final yes = await showQuestion(context, 'Confirm Deletion', 'Are you sure you want to delete this detection?');
    if (!yes || !mounted) return;
    if (i < 0 || i >= _rows.length) {
      return showMessage(context, 'Mark for Deletion', 'No track selected.');
    }
    final row = _rows[i];
    setState(() {
      _pending[row.key] = 'Delete';
      _pendingRows[row.key] = row;
      _rows.removeAt(i);
      _currentRow = _rows.isEmpty ? -1 : (i - 1).clamp(0, _rows.length - 1);
    });
    widget.onModeChanged();
    _showSelected();
  }

  void _toggleEditState() {
    if (_editMode) {
      // Cancel Changes
      _pending.clear();
      _pendingRows.clear();
      _editMode = false;
      _renderExperiment();
    } else {
      setState(() => _editMode = true);
    }
  }

  /// _save_historical_label_changes. Returns true on success (incl. the no-op cases).
  Future<bool> saveChanges({bool allowNoChanges = false, bool confirmAlways = false}) async {
    if (confirmAlways) {
      if (!await showQuestion(context, 'Confirm Detections', 'Save changes to experiment results?')) return false;
      if (_pending.isEmpty) {
        if (mounted) await showMessage(context, 'Changes Saved', 'All label changes were saved back to their CSV files.');
        return true;
      }
    } else if (_pending.isEmpty) {
      if (allowNoChanges) return true;
      await showMessage(context, 'No Changes', 'There are no label changes to save.');
      return false;
    } else {
      if (!await showQuestion(context, 'Save Changes', 'Save changes to experiment results?')) return false;
    }
    if (!mounted) return false;

    final failures = <String>[];
    var updated = 0;
    final experimentsWithChanges = <String>{};
    for (final entry in List.of(_pending.entries)) {
      final row = _pendingRows[entry.key];
      if (row == null) continue;
      String? err;
      if (entry.value == 'Delete') {
        err = _store.deleteTrack(row.experimentId, row.csvName, row.trackId);
      } else {
        err = _store.setLabel(row.csvPath, row.trackId, entry.value);
      }
      if (err != null) {
        failures.add(err);
      } else {
        updated++;
        _pending.remove(entry.key);
        _pendingRows.remove(entry.key);
      }
      experimentsWithChanges.add(row.experimentId);
    }

    if (settings.autoUpload && experimentsWithChanges.isNotEmpty) {
      await _autoUpload(experimentsWithChanges.toList());
      if (!mounted) return false;
    }

    if (failures.isNotEmpty && updated > 0) {
      await showMessage(context, 'Partial Save',
          'Some changes were saved, but a few failed:\n\n${failures.take(10).join('\n')}${failures.length > 10 ? '\n...' : ''}');
      _refreshAfterSave();
      return false;
    } else if (failures.isNotEmpty) {
      await showMessage(context, 'Save Failed',
          'Could not save changes:\n\n${failures.take(15).join('\n')}${failures.length > 15 ? '\n...' : ''}');
      return false;
    }
    if (mounted) await showMessage(context, 'Changes Saved', 'All label changes were saved back to their CSV files.');
    _editMode = false;
    _refreshAfterSave();
    return true;
  }

  void _refreshAfterSave() {
    final keep = _experimentId;
    _refreshExperiments(select: keep);
    _renderExperiment();
  }

  Future<void> _autoUpload(List<String> experimentIds) async {
    final dirs = experimentIds.map((id) => '${_store.resultsDir}${Platform.pathSeparator}$id').toList();
    final n = dirs.length;
    debugPrint('[upload] Auto-upload enabled; $n experiment(s) with changes to upload');
    final uploader = Uploader.instance;
    BuildContext? progressCtx;
    showDialog<void>(
      context: context,
      barrierDismissible: false,
      builder: (ctx) {
        progressCtx = ctx;
        return AlertDialog(
          title: const Text('Upload in Progress'),
          content: ListenableBuilder(
            listenable: uploader,
            builder: (_, __) => Text('Uploading $n experiment${n > 1 ? 's' : ''}\n${uploader.status}'),
          ),
        );
      },
    );
    final outcomes = await uploader.uploadAll(dirs);
    if (progressCtx != null && progressCtx!.mounted) Navigator.of(progressCtx!).pop();
    if (!mounted) return;
    final errors = outcomes.where((o) => !o.ok).toList();
    if (errors.isEmpty) {
      await showMessage(context, 'Upload Complete', 'Successfully uploaded $n experiment${n > 1 ? 's' : ''}');
    } else {
      await showMessage(context, 'Upload Error',
          'Error uploading the following:\n${errors.map((e) => '${e.experimentDir}: ${e.message}').join('\n')}');
    }
  }

  Future<void> _confirmDetections() async {
    if (!await saveChanges(confirmAlways: true)) return;
    // _enter_normal_review_mode
    confirming = false;
    reviewingHistory = true;
    _editMode = false;
    _refreshExperiments(select: _experimentId);
    _renderExperiment();
    widget.onConfirmed();
    widget.onTutorialAction('confirm');
  }

  // ---- experiment note -------------------------------------------------------------------------

  Future<void> _editNote() async {
    final id = _experimentId;
    if (id == null) return showMessage(context, 'Experiment Note', 'No experiment selected.');
    final controller = TextEditingController(text: _store.note(id));
    final result = await showDialog<String>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Add Experiment Note'),
        content: SizedBox(
          width: 420,
          child: TextField(controller: controller, autofocus: true, decoration: const InputDecoration(hintText: 'Enter a note for this experiment...')),
        ),
        actions: [
          OutlinedButton(
            onPressed: () {
              _store.setNote(id, '');
              controller.clear();
              setState(_refreshExperiments);
            },
            child: const Text('Clear'),
          ),
          OutlinedButton(onPressed: () => Navigator.of(ctx).pop(), child: const Text('Cancel')),
          FilledButton(onPressed: () => Navigator.of(ctx).pop(controller.text), child: const Text('Save')),
        ],
      ),
    );
    if (result == null) return;
    _store.setNote(id, result);
    setState(_refreshExperiments);
  }

  // ---- overlay settings ------------------------------------------------------------------------

  Future<void> _openOverlaySettings() async {
    await showDialog<void>(
      context: context,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setLocal) => AlertDialog(
          title: const Text('Overlay Settings'),
          content: SizedBox(
            width: 360,
            child: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
              CheckboxListTile(
                dense: true,
                contentPadding: EdgeInsets.zero,
                controlAffinity: ListTileControlAffinity.leading,
                title: const Text('Show bounding boxes'),
                value: settings.reviewShowBoxes,
                onChanged: (v) => setLocal(() => settings.reviewShowBoxes = v ?? true),
              ),
              CheckboxListTile(
                dense: true,
                contentPadding: EdgeInsets.zero,
                controlAffinity: ListTileControlAffinity.leading,
                title: const Text('Show confidence value on the box'),
                value: settings.reviewShowConfidence,
                onChanged: (v) => setLocal(() => settings.reviewShowConfidence = v ?? true),
              ),
              const SizedBox(height: 8),
              Row(children: [
                const Text('Bounding box color:'),
                const SizedBox(width: 10),
                ColorChip(
                  color: settings.annotationColor,
                  width: 80,
                  height: 24,
                  onTap: () async {
                    final c = await pickColor(ctx, settings.annotationColor, 'Bounding Box Color');
                    if (c != null) setLocal(() => settings.annotationColor = c);
                  },
                ),
              ]),
            ]),
          ),
          actions: [FilledButton(onPressed: () => Navigator.of(ctx).pop(), child: const Text('Close'))],
        ),
      ),
    );
  }

  // ---- frame line editor ------------------------------------------------------------------------

  (int, int)? _stillSize(String path) {
    try {
      final info = img.JpegDecoder().startDecode(File(path).readAsBytesSync());
      if (info != null && info.width > 0) return (info.width, info.height);
    } catch (_) {}
    return null;
  }

  Future<void> openFrameEditor() async {
    final row = _current;
    if (row == null) return;
    _player.pause();
    final drone = row.drone ?? (settings.lastDroneType.isEmpty ? null : settings.lastDroneType);
    final altitude = row.altitude;
    final stillExists = File(row.framePath).existsSync();
    final capture = stillExists ? _stillSize(row.framePath) : null;
    Uint8List? bytes;
    if (_maskActive || _player.mode != PlaybackMode.frames) {
      if (!stillExists) return showMessage(context, 'Alert', 'Error: No frame available to edit');
      bytes = File(row.framePath).readAsBytesSync();
    } else {
      bytes = _player.currentFrameBytes();
      if (bytes == null) return showMessage(context, 'Alert', 'Error: No frame available to edit');
    }
    setState(() {
      _editorOpen = true;
      _editorBytes = bytes;
      _editorDrone = drone;
      _editorAltitude = altitude;
      _editorCapture = capture;
    });
  }

  void _closeEditor() {
    if (!_editorOpen) return;
    _editorOpen = false;
    _editorBytes = null;
    if (mounted) setState(() {});
  }

  Future<void> _onEditorResult(FrameLineResult? result) async {
    final row = _current;
    if (result == null || result.lengthPixels <= 0 || row == null) {
      _closeEditor();
      return;
    }
    final err = _store.setManualLength(row.csvPath, row.trackId, result.lengthPixels, result.lengthFeet);
    _closeEditor();
    if (!mounted) return;
    if (err != null) {
      await showMessage(context, 'Save Failed', 'Could not save manual length to CSV:\n$err');
      return;
    }
    if (result.lengthFeet != null) {
      setState(() => row.lengthFt = result.lengthFeet!);
      await showMessage(context, 'Length Saved', 'Length correction saved: ${result.lengthFeet!.toStringAsFixed(1)} ft.');
    } else {
      await showMessage(context, 'Pixel Length Saved (no feet)',
          "Saved the pixel length, but couldn't convert to feet: pick the drone that matches this footage and enter an altitude in the editor, then draw again.");
    }
  }

  // ---- tutorial hooks ----------------------------------------------------------------------------

  void tutorialSetMask(bool on) {
    if (_player.hasMask) {
      setState(() {
        _maskActive = on;
        _player.setMaskVisible(on);
      });
    }
  }

  // ---- build ---------------------------------------------------------------------------------------

  @override
  Widget build(BuildContext context) {
    final row = _current;
    final mode = _player.mode;
    final playable = mode == PlaybackMode.frames && _player.count > 0;
    final showDropdown = reviewingHistory && !confirming;
    return CallbackShortcuts(
      bindings: {
        const SingleActivator(LogicalKeyboardKey.space): () {
          if (!_editorOpen) _player.togglePlayPause();
        },
        const SingleActivator(LogicalKeyboardKey.arrowLeft): () {
          if (!_editorOpen) _player.step(-1);
        },
        const SingleActivator(LogicalKeyboardKey.arrowRight): () {
          if (!_editorOpen) _player.step(1);
        },
        const SingleActivator(LogicalKeyboardKey.keyJ): () => _selectAdjacent(-1),
        const SingleActivator(LogicalKeyboardKey.keyK): () => _selectAdjacent(1),
      },
      child: Focus(
        focusNode: _focus,
        autofocus: true,
        child: GestureDetector(
          behavior: HitTestBehavior.translucent,
          onTap: () => _focus.requestFocus(),
          child: Padding(
            padding: const EdgeInsets.fromLTRB(20, 10, 20, 20),
            child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
              if (showDropdown) ...[
                Row(children: [
                  Expanded(
                    child: Tooltip(
                      message: _experiments.where((e) => e.id == _experimentId).firstOrNull?.display ?? '',
                      child: ComboBox<String>(
                        value: _experimentId,
                        items: _experiments.map((e) => e.id).toList(),
                        labelOf: (id) => _experiments.where((e) => e.id == id).firstOrNull?.display ?? id,
                        onChanged: (id) {
                          if (id == null || id == _experimentId) return;
                          _pending.clear();
                          _pendingRows.clear();
                          _experimentId = id;
                          _renderExperiment();
                        },
                      ),
                    ),
                  ),
                  const SizedBox(width: 6),
                  FlatIconButton(
                    icon: svgIcon('pencil-fill.svg', color: iconTint(context)),
                    tooltip: 'Add or edit experiment note',
                    onPressed: _editNote,
                  ),
                ]),
                const SizedBox(height: 8),
              ],
              // Frame stack: player (with overlays) or the in-place line editor.
              Expanded(
                child: ConstrainedBox(
                  constraints: const BoxConstraints(minHeight: 300),
                  child: _editorOpen && _editorBytes != null
                      ? FrameLineEditor(
                          key: ValueKey(_editorBytes.hashCode),
                          imageBytes: _editorBytes!,
                          settings: settings,
                          initialDrone: _editorDrone,
                          initialAltitude: _editorAltitude,
                          captureResolution: _editorCapture,
                          onDone: _onEditorResult,
                        )
                      : _buildPlayerStack(context, row),
                ),
              ),
              const SizedBox(height: 4),
              // Playback controls strip.
              Row(children: [
                if (playable) ...[
                  Tooltip(
                    message: isTouchPlatform
                        ? 'Play or pause the detection clip'
                        : 'Play or pause the detection clip (Space)\n←/→ step a frame · J/K previous/next detection',
                    child: OutlinedButton.icon(
                      onPressed: _player.togglePlayPause,
                      icon: svgIcon(_player.isPlaying ? 'pause-button-svg.svg' : 'play-button-svg.svg', color: iconTint(context)),
                      label: Text(_player.isPlaying ? 'Pause' : 'Play'),
                    ),
                  ),
                  const SizedBox(width: 8),
                  const Text('Speed:'),
                  const SizedBox(width: 8),
                  Tooltip(
                    message: 'Click to cycle playback speed',
                    child: SizedBox(
                      width: 56,
                      child: OutlinedButton(
                        onPressed: _cycleSpeed,
                        style: OutlinedButton.styleFrom(padding: EdgeInsets.zero),
                        child: Text('${_fmtSpeed(settings.playbackSpeed)}x'),
                      ),
                    ),
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Tooltip(
                      message: 'Scrub through the clip frame by frame',
                      child: Slider(
                        value: _player.index.toDouble().clamp(0, (_player.count - 1).toDouble()),
                        min: 0,
                        max: (_player.count - 1).toDouble(),
                        onChangeStart: (_) => _player.pause(),
                        onChanged: (v) => _player.seek(v.round()),
                      ),
                    ),
                  ),
                  SizedBox(width: 64, child: Text('${_player.index + 1} / ${_player.count}')),
                ] else
                  const Spacer(),
                FlatIconButton(
                  key: ReviewKeys.gear,
                  icon: svgIcon('gear-fill.svg', color: iconTint(context)),
                  tooltip: 'Overlay display settings — show boxes, confidence value, and box color',
                  onPressed: _openOverlaySettings,
                ),
              ]),
              const SizedBox(height: 6),
              _buildTable(context),
              const SizedBox(height: 10),
              Row(children: [
                if (!confirming) ...[
                  Expanded(child: QButton(_editMode ? 'Cancel Changes' : 'Edit Tracks', onPressed: _toggleEditState)),
                  const SizedBox(width: 8),
                  Expanded(child: QButton('Save Changes', primary: true, onPressed: _editMode && hasItems ? () => saveChanges() : null)),
                ] else
                  Expanded(
                    child: QButton('Confirm Detections', key: ReviewKeys.confirm, primary: true, onPressed: hasItems ? _confirmDetections : null),
                  ),
              ]),
            ]),
          ),
        ),
      ),
    );
  }

  static String _fmtSpeed(double v) => v == v.roundToDouble() ? v.toStringAsFixed(0) : v.toString();

  Widget _buildPlayerStack(BuildContext context, TrackRow? row) {
    final enabled = hasItems;
    return LayoutBuilder(builder: (context, constraints) {
      final box = Size(constraints.maxWidth, constraints.maxHeight);
      final content = _player.contentSize;
      final rect = content == null ? Rect.zero : fitRect(content, box);
      final r = rect.isEmpty ? (Offset.zero & box) : rect;
      const margin = 7.0;
      const icon = 30.0;
      final stripY = r.bottom - icon - 4;
      final maskX = r.right - icon - margin;
      final switchX = maskX - 46 - 9;
      final boxX = switchX - icon - 9;
      final warning = row != null && row.lowConfidence;
      return Stack(children: [
        Positioned.fill(child: FramePlayerView(key: ReviewKeys.framePlayer, controller: _player)),
        if (enabled) ...[
          Positioned(left: boxX, top: stripY, child: IgnorePointer(child: svgIcon('MdiSharkFinOutline.svg', size: icon))),
          Positioned(
            left: switchX,
            top: stripY + 3,
            child: SwitchControl(key: ReviewKeys.maskSwitch, checked: _maskActive, onChanged: _toggleMask),
          ),
          Positioned(left: maskX, top: stripY, child: IgnorePointer(child: svgIcon('MdiSharkFin.svg', size: icon))),
          Positioned(
            left: r.left + margin,
            top: r.bottom - 34 - 4,
            child: Tooltip(
              message: _player.isPlaying && !_maskActive
                  ? 'Draw a measurement line on this frame (clip will pause)'
                  : 'Draw a measurement line on this frame',
              child: InkWell(
                key: ReviewKeys.editFrame,
                onTap: openFrameEditor,
                child: Container(
                  width: 34,
                  height: 34,
                  alignment: Alignment.center,
                  decoration: BoxDecoration(color: Colors.black.withValues(alpha: 0.35), borderRadius: BorderRadius.circular(4)),
                  child: svgIcon('draw-line.svg', color: Colors.white, size: 30),
                ),
              ),
            ),
          ),
        ],
        if (warning)
          Positioned(
            left: r.left + margin,
            right: box.width - r.right + margin,
            top: (stripY - 26).clamp(r.top + margin, double.infinity),
            child: IgnorePointer(
              child: Center(
                child: Container(
                  padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                  decoration: BoxDecoration(color: Colors.black.withValues(alpha: 0.45), borderRadius: BorderRadius.circular(4)),
                  child: Text('⚠️ Low confidence in this detection. Please review before saving!',
                      style: TextStyle(color: warningTextColor(context), fontWeight: FontWeight.w600)),
                ),
              ),
            ),
          ),
      ]);
    });
  }

  Widget _buildTable(BuildContext context) {
    final labels = settings.detectionLabels;
    final comboEnabled = _editMode || confirming;
    final deleteEnabled = _editMode && !confirming;
    // Columns share the table width (Video 30 / Time 12 / Confidence 14 / Length 12 / Label 32),
    // matching the Qt app; only the delete column is fixed.
    const fVideo = 30, fTime = 12, fConf = 14, fLen = 12, fLabel = 32, wDel = 34.0;
    // Each column keeps an 8px gap on its right so neighbouring text never runs together.
    Widget cell(int flex, Widget child) =>
        Expanded(flex: flex, child: Padding(padding: const EdgeInsets.only(right: 8), child: child));
    Widget header(GlobalKey key, String text, int flex) => cell(flex, Text(text, key: key, overflow: TextOverflow.ellipsis));

    return TableFrame(
      maxHeight: 170,
      minHeight: 96,
      header: Row(children: [
        header(ReviewKeys.headerVideo, 'Video', fVideo),
        header(ReviewKeys.headerTime, 'Time', fTime),
        header(ReviewKeys.headerConfidence, 'Confidence', fConf),
        header(ReviewKeys.headerLength, 'Length', fLen),
        header(ReviewKeys.headerLabel, 'Label', fLabel),
        const SizedBox(width: wDel),
      ]),
      child: _rows.isEmpty
          ? Padding(
              padding: const EdgeInsets.all(16),
              child: Center(child: Text('No detections', style: TextStyle(color: subtleText(context)))),
            )
          : ListView.builder(
              shrinkWrap: true,
              itemCount: _rows.length,
              itemBuilder: (context, i) {
                final row = _rows[i];
                final selected = i == _currentRow;
                final items = labels.contains(row.label) ? labels : [...labels, row.label];
                return InkWell(
                  onTap: () => selectRow(i),
                  child: Container(
                    height: 34,
                    color: selected ? selectionColor(context) : null,
                    padding: const EdgeInsets.symmetric(horizontal: 8),
                    child: Row(children: [
                      cell(fVideo, Text(row.videoBase, overflow: TextOverflow.ellipsis)),
                      cell(fTime, Text(row.timeText, overflow: TextOverflow.ellipsis)),
                      cell(
                        fConf,
                        Text(row.confidence.toStringAsFixed(2),
                            overflow: TextOverflow.ellipsis, style: TextStyle(color: row.lowConfidence ? Colors.red : null)),
                      ),
                      cell(fLen, Text('${row.lengthFt.toStringAsFixed(1)}ft', overflow: TextOverflow.ellipsis)),
                      Expanded(
                        flex: fLabel,
                        child: Padding(
                          padding: const EdgeInsets.symmetric(vertical: 2),
                          child: ComboBox<String>(
                            value: row.label,
                            items: items,
                            enabled: comboEnabled,
                            onChanged: (v) {
                              selectRow(i);
                              _updateLabel(row, v);
                            },
                          ),
                        ),
                      ),
                      SizedBox(
                        width: wDel,
                        child: FlatIconButton(
                          icon: svgIcon('trash-fill.svg', color: deleteEnabled ? iconTint(context) : iconTint(context).withValues(alpha: 0.3)),
                          tooltip: 'Delete this detection',
                          onPressed: deleteEnabled ? () => _markForDeletion(i) : null,
                        ),
                      ),
                    ]),
                  ),
                );
              },
            ),
    );
  }
}
