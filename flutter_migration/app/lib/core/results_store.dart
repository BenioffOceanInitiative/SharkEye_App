// Reads and edits results/<MMDDYYYY_HHMMSS>/ runs: the experiment list (history dropdown),
// per-track CSV rows (Review table), experiment notes, label/manual-length edits, track
// deletion, combined CSV export. Synchronous: the files are small.
import 'dart:convert';
import 'dart:io';

import 'package:path/path.dart' as p;

import 'csv.dart';
import 'experiment_utils.dart';
import 'paths.dart';

const lowConfidenceThreshold = 0.65;

class Experiment {
  Experiment({
    required this.id,
    required this.dir,
    required this.dateText,
    required this.videos,
    required this.detections,
    required this.note,
  });
  final String id;
  final String dir;
  final String dateText;
  final int videos;
  final int detections;
  final String note;

  /// build_experiment_display_name: "YYYY/M/D hh:mm:ss AM (N videos, M detections) — note"
  String get display {
    var s = '$dateText ($videos video${videos == 1 ? '' : 's'}, $detections detection${detections == 1 ? '' : 's'})';
    if (note.trim().isNotEmpty) s = '$s — ${note.trim()}';
    return s;
  }

  /// Same without the note (the Settings tables use this form).
  String get displayNoNote =>
      '$dateText ($videos video${videos == 1 ? '' : 's'}, $detections detection${detections == 1 ? '' : 's'})';
}

/// One row of a detection_results CSV plus the derived paths the Review screen needs.
class TrackRow {
  TrackRow({
    required this.experimentId,
    required this.csvPath,
    required this.csvName,
    required this.videoName,
    required this.videoBase,
    required this.trackId,
    required this.timeText,
    required this.confidence,
    required this.lengthFt,
    required this.label,
    required this.significant,
    required this.drone,
    required this.altitude,
    required this.framePath,
    required this.boxPath,
    required this.maskPath,
    required this.clipDir,
    required this.legacyClipPath,
    this.sidecarDir,
  });
  final String experimentId;
  final String csvPath;
  final String csvName; // "DJI_0033.MP4.csv"
  final String videoName; // the CSV's video_name column (usually the full path)
  final String videoBase; // "DJI_0033.MP4"
  final int trackId;
  final String timeText;
  final double confidence;
  double lengthFt;
  String label;
  final bool significant;
  final String? drone;
  final double? altitude;
  final String framePath;
  final String boxPath;
  final String? maskPath;
  final String? clipDir; // shark_frames/<stem>_<id> when its meta.json exists
  final String? legacyClipPath; // tracking_gifs/<base>_<id>.mp4|gif for pre-Flutter runs
  final String? sidecarDir; // shark_frames/<video>_<id> if it exists (overlay for legacy clips)

  bool get lowConfidence => confidence < lowConfidenceThreshold;
  String get key => '$experimentId|$videoName|$csvName|$trackId';
}

class ClipFrame {
  ClipFrame({required this.path, this.cx, this.cy, this.w, this.h, this.conf, this.lengthFt, this.tMs});
  final String path;
  final double? cx, cy, w, h; // normalized (0-1) centre/size, null when the frame has no box
  final double? conf;
  final double? lengthFt;
  final double? tMs;
  bool get hasBox => cx != null && cy != null && w != null && h != null;
}

class Clip {
  Clip({required this.frameWidth, required this.frameHeight, required this.longestIndex, required this.frames});
  final int frameWidth;
  final int frameHeight;
  final int? longestIndex;
  final List<ClipFrame> frames;
}

class ResultsStore {
  ResultsStore._();
  static final ResultsStore instance = ResultsStore._();

  String get resultsDir => Paths.resultsDir;

  /// Newest first. Only folders named MMddyyyy_HHmmss whose detection_results/ holds a CSV.
  List<Experiment> experiments() {
    final root = Directory(resultsDir);
    if (!root.existsSync()) return [];
    final names = <String>[];
    for (final e in root.listSync()) {
      if (e is! Directory) continue;
      final name = p.basename(e.path);
      if (parseExperimentDate(name) == null) continue;
      if (!validateExperimentFolder(e.path)) continue;
      names.add(name);
    }
    names.sort((a, b) => parseExperimentDate(b)!.compareTo(parseExperimentDate(a)!));
    return names.map(experiment).toList();
  }

  Experiment experiment(String id) {
    final dir = p.join(resultsDir, id);
    var videos = 0, detections = 0;
    for (final csv in _csvFiles(dir)) {
      videos++;
      final t = CsvTable.read(csv.path);
      if (t != null) detections += t.rows.length;
    }
    return Experiment(
      id: id,
      dir: dir,
      dateText: formatExperimentDate(id),
      videos: videos,
      detections: detections,
      note: note(id),
    );
  }

  List<File> _csvFiles(String dir) {
    final det = Directory(p.join(dir, 'detection_results'));
    if (!det.existsSync()) return [];
    final files = det.listSync().whereType<File>().where((f) => f.path.toLowerCase().endsWith('.csv')).toList();
    files.sort((a, b) => a.path.compareTo(b.path));
    return files;
  }

  /// get_experiment_video_names: tracking_gifs names, else the CSV names.
  List<String> videoNames(String dir) {
    final names = <String>{};
    final gifs = Directory(p.join(dir, 'tracking_gifs'));
    if (gifs.existsSync()) {
      for (final f in gifs.listSync().whereType<File>()) {
        final n = p.basename(f.path);
        final lower = n.toLowerCase();
        if (!(lower.endsWith('.mp4') || lower.endsWith('.gif'))) continue;
        final i = n.lastIndexOf('_');
        names.add(i > 0 ? n.substring(0, i) : p.basenameWithoutExtension(n));
      }
    }
    if (names.isEmpty) {
      for (final f in _csvFiles(dir)) {
        final n = p.basename(f.path);
        names.add(n.substring(0, n.length - 4));
      }
    }
    final out = names.toList()..sort();
    return out;
  }

  String notePath(String id) => p.join(resultsDir, id, 'experiment_note.txt');

  /// read_experiment_note: the file, else the video names.
  String note(String id) {
    final f = File(notePath(id));
    if (f.existsSync()) return f.readAsStringSync().trim();
    return videoNames(p.join(resultsDir, id)).join(', ');
  }

  void setNote(String id, String text) {
    final f = File(notePath(id));
    final t = text.trim();
    if (t.isNotEmpty) {
      f.writeAsStringSync(t);
    } else if (f.existsSync()) {
      f.writeAsStringSync('');
    }
  }

  /// One TrackRow per CSV row across every detection_results/*.csv of the experiment.
  List<TrackRow> tracks(String id) {
    final out = <TrackRow>[];
    final dir = p.join(resultsDir, id);
    for (final csv in _csvFiles(dir)) {
      final t = CsvTable.read(csv.path);
      if (t == null) continue;
      final csvName = p.basename(csv.path);
      final videoBase = csvName.substring(0, csvName.length - 4); // "DJI_0033.MP4"
      final stem = p.basenameWithoutExtension(videoBase);
      for (final row in t.rows) {
        final trackId = int.tryParse(t.cell(row, 'Track Id').trim());
        if (trackId == null) continue;
        final videoName = t.cell(row, 'video_name');
        // Show the timestamp of the frame the LENGTH was measured on; legacy CSVs only
        // have the highest-confidence timestamp.
        var ts = t.cell(row, 'Longest Length Timestamp');
        if (csvValueIsEmpty(ts)) ts = t.cell(row, 'Highest Conf Timestamp');
        final conf = csvDouble(t.cell(row, 'Confidence of Longest Length'));
        final hcl = csvDouble(t.cell(row, 'Highest Confidence Length'));
        // 'Length (ft)' already resolves manual > SAM; fall back for legacy CSVs.
        final canonical = t.cell(row, 'Length (ft)');
        final manual = t.cell(row, 'manual_length_ft');
        final length = !csvValueIsEmpty(canonical)
            ? csvDouble(canonical)
            : (!csvValueIsEmpty(manual) ? csvDouble(manual) : hcl);
        final label = t.cell(row, 'Label');
        final drone = t.cell(row, 'Drone');
        final alt = t.cell(row, 'Altitude');
        final imageStem = '${videoBase}_$trackId.jpg';
        final maskPath = p.join(dir, 'masks', imageStem);
        // encode_track_clips names it <video.ext>_<id>; the C++ core writes <stem>_<id>.
        final clipDir = [
          p.join(dir, 'shark_frames', '${videoBase}_$trackId'),
          p.join(dir, 'shark_frames', '${stem}_$trackId'),
        ].firstWhere((d) => File(p.join(d, 'meta.json')).existsSync(),
            orElse: () => '');
        String? legacy;
        for (final cand in [
          p.join(dir, 'tracking_gifs', '${videoBase}_$trackId.mp4'),
          p.join(dir, 'tracking_gifs', '${videoBase}_$trackId.gif'),
          p.join(dir, 'tracking_gifs', '${stem}_$trackId.mp4'),
          p.join(dir, 'tracking_gifs', '${stem}_$trackId.gif'),
        ]) {
          if (File(cand).existsSync()) {
            legacy = cand;
            break;
          }
        }
        out.add(TrackRow(
          experimentId: id,
          csvPath: csv.path,
          csvName: csvName,
          videoName: videoName.isEmpty ? videoBase : videoName,
          videoBase: videoBase,
          trackId: trackId,
          timeText: csvValueIsEmpty(ts) ? '' : ts.trim(),
          confidence: conf,
          lengthFt: length,
          label: label.isEmpty ? 'Shark' : label,
          significant: t.cell(row, 'Meets Thresholds').trim().toLowerCase() == 'true',
          drone: csvValueIsEmpty(drone) ? null : drone,
          altitude: csvValueIsEmpty(alt) ? null : double.tryParse(alt.trim()),
          framePath: p.join(dir, 'frames', imageStem),
          boxPath: p.join(dir, 'bounding_boxes', imageStem),
          maskPath: File(maskPath).existsSync() ? maskPath : null,
          clipDir: clipDir.isEmpty ? null : clipDir,
          legacyClipPath: legacy,
          sidecarDir: [
            p.join(dir, 'shark_frames', '${videoBase}_$trackId'),
            p.join(dir, 'shark_frames', '${stem}_$trackId'),
          ].where((d) => Directory(d).existsSync()).firstOrNull,
        ));
      }
    }
    return out;
  }

  /// Legacy boxes.json (pre-YOLO experiments): pixel boxes in clip-frame coordinates.
  /// Returns (boxes as [cx, cy, w, h, conf?] or null per frame, longest_index).
  (List<List<double>?>, int?)? legacyBoxes(String clipDir) {
    final f = File(p.join(clipDir, 'boxes.json'));
    if (!f.existsSync()) return null;
    try {
      final data = jsonDecode(f.readAsStringSync()) as Map<String, dynamic>;
      final boxes = <List<double>?>[];
      for (final b in (data['boxes'] as List? ?? const [])) {
        if (b is Map) {
          boxes.add([
            (b['x'] as num).toDouble(),
            (b['y'] as num).toDouble(),
            (b['w'] as num).toDouble(),
            (b['h'] as num).toDouble(),
            ((b['conf'] as num?) ?? -1).toDouble(),
          ]);
        } else {
          boxes.add(null);
        }
      }
      final li = data['longest_index'];
      return (boxes, li is num ? li.toInt() : null);
    } catch (_) {
      return null;
    }
  }

  /// A clip built from frames decoded out of a legacy tracking_gifs/*.mp4, with the overlay
  /// from the track's shark_frames sidecar (YOLO labels or boxes.json) when there is one.
  Clip clipFromFrames(List<String> framePaths, int frameWidth, int frameHeight, String? sidecarDir) {
    final sidecar = sidecarDir == null ? null : loadClip(sidecarDir);
    if (sidecar != null && sidecar.frames.length == framePaths.length) {
      return Clip(
        frameWidth: frameWidth,
        frameHeight: frameHeight,
        longestIndex: sidecar.longestIndex,
        frames: [
          for (var i = 0; i < framePaths.length; i++)
            ClipFrame(
              path: framePaths[i],
              cx: sidecar.frames[i].cx,
              cy: sidecar.frames[i].cy,
              w: sidecar.frames[i].w,
              h: sidecar.frames[i].h,
              conf: sidecar.frames[i].conf,
              lengthFt: sidecar.frames[i].lengthFt,
              tMs: sidecar.frames[i].tMs,
            ),
        ],
      );
    }
    final legacy = sidecarDir == null ? null : legacyBoxes(sidecarDir);
    final frames = <ClipFrame>[];
    for (var i = 0; i < framePaths.length; i++) {
      final b = legacy != null && i < legacy.$1.length ? legacy.$1[i] : null;
      frames.add(b == null || frameWidth <= 0 || frameHeight <= 0
          ? ClipFrame(path: framePaths[i])
          : ClipFrame(
              path: framePaths[i],
              cx: b[0] / frameWidth,
              cy: b[1] / frameHeight,
              w: b[2] / frameWidth,
              h: b[3] / frameHeight,
              conf: b[4] < 0 ? null : b[4],
            ));
    }
    return Clip(frameWidth: frameWidth, frameHeight: frameHeight, longestIndex: legacy?.$2, frames: frames);
  }

  /// The review clip: shark_frames/<video>_<id>/frame_NNNN.jpg + .txt (YOLO) + meta.json.
  Clip? loadClip(String clipDir) {
    final metaFile = File(p.join(clipDir, 'meta.json'));
    if (!metaFile.existsSync()) return null;
    Map<String, dynamic> meta;
    try {
      meta = jsonDecode(metaFile.readAsStringSync()) as Map<String, dynamic>;
    } catch (_) {
      return null;
    }
    final fw = (meta['frame_width'] as num?)?.toInt() ?? 0;
    final fh = (meta['frame_height'] as num?)?.toInt() ?? 0;
    final metaFrames = (meta['frames'] as List?) ?? const [];
    final names = Directory(clipDir)
        .listSync()
        .whereType<File>()
        .map((f) => p.basename(f.path))
        .where((n) => n.startsWith('frame_') && n.toLowerCase().endsWith('.jpg'))
        .toList()
      ..sort();
    final frames = <ClipFrame>[];
    for (var i = 0; i < names.length; i++) {
      final name = names[i];
      final txt = File(p.join(clipDir, '${p.basenameWithoutExtension(name)}.txt'));
      double? cx, cy, w, h;
      if (txt.existsSync()) {
        final parts = txt.readAsStringSync().trim().split(RegExp(r'\s+'));
        if (parts.length >= 5) {
          cx = double.tryParse(parts[1]);
          cy = double.tryParse(parts[2]);
          w = double.tryParse(parts[3]);
          h = double.tryParse(parts[4]);
        }
      }
      final fm = i < metaFrames.length && metaFrames[i] is Map ? metaFrames[i] as Map : null;
      frames.add(ClipFrame(
        path: p.join(clipDir, name),
        cx: cx,
        cy: cy,
        w: w,
        h: h,
        conf: (fm?['conf'] as num?)?.toDouble(),
        lengthFt: (fm?['length'] as num?)?.toDouble(),
        tMs: (fm?['t_ms'] as num?)?.toDouble(),
      ));
    }
    final li = meta['longest_index'];
    return Clip(frameWidth: fw, frameHeight: fh, longestIndex: li is num ? li.toInt() : null, frames: frames);
  }

  /// Rewrites only the 'Label' column of the matching row. Returns null or an error.
  String? setLabel(String csvPath, int trackId, String label) {
    final t = CsvTable.read(csvPath);
    if (t == null) return 'Missing CSV: $csvPath';
    final cId = t.col('Track Id');
    if (cId < 0 || t.col('Label') < 0) return 'CSV missing columns in $csvPath';
    final cLabel = t.ensureColumn('Label');
    var found = false;
    for (final row in t.rows) {
      if (int.tryParse(t.at(row, cId).trim()) != trackId) continue;
      while (row.length < t.header.length) {
        row.add('');
      }
      row[cLabel] = label;
      found = true;
    }
    if (!found) return 'Track $trackId not found in $csvPath';
    try {
      t.write(csvPath);
    } catch (e) {
      return 'Could not write $csvPath: $e';
    }
    return null;
  }

  /// Writes manual_length_px / manual_length_ft and re-resolves 'Length (ft)' (manual > SAM).
  String? setManualLength(String csvPath, int trackId, double px, double? ft) {
    final t = CsvTable.read(csvPath);
    if (t == null) return 'CSV not found: $csvPath';
    final cId = t.col('Track Id');
    final cPx = t.ensureColumn('manual_length_px');
    final cFt = t.ensureColumn('manual_length_ft');
    final cLen = t.ensureColumn('Length (ft)');
    final cHcl = t.col('Highest Confidence Length');
    var found = false;
    for (final row in t.rows) {
      if (int.tryParse(t.at(row, cId).trim()) != trackId) continue;
      row[cPx] = px.toStringAsFixed(2);
      row[cFt] = ft != null ? ft.toStringAsFixed(4) : '';
      if (ft != null) {
        row[cLen] = ft.toStringAsFixed(4);
      } else if (cHcl >= 0) {
        row[cLen] = t.at(row, cHcl);
      }
      found = true;
    }
    if (!found) return 'Track $trackId not found in $csvPath';
    try {
      t.write(csvPath);
    } catch (e) {
      return 'Could not write $csvPath: $e';
    }
    return null;
  }

  /// delete_track: removes the track's images/clip and CSV row; deletes the CSV when it was
  /// the video's last row and the whole experiment when it was the last track overall.
  /// Returns null or an error.
  String? deleteTrack(String experimentId, String csvName, int trackId) {
    final dir = p.join(resultsDir, experimentId);
    final videoBase = csvName.substring(0, csvName.length - 4);
    final stem = p.basenameWithoutExtension(videoBase);

    // Only wipe the experiment when we're certain this is the last track across every video.
    var total = 0;
    var reliable = true;
    for (final csv in _csvFiles(dir)) {
      final t = CsvTable.read(csv.path);
      if (t == null) {
        reliable = false;
      } else {
        total += t.rows.length;
      }
    }
    if (reliable && total == 1) {
      try {
        Directory(dir).deleteSync(recursive: true);
        return null;
      } catch (e) {
        return 'Error deleting experiment directory $dir: $e';
      }
    }

    for (final sub in ['bounding_boxes', 'frames', 'masks', 'tracking_gifs']) {
      final d = Directory(p.join(dir, sub));
      if (!d.existsSync()) continue;
      for (final f in d.listSync().whereType<File>()) {
        final n = p.basename(f.path);
        if (n.startsWith('${videoBase}_$trackId.') || n.startsWith('${stem}_$trackId.')) {
          try {
            f.deleteSync();
          } catch (_) {}
        }
      }
    }
    for (final name in ['${videoBase}_$trackId', '${stem}_$trackId']) {
      final clip = Directory(p.join(dir, 'shark_frames', name));
      if (clip.existsSync()) {
        try {
          clip.deleteSync(recursive: true);
        } catch (_) {}
      }
    }

    final csvPath = p.join(dir, 'detection_results', csvName);
    final t = CsvTable.read(csvPath);
    if (t != null) {
      final cId = t.col('Track Id');
      t.rows.removeWhere((r) => int.tryParse(t.at(r, cId).trim()) == trackId);
      try {
        if (t.rows.isEmpty) {
          File(csvPath).deleteSync(); // last detection for this video
        } else {
          t.write(csvPath);
        }
      } catch (e) {
        return 'Error updating CSV $csvPath: $e';
      }
    }
    return null;
  }

  bool deleteExperiment(String id) {
    try {
      Directory(p.join(resultsDir, id)).deleteSync(recursive: true);
      return true;
    } catch (_) {
      return false;
    }
  }

  /// HistoricalExperimentsPage.on_export: concatenates every CSV of the chosen experiments
  /// with experiment_folder / csv_source provenance columns first. Returns an error or null.
  String? exportCombinedCsv(List<String> ids, bool sharksOnly, String outPath) {
    final (csv, err) = combinedCsv(ids, sharksOnly);
    if (err != null) return err;
    try {
      File(outPath).writeAsStringSync(csv!);
    } catch (e) {
      return 'Failed to save combined CSV: $e';
    }
    return null;
  }

  /// The combined CSV text (or an error), for save dialogs that take the bytes.
  (String?, String?) combinedCsv(List<String> ids, bool sharksOnly) {
    final sb = StringBuffer();
    var header = <String>[];
    var any = false;
    for (final id in ids) {
      for (final csv in _csvFiles(p.join(resultsDir, id))) {
        final t = CsvTable.read(csv.path);
        if (t == null) continue;
        any = true;
        if (header.isEmpty) {
          header = ['experiment_folder', 'csv_source', ...t.header];
          sb.writeln(header.map(CsvTable.escape).join(','));
        }
        final cLabel = t.col('Label');
        for (final r in t.rows) {
          if (sharksOnly && t.at(r, cLabel) != 'Shark') continue;
          final padded = List<String>.from(r);
          while (padded.length < t.header.length) {
            padded.add('');
          }
          sb.writeln([id, p.basename(csv.path), ...padded].map(CsvTable.escape).join(','));
        }
      }
    }
    if (!any) return (null, 'No CSV files were found in the selected experiments\' detection_results folders.');
    return (sb.toString(), null);
  }

  /// count_tracks_in_experiment_dir
  int countTracks(String dir) {
    var n = 0;
    for (final csv in _csvFiles(dir)) {
      n += CsvTable.read(csv.path)?.rows.length ?? 0;
    }
    return n;
  }
}
