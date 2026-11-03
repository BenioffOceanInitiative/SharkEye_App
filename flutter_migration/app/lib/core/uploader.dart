// Cloud upload (UploadThread + add_experiment_to_zip): zips an experiment's upload folders
// with images downscaled to <=1080p and POSTs it as multipart/form-data to the Cloud
// Function. Zipping runs in a background isolate; the POST is async.
import 'dart:io';
import 'dart:isolate';

import 'package:archive/archive.dart';
import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;
import 'package:image/image.dart' as img;
import 'package:path/path.dart' as p;

import 'csv.dart';

const uploadApiUrl = 'https://us-central1-sharkeye-329715.cloudfunctions.net/sharkeye-app-upload';

/// bounding_boxes/ is intentionally excluded (reconstructable from the YOLO label + CSV).
const uploadFolders = ['detection_results', 'false_positives', 'frames', 'masks', 'shark_frames'];
const uploadImageMaxW = 1920;
const uploadImageMaxH = 1080;

class UploadOutcome {
  const UploadOutcome(this.experimentDir, this.ok, this.message);
  final String experimentDir;
  final bool ok;
  final String message;
}

class Uploader extends ChangeNotifier {
  Uploader._();
  static final Uploader instance = Uploader._();

  bool _busy = false;
  String _status = '';
  bool get busy => _busy;
  String get status => _status;

  void _setStatus(String s) {
    _status = s;
    notifyListeners();
  }

  /// Uploads each experiment in turn (one zip per experiment, like the Python threads).
  Future<List<UploadOutcome>> uploadAll(List<String> experimentDirs) async {
    final out = <UploadOutcome>[];
    _busy = true;
    notifyListeners();
    try {
      for (final dir in experimentDirs) {
        out.add(await uploadExperiment(dir));
      }
    } finally {
      _busy = false;
      _setStatus('');
    }
    return out;
  }

  Future<UploadOutcome> uploadExperiment(String experimentDir) async {
    final name = p.basename(experimentDir);
    final zipName = '$name.zip';
    debugPrint("[upload] Zipping experiment '$experimentDir' -> $zipName");
    _setStatus('Zipping $name…');
    try {
      final result = await Isolate.run(() => buildExperimentZip(experimentDir));
      if (result.fileCount == 0) {
        return UploadOutcome(experimentDir, false, 'Nothing to upload in $experimentDir');
      }
      debugPrint('[upload] $zipName: ${result.fileCount} file(s), '
          '${(result.bytes.length / 1024).toStringAsFixed(1)} KB; POST -> $uploadApiUrl');
      _setStatus('Uploading $name (${result.fileCount} files, ${result.bytes.length ~/ 1024} KB)…');
      final req = http.MultipartRequest('POST', Uri.parse(uploadApiUrl));
      req.files.add(http.MultipartFile.fromBytes('file', result.bytes, filename: zipName));
      final resp = await http.Response.fromStream(await req.send());
      if (resp.statusCode < 200 || resp.statusCode >= 300) {
        final msg = 'Upload failed: HTTP ${resp.statusCode} ${resp.reasonPhrase ?? ''}'.trim();
        debugPrint('[upload] $zipName: FAILED ($msg)');
        return UploadOutcome(experimentDir, false, msg);
      }
      debugPrint('[upload] $zipName: SUCCESS (HTTP ${resp.statusCode})');
      return UploadOutcome(experimentDir, true, 'Folder uploaded successfully');
    } on http.ClientException catch (e) {
      debugPrint('[upload] $zipName: FAILED (request error): $e');
      return UploadOutcome(experimentDir, false, 'Upload failed: $e');
    } on SocketException catch (e) {
      debugPrint('[upload] $zipName: FAILED (request error): $e');
      return UploadOutcome(experimentDir, false, 'Upload failed: $e');
    } catch (e) {
      debugPrint('[upload] $zipName: FAILED (unexpected error): $e');
      return UploadOutcome(experimentDir, false, 'An unexpected error occurred: $e');
    }
  }
}

class ZipResult {
  const ZipResult(this.bytes, this.fileCount);
  final Uint8List bytes;
  final int fileCount;
}

/// label_to_yolo_class: Shark -> 0, Kelp -> 1, everything else -> 2.
int labelToYoloClass(String? label) {
  final k = (label ?? '').trim().toLowerCase();
  if (k == 'shark') return 0;
  if (k == 'kelp') return 1;
  return 2;
}

/// refresh_yolo_labels_from_csv: bake the reviewer's corrected labels into the class column
/// of every frame_*.txt before upload (geometry untouched). Best-effort per track.
void refreshYoloLabelsFromCsv(String experimentDir) {
  final det = Directory(p.join(experimentDir, 'detection_results'));
  final framesRoot = Directory(p.join(experimentDir, 'shark_frames'));
  if (!det.existsSync() || !framesRoot.existsSync()) return;
  for (final csv in det.listSync().whereType<File>()) {
    if (!csv.path.toLowerCase().endsWith('.csv')) continue;
    final t = CsvTable.read(csv.path);
    if (t == null) continue;
    final videoBase = p.basename(csv.path);
    final base = videoBase.substring(0, videoBase.length - 4); // "DJI_0033.MP4"
    final stem = p.basenameWithoutExtension(base);
    for (final row in t.rows) {
      final trackId = t.cell(row, 'Track Id').trim();
      if (trackId.isEmpty) continue;
      final cls = labelToYoloClass(t.cell(row, 'Label'));
      for (final dirName in ['${base}_$trackId', '${stem}_$trackId']) {
        final trackDir = Directory(p.join(framesRoot.path, dirName));
        if (!trackDir.existsSync()) continue;
        for (final f in trackDir.listSync().whereType<File>()) {
          if (!f.path.endsWith('.txt')) continue;
          try {
            final line = f.readAsStringSync().trim();
            if (line.isEmpty) continue; // negative frame — no box to reclass
            final parts = line.split(RegExp(r'\s+'));
            parts[0] = '$cls';
            f.writeAsStringSync('${parts.join(' ')}\n');
          } catch (_) {}
        }
      }
    }
  }
}

/// _downscale_image_bytes: JPEG bytes scaled to fit 1920x1080 (quality 90), or null on
/// failure so the caller ships the file verbatim. Images already within bounds are passed
/// through unchanged (same pixels, no re-encode).
Uint8List? downscaleImageBytes(Uint8List data, String path) {
  try {
    final lower = path.toLowerCase();
    img.Image? decoded;
    if (lower.endsWith('.jpg') || lower.endsWith('.jpeg')) {
      final info = img.JpegDecoder().startDecode(data);
      if (info != null && info.width <= uploadImageMaxW && info.height <= uploadImageMaxH) return data;
      decoded = img.decodeJpg(data);
    } else {
      decoded = img.decodeImage(data);
    }
    if (decoded == null) return null;
    final w = decoded.width, h = decoded.height;
    final scale = [uploadImageMaxW / w, uploadImageMaxH / h, 1.0].reduce((a, b) => a < b ? a : b);
    var out = decoded;
    if (scale < 1.0) {
      out = img.copyResize(decoded,
          width: (w * scale).round().clamp(1, w),
          height: (h * scale).round().clamp(1, h),
          interpolation: img.Interpolation.average);
    }
    return img.encodeJpg(out, quality: 90);
  } catch (_) {
    return null;
  }
}

/// add_experiment_to_zip over uploadFolders; runs in an isolate.
ZipResult buildExperimentZip(String experimentDir) {
  refreshYoloLabelsFromCsv(experimentDir);
  final archive = Archive();
  var count = 0;
  for (final folder in uploadFolders) {
    final dir = Directory(p.join(experimentDir, folder));
    if (!dir.existsSync()) continue;
    for (final f in dir.listSync(recursive: true).whereType<File>()) {
      final arcname = p.relative(f.path, from: experimentDir).replaceAll('\\', '/');
      final lower = f.path.toLowerCase();
      Uint8List data = f.readAsBytesSync();
      if (lower.endsWith('.jpg') || lower.endsWith('.jpeg') || lower.endsWith('.png')) {
        data = downscaleImageBytes(data, f.path) ?? data;
      }
      archive.addFile(ArchiveFile.bytes(arcname, data));
      count++;
    }
  }
  final bytes = ZipEncoder().encodeBytes(archive);
  return ZipResult(bytes, count);
}
