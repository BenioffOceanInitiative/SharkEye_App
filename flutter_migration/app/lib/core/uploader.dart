// Cloud upload (UploadThread + add_experiment_to_zip): zips an experiment's upload folders
// with images downscaled to <=1080p and POSTs it as multipart/form-data to the Cloud
// Function. Zipping runs in a background isolate; the zip is built on disk and streamed to the
// POST, because an experiment can be larger than the memory an iPad gives the app.
import 'dart:io';
import 'dart:isolate';

import 'package:archive/archive_io.dart';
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

  Future<UploadOutcome> uploadExperiment(String experimentDir, {@visibleForTesting Uri? url}) async {
    final name = p.basename(experimentDir);
    final zipName = '$name.zip';
    debugPrint("[upload] Zipping experiment '$experimentDir' -> $zipName");
    _setStatus('Zipping $name…');
    Directory? tempDir;
    try {
      tempDir = Directory.systemTemp.createTempSync('sharkeye_upload_');
      final zipPath = p.join(tempDir.path, zipName);
      final result = await Isolate.run(() => buildExperimentZip(experimentDir, zipPath));
      if (result.fileCount == 0) {
        return UploadOutcome(experimentDir, false, 'Nothing to upload in $experimentDir');
      }
      debugPrint('[upload] $zipName: ${result.fileCount} file(s), '
          '${(result.sizeBytes / 1024).toStringAsFixed(1)} KB; POST -> $uploadApiUrl');
      _setStatus('Uploading $name (${result.fileCount} files, ${result.sizeBytes ~/ 1024} KB)…');
      final req = http.MultipartRequest('POST', url ?? Uri.parse(uploadApiUrl));
      req.files.add(http.MultipartFile('file', File(zipPath).openRead(), result.sizeBytes, filename: zipName));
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
    } finally {
      try {
        tempDir?.deleteSync(recursive: true);
      } catch (_) {}
    }
  }
}

class ZipResult {
  const ZipResult(this.path, this.sizeBytes, this.fileCount);
  final String path;
  final int sizeBytes;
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

/// Pixel size from a JPEG's start-of-frame marker, or null if `head` doesn't contain one.
(int, int)? jpegSize(Uint8List head) {
  if (head.length < 4 || head[0] != 0xFF || head[1] != 0xD8) return null;
  var i = 2;
  while (i + 9 < head.length) {
    if (head[i] != 0xFF) return null;
    final marker = head[i + 1];
    if (marker == 0xFF) {
      i++; // padding before a marker
      continue;
    }
    final isStartOfFrame = marker >= 0xC0 && marker <= 0xCF && marker != 0xC4 && marker != 0xC8 && marker != 0xCC;
    if (isStartOfFrame) return ((head[i + 7] << 8) | head[i + 8], (head[i + 5] << 8) | head[i + 6]);
    i += 2 + ((head[i + 2] << 8) | head[i + 3]);
  }
  return null;
}

/// _downscale_image_bytes: the file as JPEG bytes scaled to fit 1920x1080 (quality 90), or null
/// when it should ship verbatim: already within bounds (same pixels, no re-encode) or unreadable.
/// Only images that really need scaling are read into memory, one at a time.
Uint8List? downscaledImage(File file) {
  try {
    final lower = file.path.toLowerCase();
    final isJpeg = lower.endsWith('.jpg') || lower.endsWith('.jpeg');
    if (isJpeg) {
      final raf = file.openSync();
      final Uint8List head;
      try {
        head = raf.readSync(64 * 1024);
      } finally {
        raf.closeSync();
      }
      final size = jpegSize(head);
      if (size != null && size.$1 <= uploadImageMaxW && size.$2 <= uploadImageMaxH) return null;
    }
    final data = file.readAsBytesSync();
    final decoded = isJpeg ? img.decodeJpg(data) : img.decodeImage(data);
    if (decoded == null) return null;
    final w = decoded.width, h = decoded.height;
    if (isJpeg && w <= uploadImageMaxW && h <= uploadImageMaxH) return null;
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

/// add_experiment_to_zip over uploadFolders; runs in an isolate. Files stream straight into the
/// zip on disk, so memory use doesn't grow with the size of the experiment.
Future<ZipResult> buildExperimentZip(String experimentDir, String zipPath) async {
  refreshYoloLabelsFromCsv(experimentDir);
  final encoder = ZipFileEncoder()..create(zipPath);
  var count = 0;
  try {
    for (final folder in uploadFolders) {
      final dir = Directory(p.join(experimentDir, folder));
      if (!dir.existsSync()) continue;
      for (final f in dir.listSync(recursive: true).whereType<File>()) {
        final arcname = p.relative(f.path, from: experimentDir).replaceAll('\\', '/');
        final lower = f.path.toLowerCase();
        final isImage = lower.endsWith('.jpg') || lower.endsWith('.jpeg') || lower.endsWith('.png');
        final scaled = isImage ? downscaledImage(f) : null;
        if (scaled != null) {
          encoder.addArchiveFile(ArchiveFile.bytes(arcname, scaled));
        } else {
          await encoder.addFile(f, arcname);
        }
        count++;
      }
    }
  } finally {
    await encoder.close();
  }
  return ZipResult(zipPath, File(zipPath).lengthSync(), count);
}
