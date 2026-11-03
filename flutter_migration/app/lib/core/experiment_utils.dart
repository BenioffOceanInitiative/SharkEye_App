// Experiment folder naming/formatting helpers (sharkeye_app.format_experiment_date & co).
import 'dart:io';

import 'package:path/path.dart' as p;

/// Parses "MMddyyyy_HHmmss"; null when the name is not an experiment folder.
DateTime? parseExperimentDate(String name) {
  final re = RegExp(r'^(\d{2})(\d{2})(\d{4})_(\d{2})(\d{2})(\d{2})$');
  final m = re.firstMatch(name);
  if (m == null) return null;
  try {
    final dt = DateTime(int.parse(m[3]!), int.parse(m[1]!), int.parse(m[2]!), int.parse(m[4]!),
        int.parse(m[5]!), int.parse(m[6]!));
    // Reject rollovers like month 13.
    if (dt.month != int.parse(m[1]!) || dt.day != int.parse(m[2]!)) return null;
    return dt;
  } catch (_) {
    return null;
  }
}

String experimentFolderName(DateTime dt) {
  String two(int v) => v.toString().padLeft(2, '0');
  return '${two(dt.month)}${two(dt.day)}${dt.year}_${two(dt.hour)}${two(dt.minute)}${two(dt.second)}';
}

/// Folder name -> "YYYY/M/D hh:mm:ss AM" (format_experiment_date to_human=True).
String formatExperimentDate(String folder) {
  final dt = parseExperimentDate(folder);
  if (dt == null) return folder;
  final h12 = dt.hour % 12 == 0 ? 12 : dt.hour % 12;
  String two(int v) => v.toString().padLeft(2, '0');
  final ampm = dt.hour < 12 ? 'AM' : 'PM';
  return '${dt.year}/${dt.month}/${dt.day} ${two(h12)}:${two(dt.minute)}:${two(dt.second)} $ampm';
}

bool validateExperimentFolder(String dir) {
  final det = Directory(p.join(dir, 'detection_results'));
  if (!det.existsSync()) return false;
  return det.listSync().any((e) => e is File && e.path.toLowerCase().endsWith('.csv'));
}

/// sharkeye_app.format_time: "12.34 seconds" / "1 minute 5 seconds" / "3 minutes 7 seconds".
String formatElapsed(double seconds) {
  if (seconds < 60) return '${seconds.toStringAsFixed(2)} seconds';
  if (seconds < 120) return '1 minute ${(seconds % 60).round()} seconds';
  final minutes = seconds ~/ 60;
  final rem = (seconds % 60).floor();
  return '$minutes minutes $rem seconds';
}

/// "hh:mm:ss" for the processing dialog's timer label.
String formatClock(Duration d) {
  String two(int v) => v.toString().padLeft(2, '0');
  return '${two(d.inHours)}:${two(d.inMinutes % 60)}:${two(d.inSeconds % 60)}';
}
