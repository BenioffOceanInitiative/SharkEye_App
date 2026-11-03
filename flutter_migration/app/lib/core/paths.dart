// Resolves the results, models, docs and sample-data directories per platform
// (utility.get_results_dir / resource_path equivalents, same rules as qt_app/app/Paths.cpp).
import 'dart:io';

import 'package:flutter/foundation.dart' show visibleForTesting;
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

class Paths {
  Paths._();

  static String? _repoRoot;
  static bool _repoRootResolved = false;
  static String? _appData;

  /// Must be called once before any other accessor (needs the platform channel).
  static Future<void> init() async {
    if (_appData != null) return;
    Directory base;
    if (Platform.isIOS) {
      // Visible in the Files app (UIFileSharingEnabled + LSSupportsOpeningDocumentsInPlace).
      base = await getApplicationDocumentsDirectory();
    } else {
      base = await getApplicationSupportDirectory();
    }
    _appData = base.path;
    Directory(_appData!).createSync(recursive: true);
  }

  /// Dev hooks can name a file relative to the app data folder (iOS Documents), because the
  /// absolute container path isn't known when a --dart-define is compiled in.
  static String resolveDevPath(String path) => p.isAbsolute(path) ? path : p.join(_appData!, path);

  /// Walk up from the executable looking for the repo root (CLAUDE.md + flutter_migration/).
  /// Dev builds then use <repo>/results like the Python and Qt apps.
  static String? get repoRoot {
    if (_repoRootResolved) return _repoRoot;
    _repoRootResolved = true;
    final env = Platform.environment['SHARKEYE_REPO_ROOT'];
    if (env != null && env.isNotEmpty && Directory(env).existsSync()) {
      _repoRoot = env;
      return _repoRoot;
    }
    var dir = Directory(p.dirname(Platform.resolvedExecutable));
    for (var i = 0; i < 16; i++) {
      if (File(p.join(dir.path, 'CLAUDE.md')).existsSync() &&
          Directory(p.join(dir.path, 'flutter_migration')).existsSync()) {
        _repoRoot = dir.path;
        return _repoRoot;
      }
      final parent = dir.parent;
      if (parent.path == dir.path) break;
      dir = parent;
    }
    return null;
  }

  static bool get isDevTree => repoRoot != null;

  static String get appDataDir => _appData ?? Directory.systemTemp.path;

  /// macOS: <app>/Contents/Resources; iOS: the bundle; Windows/Linux: beside the exe.
  static String get bundleResourcesDir {
    final exeDir = p.dirname(Platform.resolvedExecutable);
    if (Platform.isMacOS) return p.normalize(p.join(exeDir, '..', 'Resources'));
    if (Platform.isIOS) return exeDir;
    return exeDir;
  }

  /// Tests point the results store at a temp dir.
  @visibleForTesting
  static String? resultsDirOverride;

  static String get resultsDir {
    final o = resultsDirOverride;
    if (o != null) return o;
    final root = repoRoot;
    final dir = root != null ? p.join(root, 'results') : p.join(appDataDir, 'results');
    Directory(dir).createSync(recursive: true);
    return dir;
  }

  /// Where yolo.onnx / sam_vit_b_{encoder,decoder}.onnx live.
  static String get modelsDir {
    final env = Platform.environment['SHARKEYE_MODELS_DIR'];
    if (env != null && env.isNotEmpty) return env;
    final bundled = p.join(bundleResourcesDir, 'models');
    if (File(p.join(bundled, 'yolo.onnx')).existsSync()) return bundled;
    final root = repoRoot;
    if (root != null && File(p.join(root, 'flutter_migration', 'models', 'yolo.onnx')).existsSync()) {
      return p.join(root, 'flutter_migration', 'models');
    }
    return p.join(appDataDir, 'models');
  }

  static bool get modelsPresent {
    final d = modelsDir;
    return File(p.join(d, 'yolo.onnx')).existsSync() &&
        File(p.join(d, 'sam_vit_b_encoder.onnx')).existsSync() &&
        File(p.join(d, 'sam_vit_b_decoder.onnx')).existsSync();
  }

  /// sample_data/example_footage.mp4 (repo or bundle), or null if absent. Used by the tutorial.
  static String? get sampleVideoPath {
    final root = repoRoot;
    if (root != null) {
      final f = p.join(root, 'sample_data', 'example_footage.mp4');
      if (File(f).existsSync()) return f;
    }
    final bundled = p.join(bundleResourcesDir, 'sample_data', 'example_footage.mp4');
    if (File(bundled).existsSync()) return bundled;
    return null;
  }

  /// sample_data/sample_results (seeded into the run folder when the tutorial finds nothing).
  static String? get sampleResultsPath {
    final root = repoRoot;
    if (root != null) {
      final d = p.join(root, 'sample_data', 'sample_results');
      if (Directory(d).existsSync()) return d;
    }
    final bundled = p.join(bundleResourcesDir, 'sample_data', 'sample_results');
    if (Directory(bundled).existsSync()) return bundled;
    return null;
  }

  /// Writable help-docs directory: the repo docs/ in dev, else <app data>/docs (seeded from
  /// the bundled assets on first use, then refreshed by the docs sync).
  static String get docsDir {
    final root = repoRoot;
    if (root != null) return p.join(root, 'docs');
    final dir = p.join(appDataDir, 'docs');
    Directory(dir).createSync(recursive: true);
    return dir;
  }

  static String get helpGuidePath => p.join(docsDir, 'USER_GUIDE_VISUAL.md');

  /// version.json written by the build (os/commit/committed_at); null for unstamped builds.
  static File? get versionJson {
    final candidates = <String>[
      p.join(bundleResourcesDir, 'version.json'),
      if (repoRoot != null) p.join(repoRoot!, 'version.json'),
    ];
    for (final c in candidates) {
      if (File(c).existsSync()) return File(c);
    }
    return null;
  }

  /// "macos_silicon" / "macos_intel" / "windows" — the Cloud Function's user_os keys.
  static String get osKey {
    if (Platform.isMacOS) {
      final arm = Platform.version.contains('arm64') || Platform.version.contains('arm');
      return arm ? 'macos_silicon' : 'macos_intel';
    }
    if (Platform.isWindows) return 'windows';
    if (Platform.isIOS) return 'ipados';
    return Platform.operatingSystem;
  }
}
