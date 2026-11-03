// Startup network tasks (VersionCheckThread, DocsSyncThread) and the Report-a-Problem
// submission, all against the `sign-up` Cloud Function.
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart' show AssetManifest, rootBundle;
import 'package:http/http.dart' as http;
import 'package:path/path.dart' as p;

import 'paths.dart';

/// Cloud Function that serves version checks + build downloads (same endpoint the model
/// download uses). `?request=check_version` compares commits; `?request=check_docs` syncs
/// help docs in-app; the default request (`?user_os=<os>`) redirects to a signed URL for
/// the latest build.
const updateEndpoint = 'https://us-central1-sharkeye-329715.cloudfunctions.net/sign-up';
const feedbackEndpoint = '$updateEndpoint?request=report_feedback';
const feedbackMaxChars = 750;

class BuildInfo {
  const BuildInfo({required this.os, required this.commit, this.committedAt});
  final String os;
  final String commit;
  final String? committedAt;

  /// version.json written by the build (os/commit/committed_at); null for dev runs.
  static BuildInfo? read() {
    final f = Paths.versionJson;
    if (f == null) return null;
    try {
      final data = jsonDecode(f.readAsStringSync());
      if (data is Map && (data['commit'] ?? '').toString().isNotEmpty && (data['os'] ?? '').toString().isNotEmpty) {
        return BuildInfo(os: data['os'].toString(), commit: data['commit'].toString(), committedAt: data['committed_at']?.toString());
      }
    } catch (_) {}
    return null;
  }
}

/// Best-effort commit SHA: bundled version.json, then env, then git HEAD (dev tree).
Future<String> currentCommitHash() async {
  final info = BuildInfo.read();
  if (info != null) return info.commit;
  final env = Platform.environment['GITHUB_SHA']?.trim() ?? '';
  if (env.isNotEmpty) return env;
  final root = Paths.repoRoot;
  if (root != null) {
    try {
      final r = await Process.run('git', ['rev-parse', 'HEAD'], workingDirectory: root);
      if (r.exitCode == 0) return (r.stdout as String).trim();
    } catch (_) {}
  }
  return '';
}

class UpdateCheckResult {
  const UpdateCheckResult({required this.updateAvailable, required this.osKey, this.error});
  final bool updateAvailable;
  final String osKey;
  final String? error;
}

/// Ask the Cloud Function whether the running build is the latest for its OS. Returns null
/// when there is nothing to compare (dev run / unstamped build).
Future<UpdateCheckResult?> checkForUpdate() async {
  final info = BuildInfo.read();
  if (info == null) return null;
  try {
    final uri = Uri.parse(updateEndpoint).replace(queryParameters: {
      'request': 'check_version',
      'user_os': info.os,
      'latest_commit': info.commit,
    });
    final resp = await http.get(uri).timeout(const Duration(seconds: 10));
    if (resp.statusCode < 200 || resp.statusCode >= 300) throw HttpException('HTTP ${resp.statusCode}');
    final upToDate = jsonDecode(resp.body) == true;
    return UpdateCheckResult(updateAvailable: !upToDate, osKey: info.os);
  } catch (e) {
    return UpdateCheckResult(updateAvailable: false, osKey: info.os, error: e.toString());
  }
}

String buildDownloadUrl(String osKey) => '$updateEndpoint?user_os=$osKey';

// ---- help docs --------------------------------------------------------------------------

/// Seeds <app data>/docs from the bundled assets when the guide is missing (bundled builds;
/// dev runs use the repo docs/ directly).
Future<void> ensureBundledDocs() async {
  if (Paths.isDevTree) return;
  final dir = Paths.docsDir;
  final guide = File(p.join(dir, 'USER_GUIDE_VISUAL.md'));
  if (guide.existsSync()) return;
  try {
    // AssetManifest.json is no longer generated; the binary manifest is read via this API.
    final manifest = await AssetManifest.loadFromAssetBundle(rootBundle);
    for (final key in manifest.listAssets().where((k) => k.startsWith('assets/docs/'))) {
      final rel = key.substring('assets/docs/'.length);
      final dest = File(p.join(dir, rel));
      dest.parent.createSync(recursive: true);
      final data = await rootBundle.load(key);
      dest.writeAsBytesSync(data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes));
    }
  } catch (e) {
    debugPrint('[docs] could not seed bundled docs: $e');
  }
}

bool localHelpDocsPresent(String docsDir) {
  final guide = File(p.join(docsDir, 'USER_GUIDE_VISUAL.md'));
  final images = Directory(p.join(docsDir, 'images'));
  if (!guide.existsSync() || !images.existsSync()) return false;
  return images.listSync().any((e) => e is File);
}

int readLocalDocVersion(String docsDir) {
  try {
    final data = jsonDecode(File(p.join(docsDir, 'docs_version.json')).readAsStringSync());
    return int.tryParse('${data['doc_version']}') ?? 0;
  } catch (_) {
    return 0;
  }
}

void writeLocalDocVersion(String docsDir, int version) {
  File(p.join(docsDir, 'docs_version.json')).writeAsStringSync('${const JsonEncoder.withIndent('  ').convert({'doc_version': version})}\n');
}

class DocsSyncResult {
  const DocsSyncResult(this.updated, [this.error]);
  final bool updated;
  final String? error;
}

/// Compare the local help-docs version to the cloud and download updates in-app.
Future<DocsSyncResult> syncHelpDocs() async {
  try {
    final docsDir = Paths.docsDir;
    final params = localHelpDocsPresent(docsDir)
        ? {'request': 'check_docs', 'doc_version': '${readLocalDocVersion(docsDir)}'}
        : {'request': 'request_latest'};
    final resp = await http.get(Uri.parse(updateEndpoint).replace(queryParameters: params)).timeout(const Duration(seconds: 15));
    if (resp.statusCode < 200 || resp.statusCode >= 300) throw HttpException('HTTP ${resp.statusCode}');
    final payload = jsonDecode(resp.body);
    if (payload is! Map) throw const FormatException('Unexpected check_docs response shape');
    if (payload['up_to_date'] == true) return const DocsSyncResult(false);
    final files = payload['files'];
    final latest = payload['doc_version'];
    if (files is! Map || files.isEmpty || latest == null) {
      throw const FormatException('check_docs response missing files or doc_version');
    }
    for (final entry in files.entries) {
      var rel = entry.key.toString().replaceAll('\\', '/');
      while (rel.startsWith('/')) {
        rel = rel.substring(1);
      }
      if (rel.split('/').contains('..')) throw FormatException('Invalid docs path: $rel');
      final dest = File(p.joinAll([docsDir, ...rel.split('/')]));
      dest.parent.createSync(recursive: true);
      final fr = await http.get(Uri.parse(entry.value.toString())).timeout(const Duration(seconds: 60));
      if (fr.statusCode < 200 || fr.statusCode >= 300) throw HttpException('HTTP ${fr.statusCode} for $rel');
      final tmp = File('${dest.path}.tmp');
      tmp.writeAsBytesSync(fr.bodyBytes);
      tmp.renameSync(dest.path);
    }
    writeLocalDocVersion(docsDir, int.tryParse('$latest') ?? 0);
    return const DocsSyncResult(true);
  } catch (e) {
    return DocsSyncResult(false, e.toString());
  }
}

// ---- feedback ---------------------------------------------------------------------------

Future<Map<String, dynamic>> buildFeedbackPayload(String name, String email, String feedback) async => {
      'name': name,
      'email': email,
      'feedback': feedback,
      'commit_hash': await currentCommitHash(),
      'help_docs_version': readLocalDocVersion(Paths.docsDir),
    };

/// POST the feedback JSON to the Cloud Function. Throws on failure.
Future<void> submitFeedback(Map<String, dynamic> payload) async {
  final resp = await http
      .post(Uri.parse(feedbackEndpoint), headers: {'Content-Type': 'application/json'}, body: jsonEncode(payload))
      .timeout(const Duration(seconds: 30));
  if (resp.statusCode < 200 || resp.statusCode >= 300) {
    throw HttpException('HTTP ${resp.statusCode} ${resp.reasonPhrase ?? ''}'.trim());
  }
}
