import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:archive/archive_io.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:path/path.dart' as p;
import 'package:sharkeye/core/csv.dart';
import 'package:sharkeye/core/experiment_utils.dart';
import 'package:sharkeye/core/length_math.dart';
import 'package:sharkeye/core/paths.dart';
import 'package:sharkeye/core/results_store.dart';
import 'package:sharkeye/core/settings.dart';
import 'package:sharkeye/core/uploader.dart';
import 'package:sharkeye/ui/help_window.dart';

const header = 'video_name,Flight Location,Drone,Altitude,Track Id,Length (ft),Highest Conf Timestamp,'
    'Longest Length Timestamp,Highest Confidence,Average Confidence,Lowest Confidence,Longest Length,'
    'Highest Confidence Length,Number of Detections,Meets Thresholds,Confidence of Longest Length,Label,'
    'manual_length_px,manual_length_ft';

String row(int id, {String label = 'Shark', String len = '6.5', double conf = 0.9}) =>
    '/videos/DJI_0001.MP4,"Padaro, CA",Air 2S,40,$id,$len,00:02,00:04,0.95,0.9,0.5,9.1,8.0,20,True,$conf,$label,,';

void main() {
  late Directory tmp;
  final store = ResultsStore.instance;

  setUp(() {
    tmp = Directory.systemTemp.createTempSync('sharkeye_test');
    Paths.resultsDirOverride = tmp.path;
  });
  tearDown(() => tmp.deleteSync(recursive: true));

  /// An experiment laid out the way the Python app writes it (<video.ext>_<id> folders).
  String makeExperiment(String id, List<String> rows, {bool pythonNaming = true}) {
    final dir = p.join(tmp.path, id);
    Directory(p.join(dir, 'detection_results')).createSync(recursive: true);
    File(p.join(dir, 'detection_results', 'DJI_0001.MP4.csv')).writeAsStringSync('$header\n${rows.join('\n')}\n');
    for (final r in rows) {
      final tid = r.split(',')[5];
      for (final sub in ['frames', 'masks', 'bounding_boxes']) {
        Directory(p.join(dir, sub)).createSync(recursive: true);
        File(p.join(dir, sub, 'DJI_0001.MP4_$tid.jpg')).writeAsBytesSync([0]);
      }
      final clip = Directory(p.join(dir, 'shark_frames', pythonNaming ? 'DJI_0001.MP4_$tid' : 'DJI_0001_$tid'))..createSync(recursive: true);
      File(p.join(clip.path, 'frame_0000.jpg')).writeAsBytesSync([0]);
      File(p.join(clip.path, 'frame_0000.txt')).writeAsStringSync('0 0.5 0.25 0.1 0.05\n');
      File(p.join(clip.path, 'meta.json')).writeAsStringSync(jsonEncode({
        'frame_width': 1920,
        'frame_height': 1080,
        'longest_index': 0,
        'frames': [{'conf': 0.8, 'length': 7.0, 't_ms': 100.0}],
      }));
    }
    return dir;
  }

  test('CSV parse/serialize round-trips quotes, commas and newlines', () {
    const text = 'a,b,c\n"x, y","say ""hi""","multi\nline"\n1,,3\n';
    final t = CsvTable.parse(text);
    expect(t.header, ['a', 'b', 'c']);
    expect(t.rows[0], ['x, y', 'say "hi"', 'multi\nline']);
    expect(t.rows[1], ['1', '', '3']);
    expect(CsvTable.parse(t.serialize()).rows, t.rows);
  });

  test('experiment folder names and display strings match the Python app', () {
    expect(parseExperimentDate('10152026_132218'), DateTime(2026, 10, 15, 13, 22, 18));
    expect(parseExperimentDate('13152026_132218'), isNull);
    expect(parseExperimentDate('logs'), isNull);
    expect(formatExperimentDate('10152026_132218'), '2026/10/15 01:22:18 PM');
    expect(experimentFolderName(DateTime(2026, 1, 2, 3, 4, 5)), '01022026_030405');
    expect(formatElapsed(9.031), '9.03 seconds');
    expect(formatElapsed(75), '1 minute 15 seconds');
    expect(formatElapsed(185), '3 minutes 5 seconds');
  });

  test('experiments() lists valid runs newest first with counts and note', () {
    makeExperiment('01022026_090000', [row(1), row(2)]);
    makeExperiment('12312025_090000', [row(1)]);
    Directory(p.join(tmp.path, 'not_a_run')).createSync();
    Directory(p.join(tmp.path, '01032026_090000')).createSync(); // no CSV -> ignored
    File(p.join(tmp.path, '01022026_090000', 'experiment_note.txt')).writeAsStringSync('Padaro survey');
    final list = store.experiments();
    expect(list.map((e) => e.id), ['01022026_090000', '12312025_090000']);
    expect(list.first.display, '2026/1/2 09:00:00 AM (1 video, 2 detections) — Padaro survey');
    expect(list.last.note, 'DJI_0001.MP4'); // falls back to the video names
  });

  for (final python in [true, false]) {
    test('tracks() resolves clip dirs (${python ? 'Python' : 'C++ core'} naming) and loads the clip', () {
      makeExperiment('01022026_090000', [row(3, conf: 0.5)], pythonNaming: python);
      final rows = store.tracks('01022026_090000');
      expect(rows, hasLength(1));
      final r = rows.single;
      expect(r.trackId, 3);
      expect(r.lowConfidence, isTrue);
      expect(r.lengthFt, 6.5);
      expect(r.timeText, '00:04');
      expect(r.drone, 'Air 2S');
      expect(r.clipDir, isNotNull);
      final clip = store.loadClip(r.clipDir!)!;
      expect(clip.frames.single.hasBox, isTrue);
      expect(clip.frames.single.cx, 0.5);
      expect(clip.longestIndex, 0);
    });
  }

  test('setLabel / setManualLength edit only their columns', () {
    final dir = makeExperiment('01022026_090000', [row(1), row(2)]);
    final csv = p.join(dir, 'detection_results', 'DJI_0001.MP4.csv');
    expect(store.setLabel(csv, 2, 'Kelp'), isNull);
    expect(store.setManualLength(csv, 1, 120.5, 7.25), isNull);
    final t = CsvTable.read(csv)!;
    expect(t.cell(t.rows[1], 'Label'), 'Kelp');
    expect(t.cell(t.rows[0], 'Label'), 'Shark');
    expect(t.cell(t.rows[0], 'manual_length_px'), '120.50');
    expect(t.cell(t.rows[0], 'Length (ft)'), '7.2500');
    expect(t.cell(t.rows[0], 'Flight Location'), 'Padaro, CA');
    // Pixel-only correction falls back to the SAM length.
    expect(store.setManualLength(csv, 1, 99, null), isNull);
    expect(CsvTable.read(csv)!.cell(CsvTable.read(csv)!.rows[0], 'Length (ft)'), '8.0');
    expect(store.setLabel(csv, 9, 'Kelp'), contains('not found'));
  });

  test('deleteTrack removes files and the row; the last track removes the experiment', () {
    final dir = makeExperiment('01022026_090000', [row(1), row(2)]);
    expect(store.deleteTrack('01022026_090000', 'DJI_0001.MP4.csv', 1), isNull);
    expect(File(p.join(dir, 'frames', 'DJI_0001.MP4_1.jpg')).existsSync(), isFalse);
    expect(Directory(p.join(dir, 'shark_frames', 'DJI_0001.MP4_1')).existsSync(), isFalse);
    expect(store.tracks('01022026_090000').map((t) => t.trackId), [2]);
    expect(store.deleteTrack('01022026_090000', 'DJI_0001.MP4.csv', 2), isNull);
    expect(Directory(dir).existsSync(), isFalse);
  });

  test('exportCombinedCsv prepends provenance and filters sharks', () {
    makeExperiment('01022026_090000', [row(1), row(2, label: 'Kelp')]);
    final out = p.join(tmp.path, 'combined.csv');
    expect(store.exportCombinedCsv(['01022026_090000'], true, out), isNull);
    final t = CsvTable.read(out)!;
    expect(t.header.take(2), ['experiment_folder', 'csv_source']);
    expect(t.rows, hasLength(1));
    expect(t.rows.single[0], '01022026_090000');
  });

  test('jpegSize reads the header and rejects anything else', () {
    final jpeg = img.encodeJpg(img.Image(width: 321, height: 123));
    expect(jpegSize(jpeg), (321, 123));
    expect(jpegSize(Uint8List.fromList([1, 2, 3, 4, 5])), isNull);
    expect(jpegSize(Uint8List.sublistView(jpeg, 0, 6)), isNull); // cut off before the size
  });

  test('uploadExperiment streams a zip with large images scaled and the rest verbatim', () async {
    final dir = makeExperiment('01022026_100000', [row(1)]);
    final small = img.encodeJpg(img.Image(width: 640, height: 360));
    final smallPath = p.join(dir, 'frames', 'DJI_0001.MP4_1.jpg');
    File(smallPath).writeAsBytesSync(small);
    File(p.join(dir, 'masks', 'DJI_0001.MP4_1.jpg')).writeAsBytesSync(img.encodeJpg(img.Image(width: 3840, height: 2160)));

    final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
    final received = <int>[];
    final served = server.first.then((request) async {
      await request.forEach(received.addAll);
      request.response.statusCode = 200;
      await request.response.close();
    });
    final outcome = await Uploader.instance
        .uploadExperiment(dir, url: Uri.parse('http://127.0.0.1:${server.port}/upload'));
    await served;
    await server.close();
    expect(outcome.ok, isTrue, reason: outcome.message);

    // The zip is the multipart body between the part's headers and the closing boundary.
    final zipMagic = [0x50, 0x4B, 0x03, 0x04];
    var start = 0;
    while (!(received[start] == zipMagic[0] && received[start + 1] == zipMagic[1] &&
        received[start + 2] == zipMagic[2] && received[start + 3] == zipMagic[3])) {
      start++;
    }
    final archive = ZipDecoder().decodeBytes(received.sublist(start));
    final names = archive.files.map((f) => f.name).toSet();
    expect(names, containsAll(['detection_results/DJI_0001.MP4.csv', 'frames/DJI_0001.MP4_1.jpg',
        'masks/DJI_0001.MP4_1.jpg', 'shark_frames/DJI_0001.MP4_1/frame_0000.txt']));
    expect(names.where((n) => n.startsWith('bounding_boxes/')), isEmpty);

    Uint8List content(String name) => archive.files.firstWhere((f) => f.name == name).content;
    expect(content('frames/DJI_0001.MP4_1.jpg'), small);
    final scaled = jpegSize(content('masks/DJI_0001.MP4_1.jpg'));
    expect(scaled, (1920, 1080));
    expect(Directory.systemTemp.listSync().where((e) => p.basename(e.path).startsWith('sharkeye_upload_')), isEmpty);
  });

  test('refreshYoloLabelsFromCsv rewrites the class token per label', () {
    final dir = makeExperiment('01022026_090000', [row(1, label: 'Kelp')]);
    refreshYoloLabelsFromCsv(dir);
    expect(File(p.join(dir, 'shark_frames', 'DJI_0001.MP4_1', 'frame_0000.txt')).readAsStringSync(), '1 0.5 0.25 0.1 0.05\n');
    expect(labelToYoloClass('Shark'), 0);
    expect(labelToYoloClass('Surfer'), 2);
  });

  test('settings seed the Python defaults and keep its string encodings', () async {
    final backend = MemorySettingsBackend({'review_show_boxes': 'true', 'enable_auto_upload': 'false'});
    final s = await AppSettings.load(backend: backend);
    expect(backend.values['confidence_threshold'], '0.40');
    expect(jsonDecode(backend.values['detection_labels']!), AppSettings.defaultLabels);
    expect(s.reviewShowBoxes, isTrue); // Qt wrote "true", Python writes "1": both accepted
    expect(s.droneNames, ['Mavic 2 Pro', 'Air 2S']);
    expect(s.fovRadians('Air 2S', 5472, 3078), closeTo(82.9 * math.pi / 180, 1e-12));
    expect(s.addDrone('Mini 4', '3840', '2160', '1.4'), isNull);
    expect(s.addDrone('Mini 4', 'x', '2160', '1.4'), 'Width and Height must be positive integers.');
    expect(jsonDecode(backend.values['drone_settings']!)['Mini 4']['Resolution']['(3840, 2160)'], 1.4);
    s.removeResolution('Mini 4', 3840, 2160);
    expect(s.droneNames, isNot(contains('Mini 4')));
    s.confidenceThreshold = 0.5;
    s.reviewShowConfidence = false;
    expect(backend.values['confidence_threshold'], '0.50');
    expect(backend.values['review_show_confidence'], '0');
  });

  test('length math matches calculate_shark_length_from_pixel', () {
    // 2688x1512 @ 40 m, Mavic FOV 73 deg: 100 px.
    final ft = lengthFeetFromPixels(pixels: 100, width: 2688, height: 1512, altitudeM: 40, fovRadians: 73 * math.pi / 180);
    final ar = 2688 / 1512;
    final longSide = (2 * ar * 40 * math.tan(73 * math.pi / 360)) / math.sqrt(1 + ar * ar);
    expect(ft, closeTo(100 * longSide / 2688 * 3.28084, 1e-9));
    expect(formatFeetInches(8.4), '8ft4in');
  });

  test('help guide parses into H1 pages with H2 children', () {
    final pages = parseHelpPages('# Running\n\n## Process\nbody ![][image2]\n### Sub\nmore\n# Settings\nintro\n\n[image2]: images/image2.png');
    expect(pages.map((p) => p.title), ['Running', 'Settings']);
    expect(pages.first.children.single.title, 'Process');
    expect(pages.first.children.single.content, contains('### Sub'));
    expect(pages.last.content, 'intro');
    expect(parseRefDefs('[image2]: images/image2.png'), {'image2': 'images/image2.png'});
  });
}
