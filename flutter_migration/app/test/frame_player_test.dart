// Drives the Review player with real decoded images, because a mistake in its image lifetimes
// shows up as a crash when switching tracks or toggling the mask.
import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:path/path.dart' as p;
import 'package:sharkeye/core/results_store.dart';
import 'package:sharkeye/ui/frame_player.dart';

void main() {
  late Directory tmp;

  setUp(() => tmp = Directory.systemTemp.createTempSync('sharkeye_player'));
  tearDown(() => tmp.deleteSync(recursive: true));

  String writeJpeg(String name, int width, int height) {
    final path = p.join(tmp.path, name);
    File(path).writeAsBytesSync(img.encodeJpg(img.Image(width: width, height: height)));
    return path;
  }

  Clip makeClip(String prefix, int frames) => Clip(
        frames: [
          for (var i = 0; i < frames; i++)
            ClipFrame(path: writeJpeg('${prefix}_$i.jpg', 192, 108), cx: 0.5, cy: 0.5, w: 0.1, h: 0.1, conf: 0.9),
        ],
        frameWidth: 192,
        frameHeight: 108,
        longestIndex: frames ~/ 2,
      );

  // Paints through the real view after each step, so a disposed image would throw here.
  Future<void> paint(WidgetTester tester, FramePlayerController c) async {
    await tester.pumpWidget(MaterialApp(home: FramePlayerView(controller: c)));
    await tester.pump();
    expect(tester.takeException(), isNull);
  }

  // Decodes finish on native threads, so anything that starts one has to run in real time.
  Future<void> inRealTime(WidgetTester tester, void Function() action) => tester.runAsync(() async {
        action();
        await Future<void>.delayed(const Duration(milliseconds: 120));
      });

  testWidgets('playback, the mask, track switches and disposal keep images valid', (tester) async {
    final c = FramePlayerController();
    final clipA = makeClip('a', 12);
    final clipB = makeClip('b', 12);
    final mask = writeJpeg('mask.jpg', 3840, 2160);

    await tester.runAsync(() => c.loadClip(clipA, maskPath: mask, playbackMinFrames: 5, autoplay: false));
    await paint(tester, c);
    expect(c.mode, PlaybackMode.frames);
    expect(c.currentImage, isNotNull);
    expect(c.hasMask, isTrue);
    expect(c.maskImage, isNull, reason: 'the mask is decoded when first shown');

    // Step through more frames than the cache holds, keeping every image that was on screen.
    final shown = <ui.Image>[];
    for (var i = 0; i < 12; i++) {
      await inRealTime(tester, () => c.seek(i));
      await paint(tester, c);
      expect(c.index, i);
      expect(c.currentImage, isNotNull);
      expect(c.currentImage!.debugDisposed, isFalse);
      shown.add(c.currentImage!);
    }
    expect(shown.toSet().length, 12, reason: 'each step must really have shown a new frame');
    expect(shown.where((image) => !image.debugDisposed).length, lessThanOrEqualTo(3),
        reason: 'frames that left the cache must be disposed');

    await inRealTime(tester, () => c.setMaskVisible(true));
    await paint(tester, c);
    expect(c.index, clipA.longestIndex);
    expect(c.showingMask, isTrue);
    final firstMask = c.maskImage!;
    expect(firstMask.width, 1920, reason: 'masks are capped at the size of the clip frames');
    expect(firstMask.debugDisposed, isFalse);
    c.setMaskVisible(false);
    await paint(tester, c);

    // Switching tracks releases everything from the old one, and in-flight decodes clean up.
    await inRealTime(tester, () => c.seek(3));
    final oldFrame = c.currentImage;
    await tester.runAsync(() async {
      c.seek(4); // still decoding when the clip changes: its result has to be cleaned up too
      await c.loadClip(clipB, playbackMinFrames: 5, autoplay: false);
      await Future<void>.delayed(const Duration(milliseconds: 120));
    });
    await paint(tester, c);
    expect(firstMask.debugDisposed, isTrue);
    expect(oldFrame!.debugDisposed, isTrue);
    expect(c.hasMask, isFalse);
    expect(c.currentImage!.debugDisposed, isFalse);

    final last = c.currentImage!;
    await tester.pumpWidget(const SizedBox());
    c.dispose();
    expect(last.debugDisposed, isTrue);
  });

  testWidgets('a clip shorter than the minimum shows its middle frame as a still', (tester) async {
    final c = FramePlayerController();
    await tester.runAsync(() => c.loadClip(makeClip('short', 3), playbackMinFrames: 5, autoplay: true));
    await paint(tester, c);
    expect(c.mode, PlaybackMode.static);
    expect(c.currentImage, isNotNull);
    expect(c.currentBox, isNotNull);
    expect(c.isPlaying, isFalse);
    await tester.pumpWidget(const SizedBox());
    c.dispose();
  });

  testWidgets('a large still is decoded small, and replacing it frees the old one', (tester) async {
    final c = FramePlayerController();
    await tester.runAsync(() => c.loadStill(writeJpeg('still.jpg', 3840, 2160)));
    await paint(tester, c);
    expect(c.mode, PlaybackMode.static);
    final first = c.currentImage!;
    expect((first.width, first.height), (1920, 1080));

    await tester.runAsync(() => c.loadStill(writeJpeg('small.jpg', 320, 180)));
    await paint(tester, c);
    expect(first.debugDisposed, isTrue);
    expect(c.currentImage!.width, 320, reason: 'small images are not scaled up');
    await tester.pumpWidget(const SizedBox());
    c.dispose();
  });

  testWidgets('imageFileSize reads the size without decoding', (tester) async {
    final path = writeJpeg('size.jpg', 640, 360);
    expect(await tester.runAsync(() => imageFileSize(path)), (640, 360));
    expect(await tester.runAsync(() => imageFileSize(p.join(tmp.path, 'missing.jpg'))), isNull);
  });

  testWidgets('a memory warning keeps only the frame on screen', (tester) async {
    final c = FramePlayerController();
    await tester.runAsync(() => c.loadClip(makeClip('w', 8), playbackMinFrames: 5, autoplay: false));
    final shown = <ui.Image>[];
    for (var i = 0; i < 3; i++) {
      await inRealTime(tester, () => c.seek(i));
      shown.add(c.currentImage!);
    }
    expect(shown.toSet().length, 3);
    c.didHaveMemoryPressure();
    await paint(tester, c);
    expect(c.currentImage!.debugDisposed, isFalse);
    expect(shown.where((image) => image != c.currentImage).every((image) => image.debugDisposed), isTrue);
    await tester.pumpWidget(const SizedBox());
    c.dispose();
  });
}
