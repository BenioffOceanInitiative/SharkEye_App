import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:sharkeye/core/settings.dart';
import 'package:sharkeye/ui/frame_line_editor.dart';

// A 400x300 frame shown in an 800x600 editor fits exactly at 2x, so image point (x, y) sits at
// editor offset (2x, 2y). Interactions stay in the centre, clear of the overlay panels.
const _box = Size(800, 600);

Future<FrameLineResult? Function()> _pumpEditor(WidgetTester tester) async {
  final settings = await AppSettings.load(backend: MemorySettingsBackend());
  final png = Uint8List.fromList(img.encodePng(img.Image(width: 400, height: 300)));
  FrameLineResult? result;
  tester.view.physicalSize = const Size(1000, 800);
  tester.view.devicePixelRatio = 1;
  addTearDown(tester.view.reset);
  await tester.runAsync(() async {
    await tester.pumpWidget(MaterialApp(
      home: Scaffold(
        body: Align(
          alignment: Alignment.topLeft,
          child: SizedBox.fromSize(
            size: _box,
            child: FrameLineEditor(imageBytes: png, settings: settings, onDone: (r) => result = r),
          ),
        ),
      ),
    ));
    await Future<void>.delayed(const Duration(milliseconds: 200)); // decode the frame
  });
  await tester.pump();
  return () => result;
}

Offset _at(WidgetTester tester, double x, double y) =>
    tester.getTopLeft(find.byType(FrameLineEditor)) + Offset(x * 2, y * 2);

Future<FrameLineResult> _confirm(WidgetTester tester, FrameLineResult? Function() result) async {
  await tester.tap(find.text('Confirm Changes'));
  await tester.pump();
  return result()!;
}

void main() {
  testWidgets('three taps add three connected points; length is the sum of segments', (tester) async {
    final result = await _pumpEditor(tester);
    await tester.tapAt(_at(tester, 100, 150));
    await tester.tapAt(_at(tester, 200, 150));
    await tester.tapAt(_at(tester, 200, 200));
    await tester.pump();
    final r = await _confirm(tester, result);
    expect(r.points, const [Offset(100, 150), Offset(200, 150), Offset(200, 200)]);
    expect(r.lengthPixels, closeTo(150, 0.01));
  });

  testWidgets('dragging a point moves it', (tester) async {
    final result = await _pumpEditor(tester);
    await tester.tapAt(_at(tester, 100, 150));
    await tester.tapAt(_at(tester, 200, 150));
    final g = await tester.startGesture(_at(tester, 200, 150));
    await g.moveBy(const Offset(10, 0));
    await tester.pump();
    expect(find.byKey(const ValueKey('frameLineEditor.loupe')), findsOneWidget);
    await g.moveTo(_at(tester, 250, 150));
    await g.up();
    await tester.pump();
    expect(find.byKey(const ValueKey('frameLineEditor.loupe')), findsNothing);
    final r = await _confirm(tester, result);
    expect(r.points, const [Offset(100, 150), Offset(250, 150)]);
    expect(r.lengthPixels, closeTo(150, 0.01));
  });

  testWidgets('tapping a point selects it and × deletes it, joining its neighbours', (tester) async {
    final result = await _pumpEditor(tester);
    await tester.tapAt(_at(tester, 100, 150));
    await tester.tapAt(_at(tester, 150, 100));
    await tester.tapAt(_at(tester, 200, 150));
    await tester.pump();
    expect(find.byKey(const ValueKey('frameLineEditor.deletePoint')), findsNothing);
    await tester.tapAt(_at(tester, 150, 100)); // tap the middle point: select, don't add
    await tester.pump();
    await tester.tap(find.byKey(const ValueKey('frameLineEditor.deletePoint')));
    await tester.pump();
    final r = await _confirm(tester, result);
    expect(r.points, const [Offset(100, 150), Offset(200, 150)]);
    expect(r.lengthPixels, closeTo(100, 0.01));
  });

  testWidgets('undo reverts adds, moves and clear', (tester) async {
    final result = await _pumpEditor(tester);
    await tester.tapAt(_at(tester, 100, 150));
    await tester.tapAt(_at(tester, 200, 150));
    await tester.tapAt(_at(tester, 300, 150));
    await tester.pump();
    await tester.tap(find.text('Undo')); // drops the third point
    await tester.pump();
    final g = await tester.startGesture(_at(tester, 200, 150));
    await g.moveTo(_at(tester, 200, 200));
    await g.up();
    await tester.pump();
    await tester.tap(find.text('Clear'));
    await tester.pump();
    await tester.tap(find.text('Undo')); // restores the moved line
    await tester.pump();
    await tester.tap(find.text('Undo')); // undoes the move
    await tester.pump();
    final r = await _confirm(tester, result);
    expect(r.points, const [Offset(100, 150), Offset(200, 150)]);
  });

  testWidgets('dragging empty space pans instead of adding a point', (tester) async {
    final result = await _pumpEditor(tester);
    await tester.drag(find.byType(FrameLineEditor), const Offset(60, 40), warnIfMissed: false);
    final g = await tester.startGesture(_at(tester, 150, 150));
    await g.moveBy(const Offset(40, 0));
    await g.up();
    await tester.pump();
    // A shaky tap under the 8px slop still counts as a tap.
    final t = await tester.startGesture(_at(tester, 100, 100));
    await t.moveBy(const Offset(3, 2));
    await t.up();
    await tester.pump();
    final r = await _confirm(tester, result);
    expect(r.lengthPixels, 0);
    expect(r.points, isEmpty);
  });
}
