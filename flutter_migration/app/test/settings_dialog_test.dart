import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:sharkeye/core/settings.dart';
import 'package:sharkeye/ui/settings_dialog.dart';
import 'package:sharkeye/ui/theme.dart';

// Every settings page must lay out without overflow at desktop, iPad-portrait and
// split-view sizes, and the sidebar must turn into a page picker when the dialog is narrow.
Future<void> _pump(WidgetTester tester, Size size, int page, {Brightness brightness = Brightness.light}) async {
  final settings = await AppSettings.load(backend: MemorySettingsBackend());
  tester.view.physicalSize = size;
  tester.view.devicePixelRatio = 1;
  addTearDown(tester.view.reset);
  await tester.pumpWidget(MaterialApp(
    theme: buildTheme(brightness),
    home: Scaffold(body: SettingsDialog(settings: settings, initialPage: page)),
  ));
  await tester.pump();
}

void main() {
  const sizes = {'desktop': Size(1200, 820), 'ipad portrait': Size(820, 1180), 'split view': Size(560, 900)};
  for (final entry in sizes.entries) {
    for (var page = 0; page < 7; page++) {
      testWidgets('settings page $page lays out at ${entry.key}', (tester) async {
        await _pump(tester, entry.value, page);
        expect(tester.takeException(), isNull);
      });
    }
  }

  testWidgets('dark mode lays out', (tester) async {
    for (var page = 0; page < 7; page++) {
      await _pump(tester, const Size(1200, 820), page, brightness: Brightness.dark);
      expect(tester.takeException(), isNull);
    }
  });

  testWidgets('sidebar on wide dialogs, page picker on narrow ones', (tester) async {
    await _pump(tester, const Size(1200, 820), 0);
    expect(find.byKey(SettingsKeys.sidebar), findsOneWidget);
    expect(find.byKey(SettingsKeys.pagePicker), findsNothing);

    await _pump(tester, const Size(560, 900), 0);
    expect(find.byKey(SettingsKeys.sidebar), findsNothing);
    expect(find.byKey(SettingsKeys.pagePicker), findsOneWidget);
  });

  testWidgets('drone page lists each drone with its resolutions', (tester) async {
    await _pump(tester, const Size(1200, 820), 0);
    expect(find.text('Add Resolution'), findsWidgets);
    expect(find.text('Delete Drone'), findsWidgets);
    expect(find.textContaining('resolution'), findsWidgets);
    expect(find.textContaining('2688 × 1512'), findsWidgets);
  });

  testWidgets('selecting a sidebar item switches the page heading', (tester) async {
    await _pump(tester, const Size(1200, 820), 0);
    await tester.tap(find.text('Detection Labels').first);
    await tester.pump();
    expect(find.text('Labels reviewers can assign to each detection.'), findsOneWidget);
  });
}
