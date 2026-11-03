// SharkEye — Flutter UI for macOS, iPadOS and Windows over the native (C++) pipeline.
// MainWindow equivalent: the navy banner, a Home/Review stack, Settings/Help/Report dialogs,
// and the startup tasks (model load, update check, help-docs sync, first-launch tutorial).
import 'dart:io';
import 'dart:ui' as ui;

import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:url_launcher/url_launcher.dart';

import 'core/cloud.dart';
import 'core/engine.dart';
import 'core/paths.dart';
import 'core/processing_controller.dart';
import 'core/settings.dart';
import 'ui/banner.dart';
import 'ui/help_window.dart';
import 'ui/home_page.dart';
import 'ui/processing_dialog.dart';
import 'ui/report_problem_dialog.dart';
import 'ui/review_page.dart';
import 'ui/settings_dialog.dart';
import 'ui/theme.dart';
import 'ui/tutorial.dart';
import 'ui/widgets.dart';

/// Dev hooks (same names as the Qt app): environment variables or --dart-define.
///   SHARKEYE_AUTORUN=<video>         queue the video and process it once the models load; a
///                                    relative path is under the app data folder (iOS Documents)
///   SHARKEYE_AUTORUN_DRONE=<name>    drone profile for the autorun video
///   SHARKEYE_START_PAGE=review[:<experiment>]|settings|settings<N>|help|editor|tour|tour<N>
///   SHARKEYE_WINDOW_SIZE=<w>x<h>      lay the app out at this logical size, e.g. 820x1180
///   SHARKEYE_SCREENSHOT=<png>[,ms]   grab the window after <ms> (default 2500) and quit
final screenshotKey = GlobalKey(debugLabel: 'screenshot');

String devHook(String name) {
  final env = Platform.environment[name];
  if (env != null && env.isNotEmpty) return env;
  return switch (name) {
    'SHARKEYE_AUTORUN' => const String.fromEnvironment('SHARKEYE_AUTORUN'),
    'SHARKEYE_AUTORUN_DRONE' =>
      const String.fromEnvironment('SHARKEYE_AUTORUN_DRONE'),
    'SHARKEYE_START_PAGE' =>
      const String.fromEnvironment('SHARKEYE_START_PAGE'),
    'SHARKEYE_SCREENSHOT' =>
      const String.fromEnvironment('SHARKEYE_SCREENSHOT'),
    'SHARKEYE_WINDOW_SIZE' =>
      const String.fromEnvironment('SHARKEYE_WINDOW_SIZE'),
    _ => '',
  };
}

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await Paths.init();
  // The macOS app runs unsandboxed (results/ lives beside the repo in dev), so file_picker's
  // sandbox-entitlement check would wrongly block its dialogs. No-op on other platforms.
  if (Platform.isMacOS) await FilePicker.skipEntitlementsChecks();
  // Only help-page and asset images use this cache; clips manage their own (frame_player.dart).
  PaintingBinding.instance.imageCache.maximumSizeBytes = 32 * 1024 * 1024;
  final settings = await AppSettings.load();
  runApp(SharkEyeApp(settings: settings));
}

class SharkEyeApp extends StatelessWidget {
  const SharkEyeApp({super.key, required this.settings});
  final AppSettings settings;

  @override
  Widget build(BuildContext context) => MaterialApp(
        title: 'SharkEye',
        debugShowCheckedModeBanner: false,
        theme: buildTheme(Brightness.light),
        darkTheme: buildTheme(Brightness.dark),
        // The screenshot hook captures the whole Navigator (dialogs included).
        builder: (context, child) =>
            _simulatedSize(RepaintBoundary(key: screenshotKey, child: child)),
        home: AppShell(settings: settings),
      );
}

/// SHARKEYE_WINDOW_SIZE=<w>x<h>: lay the whole app out in a box of that logical size (top-left
/// of the window, with MediaQuery reporting it) so narrow / iPad-portrait layouts can be
/// screenshot from the desktop build. No-op when unset.
Widget _simulatedSize(Widget child) {
  final parts = devHook('SHARKEYE_WINDOW_SIZE').toLowerCase().split('x').map(double.tryParse).toList();
  if (parts.length != 2 || parts.contains(null)) return child;
  final size = Size(parts[0]!, parts[1]!);
  return Builder(
    // OverflowBox: the box may be taller than the desktop window (iPad portrait is 1180 tall);
    // the screenshot hook renders the whole boundary regardless.
    builder: (context) => OverflowBox(
      alignment: Alignment.topLeft,
      minWidth: size.width,
      maxWidth: size.width,
      minHeight: size.height,
      maxHeight: size.height,
      child: MediaQuery(data: MediaQuery.of(context).copyWith(size: size), child: ClipRect(child: child)),
    ),
  );
}

enum AppPage { home, review }

class AppShell extends StatefulWidget {
  const AppShell({super.key, required this.settings});
  final AppSettings settings;
  @override
  State<AppShell> createState() => _AppShellState();
}

class _AppShellState extends State<AppShell> {
  final _homeKey = GlobalKey<HomePageState>();
  final _reviewKey = GlobalKey<ReviewPageState>();
  final _engine = Engine.instance;
  final _controller = ProcessingController.instance;
  AppPage _page = AppPage.home;
  GuidedTour? _tour;

  AppSettings get settings => widget.settings;
  HomePageState? get _home => _homeKey.currentState;
  ReviewPageState? get _review => _reviewKey.currentState;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) => _startup());
  }

  Future<void> _startup() async {
    // Load + warm up the models on a background thread AFTER the window is shown.
    _engine.load();
    HomePageState.clearPickedVideoCopies(); // nothing is queued yet; drop any left by a crash
    final autorun = devHook('SHARKEYE_AUTORUN');
    final startPage = devHook('SHARKEYE_START_PAGE');
    final shot = devHook('SHARKEYE_SCREENSHOT');
    if (shot.isNotEmpty) _scheduleScreenshot(shot);

    ensureBundledDocs();
    if (shot.isEmpty)
      _checkForUpdate(); // keep automated screenshots free of the prompt
    _syncHelpDocs();

    if (autorun.isNotEmpty) {
      _home?.addVideoPaths([Paths.resolveDevPath(autorun)]);
      _home?.prepareAutorun(drone: devHook('SHARKEYE_AUTORUN_DRONE'));
      await Future<void>.delayed(const Duration(milliseconds: 300));
      _home?.toggleProcessing();
      return;
    }
    if (startPage == 'review') {
      _openHistory();
    } else if (startPage.startsWith('review:')) {
      setState(() => _page = AppPage.review);
      WidgetsBinding.instance.addPostFrameCallback(
          (_) => _review?.loadHistory(select: startPage.substring(7)));
    } else if (startPage.startsWith('settings')) {
      _openSettings(page: int.tryParse(startPage.substring(8)) ?? 0);
    } else if (startPage == 'help') {
      _openHelp();
    } else if (startPage == 'editor') {
      _openHistory();
      await Future<void>.delayed(const Duration(milliseconds: 1500));
      _review?.openFrameEditor();
    } else if (startPage.startsWith('tour')) {
      final n = int.tryParse(startPage.substring(4)) ?? 0;
      _startTour(at: n);
    } else if (!settings.tutorialCompleted) {
      _maybeShowTutorial();
    }
  }

  // ---- startup tasks ---------------------------------------------------------------------------

  Future<void> _checkForUpdate() async {
    if (settings.ignoreUpdate) return;
    final r = await checkForUpdate();
    if (r == null || !mounted) return;
    if (r.error != null) {
      debugPrint('[sharkeye] Version check failed: ${r.error}');
      return;
    }
    if (r.updateAvailable) _showUpdateDialog(r.osKey);
  }

  Future<void> _showUpdateDialog(String osKey) async {
    var dontAsk = false;
    final r = await showDialog<String>(
      context: context,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setLocal) => AlertDialog(
          title: const Text('Update Available'),
          content: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text('A new version of SharkEye is available.',
                    style: TextStyle(fontWeight: FontWeight.w600)),
                const SizedBox(height: 6),
                const Text('Download the latest version?'),
                const SizedBox(height: 8),
                CheckboxListTile(
                  dense: true,
                  contentPadding: EdgeInsets.zero,
                  controlAffinity: ListTileControlAffinity.leading,
                  title: const Text("Don't check for updates again"),
                  value: dontAsk,
                  onChanged: (v) => setLocal(() => dontAsk = v ?? false),
                ),
              ]),
          actions: [
            OutlinedButton(
                onPressed: () => Navigator.of(ctx).pop('close'),
                child: const Text('Close')),
            FilledButton(
                onPressed: () => Navigator.of(ctx).pop('update'),
                child: const Text('Update')),
          ],
        ),
      ),
    );
    if (dontAsk) settings.ignoreUpdate = true;
    if (r == 'update') launchUrl(Uri.parse(buildDownloadUrl(osKey)));
  }

  Future<void> _syncHelpDocs() async {
    final r = await syncHelpDocs();
    if (r.error != null) {
      debugPrint('[sharkeye] Help docs sync failed: ${r.error}');
    } else if (r.updated) {
      debugPrint('[sharkeye] Help docs updated from cloud');
    }
  }

  void _scheduleScreenshot(String spec) {
    final parts = spec.split(',');
    final delay = parts.length > 1 ? int.tryParse(parts[1]) ?? 2500 : 2500;
    Future<void>.delayed(Duration(milliseconds: delay), () async {
      try {
        final boundary = screenshotKey.currentContext?.findRenderObject()
            as RenderRepaintBoundary?;
        if (boundary != null) {
          final image = await boundary.toImage(pixelRatio: 2);
          final bytes = await image.toByteData(format: ui.ImageByteFormat.png);
          if (bytes != null)
            File(parts[0]).writeAsBytesSync(bytes.buffer.asUint8List());
        }
      } finally {
        exit(0);
      }
    });
  }

  // ---- navigation (MainWindow) -------------------------------------------------------------------

  void _openHistory() {
    setState(() => _page = AppPage.review);
    WidgetsBinding.instance.addPostFrameCallback((_) => _review?.loadHistory());
  }

  void _openConfirm(String experimentId) {
    setState(() => _page = AppPage.review);
    WidgetsBinding.instance.addPostFrameCallback((_) {
      _review?.loadForConfirmation(experimentId);
      setState(() {});
    });
  }

  Future<void> _goHome() async {
    final review = _review;
    if (review != null && review.hasUnsavedChanges) {
      final choice = await showChoice(
          context,
          'Unsaved Label Changes',
          'You have unsaved label changes. Save changes before returning home?',
          ['Save and Return', 'Return Without Saving', 'Cancel']);
      if (choice == null || choice == 'Cancel') return;
      if (choice == 'Save and Return') {
        if (!await review.saveChanges()) return;
      }
    }
    review?.reset();
    _home?.resetAfterReview();
    setState(() => _page = AppPage.home);
    _tour?.actionDone('home');
  }

  Future<void> _openSettings({int page = 0}) async {
    await showSettingsDialog(context, settings, initialPage: page);
  }

  Future<void> _openHelp() async {
    await showHelpWindow(context, onReplayTutorial: _replayTutorial);
  }

  // ---- tutorial --------------------------------------------------------------------------------------

  Future<void> _maybeShowTutorial() async {
    final start = await showWelcomeDialog(context);
    if (!mounted) return;
    if (start) {
      _startTour();
    } else {
      settings.tutorialCompleted = true;
    }
  }

  Future<void> _replayTutorial() async {
    if (_tour != null && _tour!.active) {
      return showMessage(
          context, 'Tutorial In Progress', 'The tutorial is already running.');
    }
    if (_page != AppPage.home) {
      _review?.reset();
      _home?.resetAfterReview();
      setState(() => _page = AppPage.home);
    }
    WidgetsBinding.instance.addPostFrameCallback((_) => _startTour());
  }

  void _startTour({int at = 0}) {
    final home = _home;
    if (home == null) return;
    home.tutorialMode = true;
    setState(() => _page = AppPage.home);
    final tour = GuidedTour(
      overlay: Overlay.of(context, rootOverlay: true),
      steps: [
        TourStep(
            target: () => BannerKeys.left,
            text:
                'Revisit saved experiments and review past detection results using this button.'),
        TourStep(
            target: () => BannerKeys.settings,
            text:
                'Open Settings to configure drones, detection settings, cloud features, and other options.'),
        TourStep(
            target: () => BannerKeys.help,
            text:
                'The help menu provides an in-depth walkthrough of SharkEye features.'),
        TourStep(
            target: () => BannerKeys.report,
            text: 'Report a problem or send feedback to the SharkEye team.'),
        TourStep(
            target: () => HomeKeys.selectVideos,
            mode: TourMode.click,
            action: 'selectVideos',
            position: 'top',
            text:
                "Click Select Video(s) to select videos for processing. We'll load an example video for this tutorial."),
        TourStep(
            target: () => HomeKeys.droneCombo,
            position: 'top',
            enter: () => _home?.setupTutorialRun(),
            text:
                "Confirm the drone model. We've selected $guidedDrone for this tutorial."),
        TourStep(
            target: () => HomeKeys.altitude,
            position: 'top',
            text:
                'Confirm altitude ($guidedAltitude m) and flight location ($guidedLocation).'),
        TourStep(
            target: () => HomeKeys.process,
            mode: TourMode.click,
            action: 'process',
            text: 'Press Process Videos to run detection on the sample video.'),
        TourStep(
            target: () => ProcessingKeys.status,
            mode: TourMode.wait,
            action: 'runFinished',
            position: 'top',
            enter: () => _home?.setTutorialCancelLocked(true),
            text:
                'Processing logs show live status, progress, and elapsed time while inference runs.'),
        TourStep(
            target: () => ReviewKeys.framePlayer,
            position: 'center',
            highlight: false,
            enter: () => _home?.setTutorialCancelLocked(false),
            text:
                'This is the review screen. Here you can inspect and refine the detection results before saving your experiment.'),
        TourStep(
            target: () => ReviewKeys.maskSwitch,
            mode: TourMode.click,
            action: 'maskOn',
            position: 'top',
            enter: () => _review?.tutorialSetMask(false),
            text:
                'Click the mask toggle to preview the segmentation mask on this frame.'),
        TourStep(
            target: () => ReviewKeys.editFrame,
            position: 'top',
            enter: () => _review?.tutorialSetMask(true),
            text:
                'This button opens an editor allowing you to manually draw the line segment to be used for length estimation.'),
        TourStep(
            target: () => ReviewKeys.maskSwitch,
            mode: TourMode.click,
            action: 'maskOff',
            position: 'top',
            text:
                'Click the mask toggle again to turn the overlay off and continue.'),
        TourStep(
            target: () => ReviewKeys.gear,
            position: 'top',
            text:
                'This menu allows you to configure the overlay settings, such as whether to show or hide bounding boxes or confidence values, and the box color and thickness.'),
        TourStep(
            target: () => ReviewKeys.headerVideo,
            position: 'top',
            text: 'Video: the source file for the detection.'),
        TourStep(
            target: () => ReviewKeys.headerTime,
            position: 'top',
            text:
                'Time: the timestamp in the video the detection was recorded.'),
        TourStep(
            target: () => ReviewKeys.headerConfidence,
            position: 'top',
            text: "Confidence: the model's confidence in the detection."),
        TourStep(
            target: () => ReviewKeys.headerLength,
            position: 'top',
            text: 'Length: estimated shark length.'),
        TourStep(
            target: () => ReviewKeys.headerLabel,
            position: 'top',
            text:
                'Label: the type of object the model detected. You can correct the object type before confirming if needed.'),
        TourStep(
            target: () => ReviewKeys.confirm,
            mode: TourMode.click,
            action: 'confirm',
            position: 'top',
            text:
                "When you're satisfied with the labels, press Confirm Detections to finish."),
        TourStep(
            target: () => BannerKeys.left,
            mode: TourMode.click,
            action: 'home',
            text:
                'Press Home to return to the main screen and start your own experiments.'),
      ],
      onFinished: () async {
        _home?.tutorialMode = false;
        _home?.setTutorialCancelLocked(false);
        _tour = null;
        settings.tutorialCompleted = true;
        if (mounted) await showTutorialCompleteDialog(context);
      },
      onSkipped: () {
        _home?.tutorialMode = false;
        _home?.setTutorialCancelLocked(false);
        _tour = null;
        settings.tutorialCompleted = true;
      },
    );
    _tour = tour;
    tour.start(at);
  }

  // ---- build ---------------------------------------------------------------------------------------

  @override
  Widget build(BuildContext context) {
    final review = _review;
    final confirming = review?.confirming ?? false;
    final showHome = !confirming || (review?.trackCount ?? 0) == 0;
    return Scaffold(
      body: Column(children: [
        // The navy banner runs under the iPad status bar; its buttons stay below it.
        ColoredBox(
          color: brandNavy,
          child: SafeArea(
            bottom: false,
            child: HomeBanner(
              onReview: _page == AppPage.review,
              showHomeButton: showHome,
              onHome: _goHome,
              onHistory: _openHistory,
              onSettings: _openSettings,
              onHelp: _openHelp,
              onReport: () => showReportProblemDialog(context, settings),
            ),
          ),
        ),
        Expanded(
          // The banner already pads for the status bar; drop that inset here so list views
          // don't add it again, and keep the bottom clear of the iPad home indicator.
          child: SafeArea(
            top: false,
            child: MediaQuery.removePadding(
              context: context,
              removeTop: true,
              child: IndexedStack(
                index: _page == AppPage.home ? 0 : 1,
                children: [
                  HomePage(
                    key: _homeKey,
                    settings: settings,
                    engine: _engine,
                    controller: _controller,
                    onRunFinished: (id) {
                      _openConfirm(id);
                      _tour?.actionDone('runFinished');
                    },
                    onTutorialAction: (a) => _tour?.actionDone(a),
                  ),
                  ReviewPage(
                    key: _reviewKey,
                    settings: settings,
                    onConfirmed: () => setState(() {}),
                    onTutorialAction: (a) => _tour?.actionDone(a),
                    onModeChanged: () {
                      if (mounted) setState(() {});
                    },
                  ),
                ],
              ),
            ),
          ),
        ),
      ]),
    );
  }
}
