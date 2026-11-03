// First-launch tutorial (tutorial.py): the Welcome dialog, the 21-step guided tour overlay
// (dim + spotlight ring + tooltip bubble, click-gated steps) and the completion dialog.
import 'dart:async';

import 'package:flutter/material.dart';

import 'theme.dart';

const tutorialWidth = 560.0;
const tutorialHeight = 560.0;
const guidedDrone = 'Air 2S';
const guidedAltitude = '40';
const guidedLocation = 'Goleta';

Widget _logoBanner() => Container(
      height: bannerHeight,
      color: brandNavy,
      alignment: Alignment.center,
      child: Image.asset('assets/images/logo-white.png', height: 40),
    );

Widget _tutorialPage(BuildContext context, String title, String body) {
  return Padding(
    padding: const EdgeInsets.fromLTRB(28, 16, 28, 8),
    child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
      Text(title, style: const TextStyle(fontSize: 19, fontWeight: FontWeight.bold)),
      const SizedBox(height: 12),
      Expanded(child: SingleChildScrollView(child: Text(body, style: const TextStyle(fontSize: 14)))),
    ]),
  );
}

/// Single-screen welcome popup shown before the guided tour. Returns true for Get Started.
Future<bool> showWelcomeDialog(BuildContext context) async {
  final r = await showDialog<bool>(
    context: context,
    barrierDismissible: false,
    builder: (ctx) => PopScope(
      canPop: false,
      child: Dialog(
        child: SizedBox(
          width: tutorialWidth,
          height: tutorialHeight,
          child: Column(children: [
            _logoBanner(),
            Expanded(
              child: _tutorialPage(
                ctx,
                'Welcome to SharkEye',
                'SharkEye lets you analyse your own drone footage to detect and estimate the length of sharks and other objects. '
                "We'll walk you through your first experiment next.",
              ),
            ),
            Padding(
              padding: const EdgeInsets.fromLTRB(28, 12, 28, 20),
              child: Row(children: [
                QButton('Skip Tutorial', onPressed: () => Navigator.of(ctx).pop(false)),
                const Spacer(),
                QButton('Get Started', primary: true, onPressed: () => Navigator.of(ctx).pop(true)),
              ]),
            ),
          ]),
        ),
      ),
    ),
  );
  return r ?? false;
}

Future<void> showTutorialCompleteDialog(BuildContext context) {
  return showDialog<void>(
    context: context,
    barrierDismissible: false,
    builder: (ctx) => Dialog(
      child: SizedBox(
        width: tutorialWidth,
        height: tutorialHeight,
        child: Column(children: [
          _logoBanner(),
          Expanded(
            child: _tutorialPage(
              ctx,
              'Tutorial Complete',
              "Now you're all set to use SharkEye! For more instructions on using the app or to revisit the tutorial, click the Help button in the top right.",
            ),
          ),
          Padding(
            padding: const EdgeInsets.fromLTRB(28, 12, 28, 20),
            child: Row(children: [
              const Spacer(),
              QButton('Done', primary: true, onPressed: () => Navigator.of(ctx).pop()),
            ]),
          ),
        ]),
      ),
    ),
  );
}

enum TourMode { next, click, wait }

class TourStep {
  const TourStep({
    required this.text,
    required this.target,
    this.mode = TourMode.next,
    this.action,
    this.enter,
    this.position = 'bottom',
    this.highlight = true,
  });
  final String text;
  /// Resolves the spotlight target each tick (widgets come and go between screens).
  final GlobalKey? Function() target;
  final TourMode mode;
  /// For click/wait steps: the app calls GuidedTour.actionDone(action) to advance.
  final String? action;
  final VoidCallback? enter;
  final String position; // "bottom" | "top" | "center"
  final bool highlight;
}

/// Interactive walkthrough: dims the window, cuts a hole around the current target, draws
/// the orange ring and a tooltip bubble. Inserted as an overlay entry above everything
/// (re-inserted on every step so it stays above dialogs opened in between).
class GuidedTour {
  GuidedTour({required this.overlay, required this.steps, required this.onFinished, required this.onSkipped});
  final OverlayState overlay;
  final List<TourStep> steps;
  final VoidCallback onFinished;
  final VoidCallback onSkipped;

  OverlayEntry? _entry;
  int _step = -1;
  Timer? _timer;
  Rect? _targetRect;
  final _tick = ValueNotifier<int>(0);

  bool get active => _entry != null;
  int get step => _step;
  TourStep? get current => _step >= 0 && _step < steps.length ? steps[_step] : null;

  void start([int at = 0]) {
    _entry ??= OverlayEntry(builder: _build);
    _timer ??= Timer.periodic(const Duration(milliseconds: 120), (_) => _refreshTarget());
    goTo(at);
  }

  void goTo(int i) {
    if (i >= steps.length) {
      _stop();
      onFinished();
      return;
    }
    _step = i;
    steps[i].enter?.call();
    _targetRect = null;
    // Re-insert so the overlay sits above any dialog opened by the previous step.
    final e = _entry!;
    if (e.mounted) e.remove();
    overlay.insert(e);
    _refreshTarget();
  }

  void next() => goTo(_step + 1);
  void back() {
    if (_step > 0) goTo(_step - 1);
  }

  void skip() {
    _stop();
    onSkipped();
  }

  /// Called by the app when a click/wait step's action completed.
  void actionDone(String name) {
    final s = current;
    if (s == null) return;
    if ((s.mode == TourMode.click || s.mode == TourMode.wait) && s.action == name) {
      // Let the UI settle (dialogs closing, pages switching) before re-targeting.
      Future<void>.delayed(const Duration(milliseconds: 150), () {
        if (active && identical(current, s)) next();
      });
    }
  }

  void _stop() {
    _timer?.cancel();
    _timer = null;
    final e = _entry;
    _entry = null;
    if (e != null && e.mounted) e.remove();
    _step = -1;
  }

  void _refreshTarget() {
    final s = current;
    if (s == null) return;
    final key = s.target();
    final ctx = key?.currentContext;
    Rect? rect;
    if (ctx != null && ctx.mounted) {
      final box = ctx.findRenderObject() as RenderBox?;
      if (box != null && box.hasSize && box.attached) {
        final origin = box.localToGlobal(Offset.zero);
        rect = (origin & box.size).inflate(4);
      }
    }
    if (rect != _targetRect) {
      _targetRect = rect;
      _tick.value++;
    }
  }

  Widget _build(BuildContext context) {
    return ValueListenableBuilder<int>(
      valueListenable: _tick,
      builder: (context, _, __) {
        final s = current;
        if (s == null) return const SizedBox.shrink();
        final size = MediaQuery.of(context).size;
        final r = s.highlight ? _targetRect : null;
        final hole = r ?? Rect.zero;
        final hasTarget = r != null && !r.isEmpty;
        final dim = Colors.black.withValues(alpha: 0.6);
        Widget block(Rect rect) => Positioned.fromRect(
              rect: rect,
              child: Listener(
                behavior: HitTestBehavior.opaque,
                child: ColoredBox(color: dim),
              ),
            );
        final children = <Widget>[];
        if (hasTarget) {
          children.addAll([
            block(Rect.fromLTRB(0, 0, size.width, hole.top)),
            block(Rect.fromLTRB(0, hole.bottom, size.width, size.height)),
            block(Rect.fromLTRB(0, hole.top, hole.left, hole.bottom)),
            block(Rect.fromLTRB(hole.right, hole.top, size.width, hole.bottom)),
            // A "next" step's target must not be clickable (the PyQt input guard).
            Positioned.fromRect(
              rect: hole,
              child: IgnorePointer(
                ignoring: s.mode != TourMode.next,
                child: Listener(
                  behavior: s.mode == TourMode.next ? HitTestBehavior.opaque : HitTestBehavior.translucent,
                  child: Container(
                    decoration: BoxDecoration(border: Border.all(color: tutorialOrange, width: 2), borderRadius: BorderRadius.circular(4)),
                  ),
                ),
              ),
            ),
          ]);
        } else {
          // Dim everything (the target is not on screen yet, or the step has no highlight).
          children.add(block(Offset.zero & size));
          if (_targetRect != null && !s.highlight) {
            // frame-intro style step: keep the unhighlighted target visible but blocked.
          }
        }
        children.add(_Bubble(
          tour: this,
          step: s,
          target: _targetRect,
          screen: size,
          index: _step,
          count: steps.length,
        ));
        return Stack(children: children);
      },
    );
  }
}

class _Bubble extends StatelessWidget {
  const _Bubble({required this.tour, required this.step, required this.target, required this.screen, required this.index, required this.count});
  final GuidedTour tour;
  final TourStep step;
  final Rect? target;
  final Size screen;
  final int index;
  final int count;

  @override
  Widget build(BuildContext context) {
    final width = (screen.width - 32).clamp(200.0, 440.0);
    const estHeight = 150.0;
    double left, top;
    final t = target;
    if (t == null || t.isEmpty) {
      left = (screen.width - width) / 2;
      top = (screen.height - estHeight) / 2;
    } else {
      left = (t.center.dx - width / 2).clamp(8.0, screen.width - width - 8);
      if (step.position == 'center') {
        top = (t.center.dy - estHeight / 2).clamp(8.0, screen.height - estHeight - 8);
      } else if (step.position == 'top' || t.bottom + estHeight + 16 > screen.height) {
        top = (t.top - estHeight - 12).clamp(8.0, screen.height - estHeight - 8);
      } else {
        top = t.bottom + 12;
      }
    }
    final isNext = step.mode == TourMode.next;
    return Positioned(
      left: left,
      top: top,
      width: width,
      child: Material(
        color: Colors.transparent,
        child: Container(
          padding: const EdgeInsets.all(12),
          decoration: BoxDecoration(
            color: surfaceColor(context),
            borderRadius: BorderRadius.circular(8),
            border: Border.all(color: tutorialOrange, width: 2),
            boxShadow: const [BoxShadow(color: Colors.black38, blurRadius: 12, offset: Offset(0, 4))],
          ),
          child: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
            Text(step.text, style: const TextStyle(fontSize: 14)),
            const SizedBox(height: 10),
            Row(children: [
              Text('${index + 1} / $count', style: TextStyle(color: subtleText(context))),
              const Spacer(),
              TextButton(onPressed: tour.skip, child: const Text('Skip tutorial')),
              if (isNext && index > 0) ...[
                const SizedBox(width: 4),
                OutlinedButton(onPressed: tour.back, child: const Text('Back')),
              ],
              if (isNext) ...[
                const SizedBox(width: 4),
                FilledButton(onPressed: tour.next, child: Text(index == count - 1 ? 'Done' : 'Next')),
              ],
            ]),
          ]),
        ),
      ),
    );
  }
}
