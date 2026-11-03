// "Processing Preview" (create_progress_dialog): live frame, progress bar, status + timer,
// Cancel Processing. The preview is a Flutter Texture backed by the decoder's pixel buffer.
import 'package:flutter/material.dart';

import '../core/processing_controller.dart';
import 'theme.dart';

class ProcessingKeys {
  static final status = GlobalKey(debugLabel: 'processing.status');
  static final cancel = GlobalKey(debugLabel: 'processing.cancel');
}

class ProcessingDialog extends StatelessWidget {
  const ProcessingDialog({super.key, required this.controller, required this.onCancelRequested, this.cancelEnabled = true});
  final ProcessingController controller;
  final VoidCallback onCancelRequested;
  final bool cancelEnabled;

  @override
  Widget build(BuildContext context) {
    return PopScope(
      canPop: false,
      onPopInvokedWithResult: (didPop, _) {
        if (!didPop && cancelEnabled) onCancelRequested();
      },
      child: Dialog(
        insetPadding: const EdgeInsets.all(24),
        child: SizedBox(
          width: 800,
          height: 620,
          child: ListenableBuilder(
            listenable: controller,
            builder: (context, _) {
              final c = controller;
              final tid = c.previewTextureId;
              return Padding(
                padding: const EdgeInsets.all(8),
                child: Column(children: [
                  Padding(
                    padding: const EdgeInsets.only(bottom: 6),
                    child: Text('Processing Preview', style: Theme.of(context).textTheme.titleMedium),
                  ),
                  Expanded(
                    child: Container(
                      color: Colors.black,
                      alignment: Alignment.center,
                      child: tid == null || !c.previewHasFrame
                          ? const Text('Waiting for first frame…', style: TextStyle(color: Colors.white70))
                          : Center(
                              child: AspectRatio(
                                aspectRatio: c.previewFrameSize.isEmpty ? 16 / 9 : c.previewFrameSize.aspectRatio,
                                child: Stack(fit: StackFit.expand, children: [
                                  Texture(textureId: tid),
                                  CustomPaint(painter: PreviewBoxesPainter(c.previewFrameSize, c.previewBoxes)),
                                ]),
                              ),
                            ),
                    ),
                  ),
                  const SizedBox(height: 8),
                  LinearProgressIndicator(value: c.indeterminate ? null : c.progress, minHeight: 10, borderRadius: BorderRadius.circular(5)),
                  const SizedBox(height: 6),
                  Row(children: [
                    Expanded(
                      child: Text(
                        key: ProcessingKeys.status,
                        c.status + (c.videoCount > 1 ? '  (video ${c.currentIndex + 1}/${c.videoCount}: ${c.currentVideo})' : ''),
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                    Text(c.elapsedClock),
                  ]),
                  const SizedBox(height: 8),
                  QButton('Cancel Processing', key: ProcessingKeys.cancel, expand: true, onPressed: cancelEnabled ? onCancelRequested : null),
                ]),
              );
            },
          ),
        ),
      ),
    );
  }
}

/// draw_bounding_boxes: green box + "Shark: 0.87" over the live preview (source px -> view).
class PreviewBoxesPainter extends CustomPainter {
  PreviewBoxesPainter(this.frameSize, this.boxes);
  final Size frameSize;
  final List<List<double>> boxes;

  @override
  void paint(Canvas canvas, Size size) {
    if (frameSize.isEmpty || boxes.isEmpty) return;
    final sx = size.width / frameSize.width, sy = size.height / frameSize.height;
    const green = Color(0xFF00FF00);
    final pen = Paint()
      ..color = green
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2;
    for (final b in boxes) {
      final r = Rect.fromCenter(center: Offset(b[0] * sx, b[1] * sy), width: b[2] * sx, height: b[3] * sy);
      canvas.drawRect(r, pen);
      final tp = TextPainter(
        text: TextSpan(text: 'Shark: ${b[4].toStringAsFixed(2)}', style: const TextStyle(color: green, fontSize: 14, fontWeight: FontWeight.w600)),
        textDirection: TextDirection.ltr,
      )..layout();
      tp.paint(canvas, Offset(r.left, (r.top - 4 - tp.height).clamp(0, size.height)));
    }
  }

  @override
  bool shouldRepaint(covariant PreviewBoxesPainter old) => old.boxes != boxes || old.frameSize != frameSize;
}
