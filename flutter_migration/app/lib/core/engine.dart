// Owns the ONNX models (MainWindow.setup_model / ModelLoader equivalent). Loading and the
// warm-up inference happen on a native worker thread so the Home screen stays responsive;
// the "Process Videos" button reads `ready`.
import 'package:flutter/foundation.dart';
import 'package:path/path.dart' as p;
import 'package:sharkeye_native/sharkeye_native.dart';

import 'paths.dart';

class Engine extends ChangeNotifier {
  Engine._();
  static final Engine instance = Engine._();

  bool _ready = false;
  bool _loading = false;
  String? _error;

  bool get ready => _ready;
  bool get loading => _loading;
  String? get error => _error;
  String get modelsDir => Paths.modelsDir;
  bool get modelsPresent => Paths.modelsPresent;

  Future<void> load() async {
    if (_ready || _loading) return;
    _loading = true;
    _error = null;
    notifyListeners();
    final dir = Paths.modelsDir;
    final watch = Stopwatch()..start();
    try {
      if (!Paths.modelsPresent) {
        throw StateError('Model files not found in $dir\n'
            'Run flutter_migration/export_models.py or set SHARKEYE_MODELS_DIR.');
      }
      await SharkeyeNative.instance.loadModels(
        detectorOnnx: p.join(dir, 'yolo.onnx'),
        samEncoderOnnx: p.join(dir, 'sam_vit_b_encoder.onnx'),
        samDecoderOnnx: p.join(dir, 'sam_vit_b_decoder.onnx'),
      );
      _ready = true;
      debugPrint('[sharkeye] models ready in ${watch.elapsedMilliseconds} ms from $dir');
    } catch (e) {
      _error = e.toString();
      debugPrint('[sharkeye] model load failed: $e');
    } finally {
      _loading = false;
      notifyListeners();
    }
  }
}
