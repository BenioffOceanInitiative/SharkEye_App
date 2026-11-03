#include "Engine.h"

#include <QDir>
#include <QElapsedTimer>
#include <QFileInfo>
#include <QMetaObject>
#include <QtConcurrent/QtConcurrentRun>
#include <QLoggingCategory>

#include "Paths.h"
#include "sharkeye/models.h"

Q_LOGGING_CATEGORY(lcEngine, "sharkeye.engine")

Engine::Engine(QObject* parent) : QObject(parent) {}
Engine::~Engine() = default;

QString Engine::modelsDir() const { return paths::modelsDir(); }

QString Engine::sampleVideoPath() const { return paths::sampleVideoPath(); }

bool Engine::modelsPresent() const {
  const QString d = paths::modelsDir();
  return QFileInfo::exists(d + "/yolo.onnx") && QFileInfo::exists(d + "/sam_vit_b_encoder.onnx") &&
         QFileInfo::exists(d + "/sam_vit_b_decoder.onnx");
}

void Engine::load() {
  if (ready_ || loading_) return;
  loading_ = true;
  error_.clear();
  emit loadingChanged();
  emit errorChanged();
  const QString dir = paths::modelsDir();
  // Fire-and-forget: the future's result is delivered through finishLoad on the GUI thread.
  (void)QtConcurrent::run([this, dir] {
    QElapsedTimer t;
    t.start();
    QString err;
    try {
      auto det = std::make_unique<sharkeye::YoloDetector>((dir + "/yolo.onnx").toStdString());
      det->WarmUp();
      auto sam = std::make_unique<sharkeye::SamSegmenter>((dir + "/sam_vit_b_encoder.onnx").toStdString(),
                                                          (dir + "/sam_vit_b_decoder.onnx").toStdString());
      detector_ = std::move(det);
      segmenter_ = std::move(sam);
      qCInfo(lcEngine) << "models loaded from" << dir << "in" << t.elapsed() << "ms";
    } catch (const std::exception& e) {
      err = QString::fromUtf8(e.what());
      qCWarning(lcEngine) << "model load failed:" << err;
    }
    QMetaObject::invokeMethod(this, [this, err] { finishLoad(err); }, Qt::QueuedConnection);
  });
}

void Engine::finishLoad(QString error) {
  loading_ = false;
  error_ = error;
  ready_ = error.isEmpty();
  emit loadingChanged();
  emit errorChanged();
  emit readyChanged();
  if (ready_) emit loaded();
}
