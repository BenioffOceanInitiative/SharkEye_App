// Owns the ONNX models (MainWindow.setup_model / ModelLoader equivalent). Loading and the
// warm-up inference happen on a worker thread so the Home screen stays responsive; the
// "Process Videos" button reads `ready`.
#pragma once

#include <QObject>
#include <QString>
#include <QThread>
#include <memory>
#include <qqml.h>

namespace sharkeye {
class YoloDetector;
class SamSegmenter;
}  // namespace sharkeye

class Engine : public QObject {
  Q_OBJECT
  QML_ELEMENT
  QML_SINGLETON
  Q_PROPERTY(bool ready READ ready NOTIFY readyChanged)
  Q_PROPERTY(bool loading READ loading NOTIFY loadingChanged)
  Q_PROPERTY(QString error READ error NOTIFY errorChanged)
  Q_PROPERTY(QString modelsDir READ modelsDir CONSTANT)
  Q_PROPERTY(bool modelsPresent READ modelsPresent NOTIFY readyChanged)

 public:
  explicit Engine(QObject* parent = nullptr);
  ~Engine() override;

  bool ready() const { return ready_; }
  bool loading() const { return loading_; }
  QString error() const { return error_; }
  QString modelsDir() const;
  bool modelsPresent() const;

  Q_INVOKABLE void load();  // idempotent
  // sample_data/example_footage.mp4 (repo or bundle), or "" if absent. Used by the tutorial.
  Q_INVOKABLE QString sampleVideoPath() const;

  // Worker-thread access (ProcessingController). Valid only while ready().
  sharkeye::YoloDetector& detector() { return *detector_; }
  sharkeye::SamSegmenter& segmenter() { return *segmenter_; }

 signals:
  void readyChanged();
  void loadingChanged();
  void errorChanged();
  void loaded();

 private:
  void finishLoad(QString error);

  std::unique_ptr<sharkeye::YoloDetector> detector_;
  std::unique_ptr<sharkeye::SamSegmenter> segmenter_;
  bool ready_ = false, loading_ = false;
  QString error_;
};
