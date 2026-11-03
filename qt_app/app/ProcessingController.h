// The video queue + worker thread (MainWindow.process_next_video / VideoProcessingWorker).
// Runs the shared C++ pipeline on a QThread; every signal below is emitted on the GUI thread.
#pragma once

#include <QElapsedTimer>
#include <QFuture>
#include <QImage>
#include <QObject>
#include <QStringList>
#include <QThread>
#include <QVariantList>
#include <atomic>
#include <memory>
#include <qqml.h>

namespace sharkeye {
class Pipeline;
}

class Engine;

class ProcessingController : public QObject {
  Q_OBJECT
  QML_ELEMENT
  QML_SINGLETON
  Q_PROPERTY(bool running READ running NOTIFY runningChanged)
  Q_PROPERTY(bool finalizing READ finalizing NOTIFY statusChanged)
  Q_PROPERTY(QString status READ status NOTIFY statusChanged)
  Q_PROPERTY(double progress READ progress NOTIFY progressChanged)   // 0..1 over the whole queue
  Q_PROPERTY(bool indeterminate READ indeterminate NOTIFY progressChanged)
  Q_PROPERTY(int currentIndex READ currentIndex NOTIFY progressChanged)
  Q_PROPERTY(int videoCount READ videoCount NOTIFY progressChanged)
  Q_PROPERTY(QString currentVideo READ currentVideo NOTIFY progressChanged)
  Q_PROPERTY(int sharksDetected READ sharksDetected NOTIFY progressChanged)
  Q_PROPERTY(QString elapsed READ elapsed NOTIFY tick)
  Q_PROPERTY(QString experimentDir READ experimentDir NOTIFY runningChanged)
  Q_PROPERTY(QString experimentId READ experimentId NOTIFY runningChanged)
  Q_PROPERTY(QImage preview READ preview NOTIFY previewChanged)

 public:
  explicit ProcessingController(QObject* parent = nullptr);
  ~ProcessingController() override;

  // Probes each file with the platform decoder. Returns [{path, width, height, fps, frames, ok}].
  Q_INVOKABLE QVariantList probeVideos(const QStringList& paths);
  // Starts the queue. fovByPath maps video path -> horizontal FOV in radians.
  Q_INVOKABLE bool start(const QStringList& videos, const QString& drone, double altitudeM,
                         const QString& flightLocation, const QVariantMap& fovByPath,
                         double confidenceThreshold, int minFrames, bool exportSharkFrames);
  Q_INVOKABLE void cancel();  // deletes the run folder, like cancel_processing

  bool running() const { return running_; }
  bool finalizing() const { return finalizing_; }
  QString status() const { return status_; }
  double progress() const { return progress_; }
  bool indeterminate() const { return indeterminate_; }
  int currentIndex() const { return current_; }
  int videoCount() const { return videos_.size(); }
  QString currentVideo() const;
  int sharksDetected() const { return sharks_; }
  QString elapsed() const;
  QString experimentDir() const { return experimentDir_; }
  QString experimentId() const { return experimentId_; }
  QImage preview() const { return preview_; }

 signals:
  void runningChanged();
  void statusChanged();
  void progressChanged();
  void previewChanged();
  void tick();
  void videoStarted(int index, const QString& path);
  void videoFinished(int index, const QString& path, int tracks);
  void videoFailed(int index, const QString& path, const QString& error);
  // All videos done (not cancelled). `sharks` = sum of significant tracks.
  void finished(const QString& experimentDir, int sharks, const QString& elapsed);
  void cancelled();
  void logLine(const QString& line);

 private:
  void processNext();
  void onVideoDone(int index, bool ok, int tracks, int sharks, QString error);
  void setStatus(const QString& s);

  QStringList videos_;
  QVariantMap fovByPath_;
  QString drone_, location_, experimentDir_, experimentId_;
  double altitude_ = 40, confidence_ = 0.4;
  int minFrames_ = 5;
  bool exportFrames_ = true;

  bool running_ = false, finalizing_ = false, indeterminate_ = true, cancelRequested_ = false;
  QString status_;
  double progress_ = 0, videoFraction_ = 0;
  int current_ = -1, sharks_ = 0;
  QImage preview_;
  QElapsedTimer timer_;
  QTimer* ticker_ = nullptr;

  QFuture<void> worker_;                           // the current video's pipeline run
  std::shared_ptr<sharkeye::Pipeline> pipeline_;  // alive while a video runs
};
