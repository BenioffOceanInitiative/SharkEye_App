#include "ProcessingController.h"

#include <algorithm>

#include <QDateTime>
#include <QDir>
#include <QFileInfo>
#include <QLoggingCategory>
#include <QMetaObject>
#include <QTimer>
#include <QtConcurrent/QtConcurrentRun>

#include "Engine.h"
#include "Paths.h"
#include "sharkeye/frame_source_factory.h"
#include "sharkeye/image_util.h"
#include "sharkeye/pipeline.h"

Q_LOGGING_CATEGORY(lcProc, "sharkeye.processing")

namespace {
Engine* g_engine = nullptr;  // set by main() via setEngine; singleton per process
constexpr int kPreviewMaxW = 1280;
}  // namespace

void setProcessingEngine(Engine* e) { g_engine = e; }

ProcessingController::ProcessingController(QObject* parent) : QObject(parent) {
  ticker_ = new QTimer(this);
  ticker_->setInterval(1000);
  connect(ticker_, &QTimer::timeout, this, &ProcessingController::tick);
}

ProcessingController::~ProcessingController() {
  // Never let the process tear down the models while a run is still using them.
  if (pipeline_) pipeline_->Cancel();
  if (worker_.isRunning()) worker_.waitForFinished();
}

QString ProcessingController::currentVideo() const {
  return (current_ >= 0 && current_ < videos_.size()) ? QFileInfo(videos_[current_]).fileName() : QString();
}

QString ProcessingController::elapsed() const {
  if (!timer_.isValid()) return "00:00:00";
  const qint64 s = timer_.elapsed() / 1000;
  return QStringLiteral("%1:%2:%3").arg(s / 3600, 2, 10, QChar('0')).arg((s / 60) % 60, 2, 10, QChar('0')).arg(s % 60, 2, 10, QChar('0'));
}

QVariantList ProcessingController::probeVideos(const QStringList& paths) {
  QVariantList out;
  for (const QString& p : paths) {
    QVariantMap m{{"path", p}, {"ok", false}};
    try {
      auto src = sharkeye::OpenFrameSource(p.toStdString());
      const auto info = src->Info();
      m["ok"] = info.width > 0 && info.height > 0;
      m["width"] = info.width;
      m["height"] = info.height;
      m["fps"] = info.fps;
      m["frames"] = static_cast<qlonglong>(info.total_frames);
    } catch (const std::exception& e) {
      m["error"] = QString::fromUtf8(e.what());
    }
    out << m;
  }
  return out;
}

void ProcessingController::setStatus(const QString& s) {
  if (status_ == s) return;
  status_ = s;
  emit statusChanged();
}

bool ProcessingController::start(const QStringList& videos, const QString& drone, double altitudeM,
                                 const QString& flightLocation, const QVariantMap& fovByPath,
                                 double confidenceThreshold, int minFrames, bool exportSharkFrames) {
  if (running_ || videos.isEmpty() || !g_engine || !g_engine->ready()) return false;
  videos_ = videos;
  drone_ = drone;
  altitude_ = altitudeM;
  location_ = flightLocation;
  fovByPath_ = fovByPath;
  confidence_ = confidenceThreshold;
  minFrames_ = minFrames;
  exportFrames_ = exportSharkFrames;

  // results/<MMDDYYYY_HHMMSS>/ + experiment_note.txt seeded with the video names.
  experimentId_ = QDateTime::currentDateTime().toString("MMddyyyy_HHmmss");
  experimentDir_ = paths::resultsDir() + "/" + experimentId_;
  QDir().mkpath(experimentDir_);
  QStringList names;
  for (const QString& v : videos_) names << QFileInfo(v).fileName();
  QFile note(experimentDir_ + "/experiment_note.txt");
  if (note.open(QIODevice::WriteOnly | QIODevice::Text)) note.write(names.join(", ").toUtf8());

  running_ = true;
  finalizing_ = false;
  cancelRequested_ = false;
  current_ = -1;
  sharks_ = 0;
  progress_ = 0;
  indeterminate_ = true;
  preview_ = QImage();
  timer_.start();
  ticker_->start();
  emit runningChanged();
  emit progressChanged();
  emit previewChanged();
  setStatus("Running Inference");
  processNext();
  return true;
}

void ProcessingController::cancel() {
  if (!running_) return;
  cancelRequested_ = true;
  setStatus("Cancelling…");
  if (pipeline_) pipeline_->Cancel();
}

void ProcessingController::processNext() {
  ++current_;
  if (cancelRequested_ || current_ >= videos_.size()) {
    running_ = false;
    ticker_->stop();
    const bool wasCancelled = cancelRequested_;
    if (wasCancelled) {
      QDir(experimentDir_).removeRecursively();  // cancel_processing deletes the whole run
    }
    pipeline_.reset();
    emit progressChanged();
    emit runningChanged();
    if (wasCancelled) emit cancelled();
    else emit finished(experimentDir_, sharks_, elapsed());
    return;
  }
  const QString path = videos_[current_];
  indeterminate_ = true;
  videoFraction_ = 0;
  emit progressChanged();
  emit videoStarted(current_, path);

  sharkeye::RunRequest req;
  req.video_path = path.toStdString();
  req.output_dir = experimentDir_.toStdString();
  req.drone_name = drone_.toStdString();
  req.flight_location = location_.toStdString();
  req.altitude_m = altitude_;
  req.fov_radians = fovByPath_.value(path, 1.274090354).toDouble();
  req.confidence_threshold = confidence_;
  req.min_frames = minFrames_;
  req.export_shark_frames = exportFrames_;

  pipeline_ = std::make_shared<sharkeye::Pipeline>(g_engine->detector(), g_engine->segmenter());
  auto pipeline = pipeline_;
  const int index = current_;

  worker_ = QtConcurrent::run([this, pipeline, req, index, path] {
    bool ok = true;
    int tracks = 0, sharks = 0;
    QString error;
    try {
      auto source = sharkeye::OpenFrameSource(req.video_path);
      sharkeye::Callbacks cb;
      cb.on_log = [this](const std::string& line) {
        const QString q = QString::fromStdString(line);
        qCInfo(lcProc).noquote() << q;
        QMetaObject::invokeMethod(this, [this, q] { emit logLine(q); }, Qt::QueuedConnection);
      };
      cb.on_progress = [this](int64_t, int64_t current, int64_t total, int sharksSoFar, const char* st) {
        const double frac = total > 0 ? double(current) / double(total) : 0.0;
        const QString status = QString::fromUtf8(st);
        QMetaObject::invokeMethod(this, [this, frac, status, sharksSoFar] {
          indeterminate_ = false;
          videoFraction_ = frac;
          const int done = current_;
          progress_ = (done + 0.9 * videoFraction_) / std::max(1, static_cast<int>(videos_.size()));
          if (status.startsWith("segmenting")) setStatus("Finalizing: " + status);
          else if (status == "done") setStatus("Finalizing");
          else setStatus("Running Inference");
          emit progressChanged();
        }, Qt::QueuedConnection);
      };
      cb.on_preview = [this](const sharkeye::Frame& f) {
        // Shrink on the worker before handing pixels to the GUI (never ship a 5.3K frame).
        int w = f.width, h = f.height;
        if (w > kPreviewMaxW) { h = h * kPreviewMaxW / w; w = kPreviewMaxW; }
        const sharkeye::Image small = sharkeye::ResizeBgra(f, w, h);
        QImage img(small.data.data(), w, h, w * 4, QImage::Format_ARGB32);
        QImage copy = img.copy();  // detach from the worker buffer
        QMetaObject::invokeMethod(this, [this, copy] {
          preview_ = copy;
          emit previewChanged();
        }, Qt::QueuedConnection);
      };
      const auto result = pipeline->Run(*source, req, cb);
      tracks = static_cast<int>(result.tracks.size());
      for (const auto& t : result.tracks) if (t.significant) ++sharks;
      for (const auto& t : result.tracks) {
        if (t.significant && t.mask_path.empty())
          qCWarning(lcProc) << "SAM did not run, box length kept: track" << t.track_id << path;
      }
    } catch (const std::exception& e) {
      ok = false;
      error = QString::fromUtf8(e.what());
      qCWarning(lcProc) << "video failed:" << path << error;
    }
    QMetaObject::invokeMethod(this, [this, index, ok, tracks, sharks, error] {
      onVideoDone(index, ok, tracks, sharks, error);
    }, Qt::QueuedConnection);
  });
}

void ProcessingController::onVideoDone(int index, bool ok, int tracks, int sharks, QString error) {
  if (ok) {
    sharks_ += sharks;
    emit videoFinished(index, videos_[index], tracks);
  } else {
    emit videoFailed(index, videos_[index], error);
  }
  progress_ = double(index + 1) / std::max(1, static_cast<int>(videos_.size()));
  emit progressChanged();
  processNext();
}
