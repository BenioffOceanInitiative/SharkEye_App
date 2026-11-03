#include "ClipPlayer.h"

#include <QDir>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QtConcurrent/QtConcurrentRun>

ClipPlayer::ClipPlayer(QObject* parent) : QObject(parent) {
  timer_.setTimerType(Qt::PreciseTimer);
  connect(&timer_, &QTimer::timeout, this, [this] { if (count() > 1) showIndex((index_ + 1) % count()); });
}

void ClipPlayer::load(const QString& clipDir, const QString& fallbackImage) {
  timer_.stop();
  ++generation_;
  frames_.clear();
  error_.clear();
  cachedIndex_ = -1;
  cached_ = QImage();
  longestIndex_ = -1;
  index_ = 0;

  if (!clipDir.isEmpty()) {
    QFile meta(clipDir + "/meta.json");
    QJsonObject m;
    if (meta.open(QIODevice::ReadOnly)) m = QJsonDocument::fromJson(meta.readAll()).object();
    longestIndex_ = m.value("longest_index").isNull() ? -1 : m.value("longest_index").toInt(-1);
    const QJsonArray metaFrames = m.value("frames").toArray();
    const QStringList names = QDir(clipDir).entryList({"frame_*.jpg"}, QDir::Files, QDir::Name);
    frames_.reserve(names.size());
    for (int i = 0; i < names.size(); ++i) {
      Frame f;
      QFile jf(clipDir + "/" + names[i]);
      if (!jf.open(QIODevice::ReadOnly)) continue;
      f.jpeg = jf.readAll();
      QFile lf(clipDir + "/" + names[i].chopped(4) + ".txt");
      if (lf.open(QIODevice::ReadOnly)) {
        const QStringList p = QString::fromUtf8(lf.readAll()).trimmed().split(' ', Qt::SkipEmptyParts);
        if (p.size() >= 5) { f.hasBox = true; f.x = p[1].toDouble(); f.y = p[2].toDouble(); f.w = p[3].toDouble(); f.h = p[4].toDouble(); }
      }
      if (i < metaFrames.size() && metaFrames[i].isObject()) {
        const QJsonObject mf = metaFrames[i].toObject();
        f.conf = mf.value("conf").toDouble();
        f.length = mf.value("length").toDouble();
        f.tMs = mf.value("t_ms").toDouble();
      }
      frames_ << f;
    }
    if (frames_.isEmpty()) error_ = "No frames in " + clipDir;
  }
  if (frames_.isEmpty() && !fallbackImage.isEmpty()) {
    Frame f;
    QFile jf(fallbackImage);
    if (jf.open(QIODevice::ReadOnly)) { f.jpeg = jf.readAll(); frames_ << f; error_.clear(); }
  }
  emit clipChanged();
  emit playingChanged();
  if (!frames_.isEmpty()) showIndex(0);
  else { image_ = QImage(); emit frameChanged(); emit indexChanged(); }
}

QImage ClipPlayer::decode(int i) {
  if (i < 0 || i >= frames_.size()) return {};
  return QImage::fromData(frames_[i].jpeg, "JPG").convertToFormat(QImage::Format_RGB32);
}

void ClipPlayer::prefetch(int i) {
  if (i < 0 || i >= frames_.size() || i == cachedIndex_ || i == prefetchIndex_) return;
  prefetchIndex_ = i;
  const QByteArray bytes = frames_[i].jpeg;
  const quint64 gen = generation_;
  prefetch_ = QtConcurrent::run([bytes] { return QImage::fromData(bytes, "JPG").convertToFormat(QImage::Format_RGB32); });
  prefetch_.then(this, [this, i, gen](QImage img) {
    if (gen != generation_) return;
    cachedIndex_ = i;
    cached_ = img;
    prefetchIndex_ = -1;
  });
}

void ClipPlayer::showIndex(int i) {
  if (frames_.isEmpty()) return;
  i = ((i % frames_.size()) + frames_.size()) % frames_.size();
  if (i == cachedIndex_ && !cached_.isNull()) image_ = cached_;
  else image_ = decode(i);   // ~3 ms at 1080p; the previous frame stays painted until this returns
  index_ = i;
  emit frameChanged();
  emit indexChanged();
  if (frames_.size() > 1) prefetch((i + 1) % frames_.size());
}

void ClipPlayer::setIndex(int i) {
  if (frames_.isEmpty() || i == index_) return;
  showIndex(i);
}

void ClipPlayer::step(int delta) { if (!frames_.isEmpty()) showIndex(index_ + delta); }

void ClipPlayer::setPlaying(bool p) {
  if (p == playing()) return;
  if (p && frames_.size() > 1) timer_.start(static_cast<int>(100.0 / qMax(0.1, speed_)));
  else timer_.stop();
  emit playingChanged();
}

void ClipPlayer::togglePlay() { setPlaying(!playing()); }

void ClipPlayer::setSpeed(double s) {
  if (qFuzzyCompare(s, speed_)) return;
  speed_ = s;
  if (timer_.isActive()) timer_.setInterval(static_cast<int>(100.0 / qMax(0.1, speed_)));
  emit speedChanged();
}

bool ClipPlayer::hasBox() const { return index_ < frames_.size() && frames_[index_].hasBox; }
double ClipPlayer::boxX() const { return hasBox() ? frames_[index_].x : 0; }
double ClipPlayer::boxY() const { return hasBox() ? frames_[index_].y : 0; }
double ClipPlayer::boxW() const { return hasBox() ? frames_[index_].w : 0; }
double ClipPlayer::boxH() const { return hasBox() ? frames_[index_].h : 0; }
double ClipPlayer::confidence() const { return index_ < frames_.size() ? frames_[index_].conf : 0; }
double ClipPlayer::lengthFt() const { return index_ < frames_.size() ? frames_[index_].length : 0; }
