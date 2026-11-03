// Review clip playback (FramePlayer + _JpegFrameSequence): the shark_frames/<video>_<id>/
// JPEGs are read once as compressed bytes and decoded on demand with a one-frame-ahead
// prefetch, so stepping/playing never shows a blank between frames. The current frame is a
// QImage painted by ImagePainter; the overlay geometry is published alongside it.
#pragma once

#include <QFuture>
#include <QImage>
#include <QObject>
#include <QTimer>
#include <QVariantList>
#include <QVector>
#include <qqml.h>

class ClipPlayer : public QObject {
  Q_OBJECT
  QML_ELEMENT
  Q_PROPERTY(int count READ count NOTIFY clipChanged)
  Q_PROPERTY(int index READ index WRITE setIndex NOTIFY indexChanged)
  Q_PROPERTY(bool playing READ playing WRITE setPlaying NOTIFY playingChanged)
  Q_PROPERTY(double speed READ speed WRITE setSpeed NOTIFY speedChanged)
  Q_PROPERTY(QImage image READ image NOTIFY frameChanged)
  Q_PROPERTY(bool hasBox READ hasBox NOTIFY frameChanged)
  Q_PROPERTY(double boxX READ boxX NOTIFY frameChanged)   // normalized cx
  Q_PROPERTY(double boxY READ boxY NOTIFY frameChanged)
  Q_PROPERTY(double boxW READ boxW NOTIFY frameChanged)
  Q_PROPERTY(double boxH READ boxH NOTIFY frameChanged)
  Q_PROPERTY(double confidence READ confidence NOTIFY frameChanged)
  Q_PROPERTY(double lengthFt READ lengthFt NOTIFY frameChanged)
  Q_PROPERTY(int longestIndex READ longestIndex NOTIFY clipChanged)
  Q_PROPERTY(QString error READ error NOTIFY clipChanged)

 public:
  explicit ClipPlayer(QObject* parent = nullptr);

  // Loads a clip dir (empty = clear). `fallbackImage` shows when there is no clip.
  Q_INVOKABLE void load(const QString& clipDir, const QString& fallbackImage);
  Q_INVOKABLE void step(int delta);
  Q_INVOKABLE void togglePlay();

  int count() const { return frames_.size(); }
  int index() const { return index_; }
  void setIndex(int i);
  bool playing() const { return timer_.isActive(); }
  void setPlaying(bool p);
  double speed() const { return speed_; }
  void setSpeed(double s);
  QImage image() const { return image_; }
  bool hasBox() const;
  double boxX() const;
  double boxY() const;
  double boxW() const;
  double boxH() const;
  double confidence() const;
  double lengthFt() const;
  int longestIndex() const { return longestIndex_; }
  QString error() const { return error_; }

 signals:
  void clipChanged();
  void indexChanged();
  void playingChanged();
  void speedChanged();
  void frameChanged();

 private:
  struct Frame {
    QByteArray jpeg;
    bool hasBox = false;
    double x = 0, y = 0, w = 0, h = 0, conf = 0, length = 0, tMs = 0;
  };
  void showIndex(int i);
  QImage decode(int i);
  void prefetch(int i);

  QVector<Frame> frames_;
  int index_ = 0;
  int longestIndex_ = -1;
  double speed_ = 0.5;
  QImage image_;
  QString error_;
  QTimer timer_;
  // one-ahead decode cache
  int cachedIndex_ = -1;
  QImage cached_;
  QFuture<QImage> prefetch_;
  int prefetchIndex_ = -1;
  quint64 generation_ = 0;
};
