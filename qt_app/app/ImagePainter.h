// Paints a QImage handed over from C++ (the live preview) — no URL round-trip, no image
// provider; the image is already downscaled by the worker.
#pragma once

#include <QImage>
#include <QQuickPaintedItem>
#include <qqml.h>

class ImagePainter : public QQuickPaintedItem {
  Q_OBJECT
  QML_ELEMENT
  Q_PROPERTY(QImage image READ image WRITE setImage NOTIFY imageChanged)
  Q_PROPERTY(FillMode fillMode READ fillMode WRITE setFillMode NOTIFY fillModeChanged)
  // Where the image was last painted (for overlays drawn in item coordinates).
  Q_PROPERTY(QRectF paintedRect READ paintedRect NOTIFY paintedRectChanged)

 public:
  enum FillMode { Stretch, PreserveAspectFit };
  Q_ENUM(FillMode)

  explicit ImagePainter(QQuickItem* parent = nullptr);

  QImage image() const { return image_; }
  void setImage(const QImage& img);
  FillMode fillMode() const { return fillMode_; }
  void setFillMode(FillMode m);

  QRectF paintedRect() const { return painted_; }
  void paint(QPainter* painter) override;

 protected:
  void geometryChange(const QRectF& newGeometry, const QRectF& oldGeometry) override;

 signals:
  void imageChanged();
  void fillModeChanged();
  void paintedRectChanged();

 private:
  QImage image_;
  FillMode fillMode_ = PreserveAspectFit;
  QRectF painted_;
  void updatePaintedRect();
};
