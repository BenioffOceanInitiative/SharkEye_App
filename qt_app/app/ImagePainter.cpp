#include "ImagePainter.h"

#include <QPainter>

ImagePainter::ImagePainter(QQuickItem* parent) : QQuickPaintedItem(parent) {
  setRenderTarget(QQuickPaintedItem::FramebufferObject);
}

void ImagePainter::setImage(const QImage& img) {
  image_ = img;
  emit imageChanged();
  updatePaintedRect();
  update();
}

void ImagePainter::geometryChange(const QRectF& n, const QRectF& o) {
  QQuickPaintedItem::geometryChange(n, o);
  updatePaintedRect();
}

void ImagePainter::updatePaintedRect() {
  QRectF target(0, 0, width(), height());
  if (!image_.isNull() && fillMode_ == PreserveAspectFit) {
    const QSizeF s = QSizeF(image_.size()).scaled(target.size(), Qt::KeepAspectRatio);
    target = QRectF(QPointF((width() - s.width()) / 2, (height() - s.height()) / 2), s);
  }
  if (target == painted_) return;
  painted_ = target;
  emit paintedRectChanged();
}

void ImagePainter::setFillMode(FillMode m) {
  if (fillMode_ == m) return;
  fillMode_ = m;
  emit fillModeChanged();
  updatePaintedRect();
  update();
}

void ImagePainter::paint(QPainter* p) {
  if (image_.isNull()) return;
  p->setRenderHint(QPainter::SmoothPixmapTransform);
  p->drawImage(painted_, image_);
}
