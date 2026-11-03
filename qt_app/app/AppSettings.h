// QSettings("BOSL", "SharkEye_App") facade for QML. Same keys, same string encodings and
// same seeded defaults as sharkeye_app.ensure_app_settings(), so the Qt app and the Python
// app read each other's settings on the same machine.
#pragma once

#include <QColor>
#include <QObject>
#include <QSettings>
#include <QStringList>
#include <QVariantMap>
#include <qqml.h>

class AppSettings : public QObject {
  Q_OBJECT
  QML_ELEMENT
  QML_SINGLETON
  Q_PROPERTY(double confidenceThreshold READ confidenceThreshold WRITE setConfidenceThreshold NOTIFY changed)
  Q_PROPERTY(int minFrames READ minFrames WRITE setMinFrames NOTIFY changed)
  Q_PROPERTY(int playbackMinFrames READ playbackMinFrames WRITE setPlaybackMinFrames NOTIFY changed)
  Q_PROPERTY(double playbackSpeed READ playbackSpeed WRITE setPlaybackSpeed NOTIFY changed)
  Q_PROPERTY(bool autoUpload READ autoUpload WRITE setAutoUpload NOTIFY changed)
  Q_PROPERTY(bool ignoreUpdate READ ignoreUpdate WRITE setIgnoreUpdate NOTIFY changed)
  Q_PROPERTY(QStringList detectionLabels READ detectionLabels WRITE setDetectionLabels NOTIFY changed)
  Q_PROPERTY(QString lastDroneType READ lastDroneType WRITE setLastDroneType NOTIFY changed)
  Q_PROPERTY(QString lastFlightLocation READ lastFlightLocation WRITE setLastFlightLocation NOTIFY changed)
  Q_PROPERTY(bool reviewShowBoxes READ reviewShowBoxes WRITE setReviewShowBoxes NOTIFY changed)
  Q_PROPERTY(bool reviewShowConfidence READ reviewShowConfidence WRITE setReviewShowConfidence NOTIFY changed)
  Q_PROPERTY(QString annotationColor READ annotationColor WRITE setAnnotationColor NOTIFY changed)
  Q_PROPERTY(int boxThickness READ boxThickness WRITE setBoxThickness NOTIFY changed)
  Q_PROPERTY(int textThickness READ textThickness WRITE setTextThickness NOTIFY changed)
  Q_PROPERTY(double textScale READ textScale WRITE setTextScale NOTIFY changed)
  Q_PROPERTY(QVariantMap droneSettings READ droneSettings NOTIFY changed)
  Q_PROPERTY(QStringList droneNames READ droneNames NOTIFY changed)
  Q_PROPERTY(bool tutorialSeen READ tutorialSeen WRITE setTutorialSeen NOTIFY changed)

 public:
  static constexpr double kDefaultConfidence = 0.40;
  static constexpr int kDefaultMinFrames = 5;
  static constexpr double kDefaultPlaybackSpeed = 0.5;
  static const QStringList kDefaultLabels;

  explicit AppSettings(QObject* parent = nullptr);

  double confidenceThreshold() const;
  void setConfidenceThreshold(double v);
  int minFrames() const;
  void setMinFrames(int v);
  int playbackMinFrames() const;
  void setPlaybackMinFrames(int v);
  double playbackSpeed() const;
  void setPlaybackSpeed(double v);
  bool autoUpload() const;
  void setAutoUpload(bool v);
  bool ignoreUpdate() const;
  void setIgnoreUpdate(bool v);
  QStringList detectionLabels() const;
  void setDetectionLabels(const QStringList& v);
  QString lastDroneType() const;
  void setLastDroneType(const QString& v);
  QString lastFlightLocation() const;
  void setLastFlightLocation(const QString& v);
  bool reviewShowBoxes() const;
  void setReviewShowBoxes(bool v);
  bool reviewShowConfidence() const;
  void setReviewShowConfidence(bool v);
  QString annotationColor() const;  // "r,g,b" as the Python app stores it
  void setAnnotationColor(const QString& v);
  int boxThickness() const;
  void setBoxThickness(int v);
  int textThickness() const;
  void setTextThickness(int v);
  double textScale() const;
  void setTextScale(double v);
  bool tutorialSeen() const;
  void setTutorialSeen(bool v);

  // drone_settings JSON: {name: {"Resolution": {"(w, h)": fov_radians}}}
  QVariantMap droneSettings() const;
  QStringList droneNames() const;
  Q_INVOKABLE QVariantList droneResolutions(const QString& drone) const;  // [{width,height,fov}]
  Q_INVOKABLE double fovRadians(const QString& drone, int width, int height) const;  // <0 if none
  // Returns an error message, or "" on success (add_drone_to_settings).
  Q_INVOKABLE QString addDrone(const QString& drone, int width, int height, double fovRadians);
  Q_INVOKABLE void removeResolution(const QString& drone, int width, int height);
  Q_INVOKABLE void removeDrone(const QString& drone);
  Q_INVOKABLE void resetDroneSettings();

  Q_INVOKABLE QColor annotationQColor() const;
  Q_INVOKABLE void resetAccessibility();
  Q_INVOKABLE void sync();

 signals:
  void changed();

 private:
  void seedDefaults();
  void writeDroneSettings(const QVariantMap& map);
  QString str(const QString& key, const QString& def = {}) const;
  void put(const QString& key, const QVariant& v);

  mutable QSettings s_;
};
