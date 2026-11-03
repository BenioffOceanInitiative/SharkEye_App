#include "AppSettings.h"

#include <QColor>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QRegularExpression>
#include <cmath>

const QStringList AppSettings::kDefaultLabels = {"Shark", "Kelp", "Dolphin", "Surfer", "Boat",
                                                 "Bird", "Duplicate", "Glare", "None", "Other"};

namespace {

// tracking.DEFAULT_DRONE_SETTINGS
QVariantMap defaultDroneSettings() {
  auto rad = [](double deg) { return deg * M_PI / 180.0; };
  QVariantMap mavic{{"Resolution", QVariantMap{{"(2688, 1512)", rad(73)}}}};
  QVariantMap air2s{{"Resolution", QVariantMap{{"(2688, 1512)", rad(63.5)}, {"(5472, 3078)", rad(82.9)}}}};
  return {{"Mavic 2 Pro", mavic}, {"Air 2S", air2s}};
}

QString resKey(int w, int h) { return QStringLiteral("(%1, %2)").arg(w).arg(h); }

}  // namespace

AppSettings::AppSettings(QObject* parent) : QObject(parent), s_("BOSL", "SharkEye_App") {
  seedDefaults();
}

void AppSettings::seedDefaults() {
  if (str("drone_settings").isEmpty()) writeDroneSettings(defaultDroneSettings());
  if (str("confidence_threshold").isEmpty()) put("confidence_threshold", "0.40");
  if (str("min_frames").isEmpty()) put("min_frames", "5");
  if (str("playback_min_frames").isEmpty()) put("playback_min_frames", "5");
  if (str("playback_speed").isEmpty()) put("playback_speed", QString::number(kDefaultPlaybackSpeed));
  if (str("enable_auto_upload").isEmpty()) put("enable_auto_upload", "false");
  if (str("ignore_update").isEmpty()) put("ignore_update", "false");
  if (str("detection_labels").isEmpty()) setDetectionLabels(kDefaultLabels);
}

QString AppSettings::str(const QString& key, const QString& def) const {
  return s_.value(key, def).toString();
}
void AppSettings::put(const QString& key, const QVariant& v) {
  s_.setValue(key, v);
  emit changed();
}
void AppSettings::sync() { s_.sync(); }

double AppSettings::confidenceThreshold() const { return str("confidence_threshold", "0.40").toDouble(); }
void AppSettings::setConfidenceThreshold(double v) { put("confidence_threshold", QString::number(v, 'f', 2)); }
int AppSettings::minFrames() const { return str("min_frames", "5").toInt(); }
void AppSettings::setMinFrames(int v) { put("min_frames", QString::number(v)); }
int AppSettings::playbackMinFrames() const { return str("playback_min_frames", "5").toInt(); }
void AppSettings::setPlaybackMinFrames(int v) { put("playback_min_frames", QString::number(v)); }
double AppSettings::playbackSpeed() const { return str("playback_speed", "0.5").toDouble(); }
void AppSettings::setPlaybackSpeed(double v) { put("playback_speed", QString::number(v)); }
bool AppSettings::autoUpload() const { return str("enable_auto_upload", "false").toLower() == "true"; }
void AppSettings::setAutoUpload(bool v) { put("enable_auto_upload", v ? "true" : "false"); }
bool AppSettings::ignoreUpdate() const { return str("ignore_update", "false").toLower() == "true"; }
void AppSettings::setIgnoreUpdate(bool v) { put("ignore_update", v ? "true" : "false"); }
QString AppSettings::lastDroneType() const { return str("last_drone_type"); }
void AppSettings::setLastDroneType(const QString& v) { put("last_drone_type", v); }
QString AppSettings::lastFlightLocation() const { return str("last_flight_location"); }
void AppSettings::setLastFlightLocation(const QString& v) { put("last_flight_location", v); }
bool AppSettings::reviewShowBoxes() const { return str("review_show_boxes", "true").toLower() != "false"; }
void AppSettings::setReviewShowBoxes(bool v) { put("review_show_boxes", v ? "true" : "false"); }
bool AppSettings::reviewShowConfidence() const { return str("review_show_confidence", "true").toLower() != "false"; }
void AppSettings::setReviewShowConfidence(bool v) { put("review_show_confidence", v ? "true" : "false"); }
QString AppSettings::annotationColor() const { return str("annotation_color", "255,96,31"); }
void AppSettings::setAnnotationColor(const QString& v) { s_.remove("review_box_color"); put("annotation_color", v); }
int AppSettings::boxThickness() const { return str("box_thickness", "2").toInt(); }
void AppSettings::setBoxThickness(int v) { put("box_thickness", QString::number(v)); }
int AppSettings::textThickness() const { return str("text_thickness", "2").toInt(); }
void AppSettings::setTextThickness(int v) { put("text_thickness", QString::number(v)); }
double AppSettings::textScale() const { return str("text_scale", "2.0").toDouble(); }
void AppSettings::setTextScale(double v) { put("text_scale", QString::number(v)); }
bool AppSettings::tutorialSeen() const { return str("tutorial_seen", "false").toLower() == "true"; }
void AppSettings::setTutorialSeen(bool v) { put("tutorial_seen", v ? "true" : "false"); }

QColor AppSettings::annotationQColor() const {
  const QStringList p = annotationColor().split(',');
  if (p.size() == 3) return QColor(p[0].trimmed().toInt(), p[1].trimmed().toInt(), p[2].trimmed().toInt());
  return QColor(255, 96, 31);
}

void AppSettings::resetAccessibility() {
  put("annotation_color", "255,96,31");
  put("box_thickness", "2");
  put("text_thickness", "2");
  put("text_scale", "2.0");
}

QStringList AppSettings::detectionLabels() const {
  const auto doc = QJsonDocument::fromJson(str("detection_labels").toUtf8());
  QStringList out;
  for (const auto& v : doc.array())
    if (v.isString()) out << v.toString();
  return out.isEmpty() ? kDefaultLabels : out;
}
void AppSettings::setDetectionLabels(const QStringList& v) {
  put("detection_labels", QString::fromUtf8(QJsonDocument(QJsonArray::fromStringList(v)).toJson(QJsonDocument::Compact)));
}

QVariantMap AppSettings::droneSettings() const {
  const auto doc = QJsonDocument::fromJson(str("drone_settings").toUtf8());
  const QVariantMap m = doc.object().toVariantMap();
  return m.isEmpty() ? defaultDroneSettings() : m;
}
void AppSettings::writeDroneSettings(const QVariantMap& map) {
  put("drone_settings", QString::fromUtf8(QJsonDocument(QJsonObject::fromVariantMap(map)).toJson(QJsonDocument::Compact)));
}
void AppSettings::resetDroneSettings() { writeDroneSettings(defaultDroneSettings()); }
QStringList AppSettings::droneNames() const { return droneSettings().keys(); }

QVariantList AppSettings::droneResolutions(const QString& drone) const {
  QVariantList out;
  const QVariantMap res = droneSettings().value(drone).toMap().value("Resolution").toMap();
  static const QRegularExpression re(R"(\(\s*(\d+)\s*,\s*(\d+)\s*\))");
  for (auto it = res.cbegin(); it != res.cend(); ++it) {
    const auto m = re.match(it.key());
    if (!m.hasMatch()) continue;
    out << QVariantMap{{"width", m.captured(1).toInt()}, {"height", m.captured(2).toInt()},
                       {"fov", it.value().toDouble()}};
  }
  return out;
}

double AppSettings::fovRadians(const QString& drone, int w, int h) const {
  const QVariantMap res = droneSettings().value(drone).toMap().value("Resolution").toMap();
  const QVariant v = res.value(resKey(w, h));
  return v.isValid() ? v.toDouble() : -1.0;
}

QString AppSettings::addDrone(const QString& droneIn, int w, int h, double fov) {
  const QString drone = droneIn.trimmed();
  if (drone.isEmpty()) return "Please enter a drone name.";
  if (w <= 0 || h <= 0) return "Resolution width and height must be positive integers.";
  if (!(fov > 0) || fov >= M_PI) return "FOV must be between 0 and π radians.";
  QVariantMap all = droneSettings();
  QVariantMap entry = all.value(drone).toMap();
  QVariantMap res = entry.value("Resolution").toMap();
  res.insert(resKey(w, h), fov);
  entry.insert("Resolution", res);
  all.insert(drone, entry);
  writeDroneSettings(all);
  return {};
}

void AppSettings::removeResolution(const QString& drone, int w, int h) {
  QVariantMap all = droneSettings();
  QVariantMap entry = all.value(drone).toMap();
  QVariantMap res = entry.value("Resolution").toMap();
  res.remove(resKey(w, h));
  entry.insert("Resolution", res);
  all.insert(drone, entry);
  writeDroneSettings(all);
}

void AppSettings::removeDrone(const QString& drone) {
  QVariantMap all = droneSettings();
  all.remove(drone);
  writeDroneSettings(all);
}
