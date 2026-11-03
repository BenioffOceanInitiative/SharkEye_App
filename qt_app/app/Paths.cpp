#include "Paths.h"

#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QStandardPaths>

namespace paths {
namespace {

// Walk up from the executable looking for the repo root (has CLAUDE.md + qt_app/).
QString repoRoot() {
  QDir d(QCoreApplication::applicationDirPath());
  for (int i = 0; i < 8; ++i) {
    if (d.exists("qt_app") && d.exists("CLAUDE.md")) return d.absolutePath();
    if (!d.cdUp()) break;
  }
  return {};
}

}  // namespace

bool isDevTree() { return !repoRoot().isEmpty(); }

QString appDataDir() {
  QString dir = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation);
#if defined(Q_OS_IOS)
  dir = QStandardPaths::writableLocation(QStandardPaths::DocumentsLocation);
#endif
  QDir().mkpath(dir);
  return dir;
}

QString resultsDir() {
  const QString root = repoRoot();
  const QString dir = root.isEmpty() ? appDataDir() + "/results" : root + "/results";
  QDir().mkpath(dir);
  return dir;
}

QString modelsDir() {
  const QByteArray env = qgetenv("SHARKEYE_MODELS_DIR");
  if (!env.isEmpty()) return QString::fromLocal8Bit(env);
#if defined(Q_OS_MACOS) || defined(Q_OS_IOS)
  const QString bundled = QCoreApplication::applicationDirPath() + "/../Resources/models";
  if (QFileInfo::exists(bundled + "/yolo.onnx")) return QDir(bundled).absolutePath();
#else
  const QString beside = QCoreApplication::applicationDirPath() + "/models";
  if (QFileInfo::exists(beside + "/yolo.onnx")) return beside;
#endif
  const QString root = repoRoot();
  if (!root.isEmpty() && QFileInfo::exists(root + "/flutter_migration/models/yolo.onnx"))
    return root + "/flutter_migration/models";
  return appDataDir() + "/models";
}

QString sampleVideoPath() {
  const QString root = repoRoot();
  if (!root.isEmpty() && QFileInfo::exists(root + "/sample_data/example_footage.mp4"))
    return root + "/sample_data/example_footage.mp4";
#if defined(Q_OS_MACOS) || defined(Q_OS_IOS)
  const QString bundled = QCoreApplication::applicationDirPath() + "/../Resources/sample_data/example_footage.mp4";
#else
  const QString bundled = QCoreApplication::applicationDirPath() + "/sample_data/example_footage.mp4";
#endif
  return QFileInfo::exists(bundled) ? QDir(bundled).absolutePath() : QString();
}

}  // namespace paths
