#include <QGuiApplication>
#include <QQuickWindow>
#include <QTimer>
#include <QIcon>
#include <QQmlApplicationEngine>
#include <QQmlContext>
#include <QQuickStyle>
#include <QtQml/qqmlextensionplugin.h>

#include "Engine.h"
#include "ProcessingController.h"

void setProcessingEngine(Engine* e);

int main(int argc, char* argv[]) {
  QGuiApplication::setOrganizationName("BOSL");
  QGuiApplication::setApplicationName("SharkEye");
  QGuiApplication app(argc, argv);
  app.setWindowIcon(QIcon(":/images/shark_detected_icon.png"));
  // One look on every platform; Fusion is the only built-in style that honours custom
  // palettes on macOS, Windows and iOS alike.
  QQuickStyle::setStyle("Fusion");

  QQmlApplicationEngine qml;
  // Dev hooks (headless smoke tests / screenshots): SHARKEYE_START_PAGE=review,
  // SHARKEYE_SCREENSHOT=<png path>[,delay_ms] (grabs the window, then quits).
  qml.rootContext()->setContextProperty("startPage", QString::fromLocal8Bit(qgetenv("SHARKEYE_START_PAGE")));
  // SHARKEYE_AUTORUN=<video>: queue the video and start processing as soon as the models load.
  qml.rootContext()->setContextProperty("autorunVideo", QString::fromLocal8Bit(qgetenv("SHARKEYE_AUTORUN")));
  QObject::connect(&qml, &QQmlApplicationEngine::objectCreationFailed, &app,
                   [] { QCoreApplication::exit(1); }, Qt::QueuedConnection);
  qml.loadFromModule("SharkEye", "Main");
  if (qml.rootObjects().isEmpty()) return 1;

  // The Engine singleton is created by QML on first use; wire it to the processing controller.
  auto* engine = qml.singletonInstance<Engine*>("SharkEye", "Engine");
  setProcessingEngine(engine);
  engine->load();

  const QString shot = QString::fromLocal8Bit(qgetenv("SHARKEYE_SCREENSHOT"));
  if (!shot.isEmpty()) {
    const QStringList parts = shot.split(',');
    const int delay = parts.size() > 1 ? parts[1].toInt() : 2500;
    QTimer::singleShot(delay, &app, [&qml, parts] {
      if (auto* win = qobject_cast<QQuickWindow*>(qml.rootObjects().first())) win->grabWindow().save(parts[0]);
      QCoreApplication::quit();
    });
  }
  return app.exec();
}
