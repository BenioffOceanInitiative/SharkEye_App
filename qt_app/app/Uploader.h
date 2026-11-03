// Cloud upload (UploadThread + add_experiment_to_zip): zips an experiment's upload folders
// with images downscaled to <=1080p and POSTs it as multipart/form-data to the Cloud
// Function. Zipping runs on a worker; the POST is QNetworkAccessManager (async).
#pragma once

#include <QNetworkAccessManager>
#include <QObject>
#include <QStringList>
#include <qqml.h>

class Uploader : public QObject {
  Q_OBJECT
  QML_ELEMENT
  QML_SINGLETON
  Q_PROPERTY(bool busy READ busy NOTIFY busyChanged)
  Q_PROPERTY(QString status READ status NOTIFY statusChanged)
  Q_PROPERTY(QString apiUrl READ apiUrl CONSTANT)

 public:
  static constexpr const char* kApiUrl =
      "https://us-central1-sharkeye-329715.cloudfunctions.net/sharkeye-app-upload";
  static const QStringList kUploadFolders;

  explicit Uploader(QObject* parent = nullptr);

  bool busy() const { return busy_; }
  QString status() const { return status_; }
  QString apiUrl() const { return kApiUrl; }

  // Uploads each experiment in turn; emits uploadFinished per experiment and allFinished.
  Q_INVOKABLE void upload(const QStringList& experimentDirs);

 signals:
  void busyChanged();
  void statusChanged();
  void uploadFinished(const QString& experimentDir, bool ok, const QString& message);
  void allFinished(int okCount, int failCount);

 private:
  void next();
  void setStatus(const QString& s);
  static QByteArray buildZip(const QString& experimentDir, int* fileCount, QString* error);
  static void refreshYoloLabelsFromCsv(const QString& experimentDir);

  QNetworkAccessManager nam_;
  QStringList queue_;
  bool busy_ = false;
  int ok_ = 0, fail_ = 0;
  QString status_;
};
