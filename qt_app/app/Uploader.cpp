#include "Uploader.h"

#include <QBuffer>
#include <QDir>
#include <QDirIterator>
#include <QFile>
#include <QFileInfo>
#include <QHttpMultiPart>
#include <QImage>
#include <QImageReader>
#include <QLoggingCategory>
#include <QMetaObject>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QtConcurrent/QtConcurrentRun>

#include "miniz.h"

Q_LOGGING_CATEGORY(lcUpload, "sharkeye.upload")

const QStringList Uploader::kUploadFolders = {"detection_results", "false_positives", "frames", "masks", "shark_frames"};

namespace {
constexpr int kMaxW = 1920, kMaxH = 1080;

int labelToYoloClass(const QString& label) {  // Shark->0, Kelp->1, everything else->2
  const QString k = label.trimmed().toLower();
  if (k == "shark") return 0;
  if (k == "kelp") return 1;
  return 2;
}

QByteArray downscaledJpeg(const QString& path) {
  QImageReader r(path);
  r.setAutoTransform(true);
  QImage img = r.read();
  if (img.isNull()) return {};
  if (img.width() > kMaxW || img.height() > kMaxH) img = img.scaled(kMaxW, kMaxH, Qt::KeepAspectRatio, Qt::SmoothTransformation);
  QByteArray out;
  QBuffer buf(&out);
  buf.open(QIODevice::WriteOnly);
  img.save(&buf, "JPG", 90);
  return out;
}
}  // namespace

Uploader::Uploader(QObject* parent) : QObject(parent) {}

void Uploader::setStatus(const QString& s) {
  status_ = s;
  emit statusChanged();
}

void Uploader::upload(const QStringList& experimentDirs) {
  queue_ += experimentDirs;
  if (busy_) return;
  busy_ = true;
  ok_ = fail_ = 0;
  emit busyChanged();
  next();
}

void Uploader::next() {
  if (queue_.isEmpty()) {
    busy_ = false;
    emit busyChanged();
    setStatus({});
    emit allFinished(ok_, fail_);
    return;
  }
  const QString dir = queue_.takeFirst();
  const QString name = QFileInfo(dir).fileName();
  setStatus("Zipping " + name + "…");
  (void)QtConcurrent::run([this, dir, name] {
    int files = 0;
    QString err;
    QByteArray zip = buildZip(dir, &files, &err);
    QMetaObject::invokeMethod(this, [this, dir, name, zip, files, err] {
      if (!err.isEmpty()) {
        ++fail_;
        emit uploadFinished(dir, false, err);
        next();
        return;
      }
      setStatus(QStringLiteral("Uploading %1 (%2 files, %3 KB)…").arg(name).arg(files).arg(zip.size() / 1024));
      qCInfo(lcUpload) << name << files << "files" << zip.size() / 1024 << "KB -> POST" << kApiUrl;
      auto* multi = new QHttpMultiPart(QHttpMultiPart::FormDataType);
      QHttpPart part;
      part.setHeader(QNetworkRequest::ContentTypeHeader, "application/zip");
      part.setHeader(QNetworkRequest::ContentDispositionHeader,
                     QStringLiteral("form-data; name=\"file\"; filename=\"%1.zip\"").arg(name));
      part.setBody(zip);
      multi->append(part);
      QNetworkReply* reply = nam_.post(QNetworkRequest(QUrl(kApiUrl)), multi);
      multi->setParent(reply);
      connect(reply, &QNetworkReply::finished, this, [this, reply, dir, name] {
        const int http = reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
        const bool ok = reply->error() == QNetworkReply::NoError && http >= 200 && http < 300;
        QString msg = ok ? QStringLiteral("%1 uploaded (HTTP %2)").arg(name).arg(http)
                         : QStringLiteral("%1 failed: %2").arg(name, reply->errorString());
        if (ok) ++ok_; else ++fail_;
        qCInfo(lcUpload) << msg;
        reply->deleteLater();
        emit uploadFinished(dir, ok, msg);
        next();
      });
    }, Qt::QueuedConnection);
  });
}

// refresh_yolo_labels_from_csv: bake the reviewer's label into every frame_*.txt class column.
void Uploader::refreshYoloLabelsFromCsv(const QString& experimentDir) {
  const QDir det(experimentDir + "/detection_results");
  for (const QString& csvName : det.entryList({"*.csv"}, QDir::Files)) {
    QFile f(det.filePath(csvName));
    if (!f.open(QIODevice::ReadOnly | QIODevice::Text)) continue;
    const QStringList lines = QString::fromUtf8(f.readAll()).split('\n', Qt::SkipEmptyParts);
    if (lines.size() < 2) continue;
    const QStringList header = lines[0].split(',');
    const int cId = header.indexOf("Track Id"), cLabel = header.indexOf("Label");
    if (cId < 0 || cLabel < 0) continue;
    const QString videoStem = QFileInfo(csvName.chopped(4)).completeBaseName();
    for (int i = 1; i < lines.size(); ++i) {
      const QStringList row = lines[i].split(',');  // the CSV has no quoted commas in these columns
      if (row.size() <= std::max(cId, cLabel)) continue;
      const int cls = labelToYoloClass(row[cLabel]);
      const QDir trackDir(experimentDir + "/shark_frames/" + videoStem + "_" + row[cId]);
      for (const QString& txt : trackDir.entryList({"frame_*.txt"}, QDir::Files)) {
        QFile lf(trackDir.filePath(txt));
        if (!lf.open(QIODevice::ReadWrite | QIODevice::Text)) continue;
        QString body = QString::fromUtf8(lf.readAll()).trimmed();
        if (body.isEmpty()) continue;
        QStringList parts = body.split(' ', Qt::SkipEmptyParts);
        parts[0] = QString::number(cls);
        lf.resize(0);
        lf.write((parts.join(' ') + "\n").toUtf8());
      }
    }
  }
}

QByteArray Uploader::buildZip(const QString& experimentDir, int* fileCount, QString* error) {
  refreshYoloLabelsFromCsv(experimentDir);
  mz_zip_archive zip{};
  if (!mz_zip_writer_init_heap(&zip, 0, 1 << 20)) {
    *error = "zip init failed";
    return {};
  }
  int count = 0;
  const QDir base(experimentDir);
  for (const QString& folder : kUploadFolders) {
    const QString folderPath = experimentDir + "/" + folder;
    if (!QFileInfo::exists(folderPath)) continue;
    QDirIterator it(folderPath, QDir::Files, QDirIterator::Subdirectories);
    while (it.hasNext()) {
      const QString path = it.next();
      const QString arc = base.relativeFilePath(path);
      const QString lower = path.toLower();
      QByteArray data;
      if (lower.endsWith(".jpg") || lower.endsWith(".jpeg") || lower.endsWith(".png")) data = downscaledJpeg(path);
      if (data.isEmpty()) {
        QFile f(path);
        if (!f.open(QIODevice::ReadOnly)) continue;
        data = f.readAll();
      }
      mz_zip_writer_add_mem(&zip, arc.toUtf8().constData(), data.constData(), data.size(), MZ_DEFAULT_LEVEL);
      ++count;
    }
  }
  void* buf = nullptr;
  size_t size = 0;
  mz_zip_writer_finalize_heap_archive(&zip, &buf, &size);
  mz_zip_writer_end(&zip);
  QByteArray out(static_cast<const char*>(buf), static_cast<int>(size));
  mz_free(buf);
  *fileCount = count;
  if (count == 0) *error = "Nothing to upload in " + experimentDir;
  return out;
}
