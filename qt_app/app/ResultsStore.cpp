#include "ResultsStore.h"

#include <QDateTime>
#include <QDesktopServices>
#include <QDir>
#include <QDirIterator>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QTextStream>
#include <QUrl>

#include "Paths.h"

namespace {
constexpr double kLowConfidence = 0.65;

QString readAll(const QString& path) {
  QFile f(path);
  return f.open(QIODevice::ReadOnly | QIODevice::Text) ? QString::fromUtf8(f.readAll()) : QString();
}

QString stripExt(const QString& name) {  // "DJI_0033.MP4" -> "DJI_0033"
  const int i = name.lastIndexOf('.');
  return i > 0 ? name.left(i) : name;
}

int col(const QStringList& header, const QString& name) { return header.indexOf(name); }
QString at(const QStringList& row, int i) { return (i >= 0 && i < row.size()) ? row[i] : QString(); }
}  // namespace

ResultsStore::ResultsStore(QObject* parent) : QObject(parent) {}

QString ResultsStore::resultsDir() const { return paths::resultsDir(); }

QVariantList ResultsStore::experiments() const {
  QVariantList out;
  QDir root(resultsDir());
  QList<QPair<QDateTime, QString>> dated;
  for (const QString& name : root.entryList(QDir::Dirs | QDir::NoDotAndDotDot)) {
    const QDateTime dt = QDateTime::fromString(name, "MMddyyyy_HHmmss");
    if (!dt.isValid()) continue;
    const QDir det(root.filePath(name) + "/detection_results");
    if (det.entryList({"*.csv"}, QDir::Files).isEmpty()) continue;
    dated << qMakePair(dt, name);
  }
  std::sort(dated.begin(), dated.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  for (const auto& [dt, name] : dated) out << experiment(name);
  return out;
}

QVariantMap ResultsStore::experiment(const QString& id) const {
  const QString dir = resultsDir() + "/" + id;
  const QDateTime dt = QDateTime::fromString(id, "MMddyyyy_HHmmss");
  int videos = 0, detections = 0;
  for (const QString& csvName : QDir(dir + "/detection_results").entryList({"*.csv"}, QDir::Files)) {
    ++videos;
    Csv csv;
    if (readCsv(dir + "/detection_results/" + csvName, &csv)) detections += csv.rows.size();
  }
  const QString n = note(id);
  // build_experiment_display_name: "YYYY/M/D hh:mm:ss AM (N videos, M detections) — note"
  const QString dateText = dt.toString("yyyy/M/d h:mm:ss AP");
  QString display = QStringLiteral("%1 (%2 video%3, %4 detection%5)")
                        .arg(dateText).arg(videos).arg(videos == 1 ? "" : "s").arg(detections).arg(detections == 1 ? "" : "s");
  if (!n.trimmed().isEmpty()) display += " — " + n.trimmed();
  return {{"id", id}, {"dir", dir}, {"display", display}, {"dateText", dateText},
          {"videos", videos}, {"detections", detections}, {"note", n}};
}

QString ResultsStore::note(const QString& id) const {
  const QString dir = resultsDir() + "/" + id;
  const QString path = dir + "/experiment_note.txt";
  if (QFileInfo::exists(path)) return readAll(path);
  // Fallback: the video names from the CSVs.
  QStringList names;
  for (const QString& csvName : QDir(dir + "/detection_results").entryList({"*.csv"}, QDir::Files))
    names << csvName.left(csvName.size() - 4);
  return names.join(", ");
}

void ResultsStore::setNote(const QString& id, const QString& text) {
  QFile f(resultsDir() + "/" + id + "/experiment_note.txt");
  if (f.open(QIODevice::WriteOnly | QIODevice::Text)) f.write(text.toUtf8());
  emit changed();
}

QVariantList ResultsStore::tracks(const QString& id) const {
  QVariantList out;
  const QString dir = resultsDir() + "/" + id;
  const QDir det(dir + "/detection_results");
  for (const QString& csvName : det.entryList({"*.csv"}, QDir::Files, QDir::Name)) {
    const QString csvPath = det.filePath(csvName);
    Csv csv;
    if (!readCsv(csvPath, &csv)) continue;
    const QString videoBase = csvName.left(csvName.size() - 4);  // "DJI_0033.MP4"
    const int cId = col(csv.header, "Track Id"), cLabel = col(csv.header, "Label");
    const int cLen = col(csv.header, "Length (ft)"), cManualFt = col(csv.header, "manual_length_ft");
    const int cHcl = col(csv.header, "Highest Confidence Length"), cConf = col(csv.header, "Confidence of Longest Length");
    const int cTs = col(csv.header, "Longest Length Timestamp"), cTs2 = col(csv.header, "Highest Conf Timestamp");
    const int cMeets = col(csv.header, "Meets Thresholds"), cDrone = col(csv.header, "Drone"), cAlt = col(csv.header, "Altitude");
    for (const QStringList& row : csv.rows) {
      QVariantMap m;
      for (int i = 0; i < csv.header.size(); ++i) m[csv.header[i]] = at(row, i);
      const QString trackId = at(row, cId);
      QString lenText = at(row, cLen);
      if (lenText.trimmed().isEmpty()) lenText = at(row, cManualFt);
      if (lenText.trimmed().isEmpty()) lenText = at(row, cHcl);
      const double conf = at(row, cConf).toDouble();
      QString ts = at(row, cTs);
      if (ts.trimmed().isEmpty()) ts = at(row, cTs2);
      const QString stem = videoBase + "_" + trackId + ".jpg";
      m["experimentId"] = id;
      m["csvPath"] = csvPath;
      m["video"] = videoBase;
      m["trackId"] = trackId;
      m["timeText"] = ts;
      m["confidence"] = conf;
      m["lowConfidence"] = conf < kLowConfidence;
      m["lengthFt"] = lenText.toDouble();
      m["label"] = at(row, cLabel).isEmpty() ? QStringLiteral("Shark") : at(row, cLabel);
      m["significant"] = at(row, cMeets).compare("True", Qt::CaseInsensitive) == 0;
      m["drone"] = at(row, cDrone);
      m["altitude"] = at(row, cAlt).toDouble();
      m["framePath"] = dir + "/frames/" + stem;
      m["boxPath"] = dir + "/bounding_boxes/" + stem;
      const QString maskPath = dir + "/masks/" + stem;
      m["maskPath"] = QFileInfo::exists(maskPath) ? maskPath : QString();
      const QString clipDir = dir + "/shark_frames/" + stripExt(videoBase) + "_" + trackId;
      m["clipDir"] = QFileInfo::exists(clipDir + "/meta.json") ? clipDir : QString();
      out << m;
    }
  }
  return out;
}

QVariantMap ResultsStore::loadClip(const QString& clipDir) const {
  QVariantMap out;
  const QString metaText = readAll(clipDir + "/meta.json");
  if (metaText.isEmpty()) return out;
  const QJsonObject meta = QJsonDocument::fromJson(metaText.toUtf8()).object();
  out["frameWidth"] = meta.value("frame_width").toInt();
  out["frameHeight"] = meta.value("frame_height").toInt();
  out["longestIndex"] = meta.value("longest_index").isNull() ? -1 : meta.value("longest_index").toInt();
  out["fps"] = meta.value("fps").toDouble(10);
  const QJsonArray metaFrames = meta.value("frames").toArray();
  QVariantList frames;
  const QStringList names = QDir(clipDir).entryList({"frame_*.jpg"}, QDir::Files, QDir::Name);
  for (int i = 0; i < names.size(); ++i) {
    QVariantMap f;
    f["url"] = QUrl::fromLocalFile(clipDir + "/" + names[i]);
    f["x"] = -1.0;
    const QString label = readAll(clipDir + "/" + stripExt(names[i]) + ".txt").trimmed();
    const QStringList p = label.split(' ', Qt::SkipEmptyParts);
    if (p.size() >= 5) {
      f["cls"] = p[0].toInt();
      f["x"] = p[1].toDouble();
      f["y"] = p[2].toDouble();
      f["w"] = p[3].toDouble();
      f["h"] = p[4].toDouble();
    }
    if (i < metaFrames.size() && metaFrames[i].isObject()) {
      const QJsonObject mf = metaFrames[i].toObject();
      f["conf"] = mf.value("conf").toDouble();
      f["length"] = mf.value("length").toDouble();
      f["tMs"] = mf.value("t_ms").toDouble();
    }
    frames << f;
  }
  out["frames"] = frames;
  out["count"] = frames.size();
  return out;
}

QString ResultsStore::setLabel(const QString& csvPath, const QString& trackId, const QString& label) {
  Csv csv;
  if (!readCsv(csvPath, &csv)) return "Could not read " + csvPath;
  const int cId = col(csv.header, "Track Id");
  int cLabel = col(csv.header, "Label");
  if (cLabel < 0) { csv.header << "Label"; cLabel = csv.header.size() - 1; }
  bool found = false;
  for (QStringList& row : csv.rows) {
    if (at(row, cId) != trackId) continue;
    while (row.size() < csv.header.size()) row << "";
    row[cLabel] = label;
    found = true;
  }
  if (!found) return "Track " + trackId + " not found";
  if (!writeCsv(csvPath, csv)) return "Could not write " + csvPath;
  emit changed();
  return {};
}

QString ResultsStore::setManualLength(const QString& csvPath, const QString& trackId, double px, double ft) {
  Csv csv;
  if (!readCsv(csvPath, &csv)) return "Could not read " + csvPath;
  auto ensure = [&](const QString& name) {
    int c = col(csv.header, name);
    if (c < 0) { csv.header << name; c = csv.header.size() - 1; }
    return c;
  };
  const int cId = col(csv.header, "Track Id"), cPx = ensure("manual_length_px"), cFt = ensure("manual_length_ft");
  const int cLen = ensure("Length (ft)"), cHcl = col(csv.header, "Highest Confidence Length");
  for (QStringList& row : csv.rows) {
    if (at(row, cId) != trackId) continue;
    while (row.size() < csv.header.size()) row << "";
    row[cPx] = QString::number(px, 'f', 2);
    row[cFt] = ft > 0 ? QString::number(ft, 'f', 4) : QString();
    row[cLen] = ft > 0 ? QString::number(ft, 'f', 4) : at(row, cHcl);
  }
  if (!writeCsv(csvPath, csv)) return "Could not write " + csvPath;
  emit changed();
  return {};
}

QString ResultsStore::deleteTrack(const QString& experimentId, const QString& csvPath, const QString& trackId) {
  const QString dir = resultsDir() + "/" + experimentId;
  const QString videoBase = QFileInfo(csvPath).fileName().chopped(4);
  for (const char* sub : {"bounding_boxes", "frames", "masks"}) {
    QDir d(dir + "/" + sub);
    for (const QString& n : d.entryList({videoBase + "_" + trackId + ".*"}, QDir::Files)) d.remove(n);
  }
  QDir(dir + "/tracking_gifs").remove(stripExt(videoBase) + "_" + trackId + ".mp4");
  QDir(dir + "/shark_frames/" + stripExt(videoBase) + "_" + trackId).removeRecursively();

  Csv csv;
  if (!readCsv(csvPath, &csv)) return "Could not read " + csvPath;
  const int cId = col(csv.header, "Track Id");
  csv.rows.erase(std::remove_if(csv.rows.begin(), csv.rows.end(),
                                [&](const QStringList& r) { return at(r, cId) == trackId; }),
                 csv.rows.end());
  if (csv.rows.isEmpty()) QFile::remove(csvPath);
  else if (!writeCsv(csvPath, csv)) return "Could not write " + csvPath;

  if (QDir(dir + "/detection_results").entryList({"*.csv"}, QDir::Files).isEmpty())
    QDir(dir).removeRecursively();  // last track of the experiment
  emit changed();
  return {};
}

bool ResultsStore::deleteExperiment(const QString& id) {
  const bool ok = QDir(resultsDir() + "/" + id).removeRecursively();
  emit changed();
  return ok;
}

QString ResultsStore::exportCombinedCsv(const QStringList& ids, bool sharksOnly, const QUrl& outFile) {
  QFile f(outFile.isLocalFile() ? outFile.toLocalFile() : outFile.toString());
  if (!f.open(QIODevice::WriteOnly | QIODevice::Text)) return "Could not write " + f.fileName();
  QTextStream ts(&f);
  bool headerWritten = false;
  int rows = 0;
  for (const QString& id : ids) {
    const QDir det(resultsDir() + "/" + id + "/detection_results");
    for (const QString& csvName : det.entryList({"*.csv"}, QDir::Files, QDir::Name)) {
      Csv csv;
      if (!readCsv(det.filePath(csvName), &csv)) continue;
      if (!headerWritten) {
        QStringList h = csv.header;
        h << "experiment_folder" << "csv_source";
        QStringList q; for (const QString& s : h) q << csvField(s);
        ts << q.join(',') << '\n';
        headerWritten = true;
      }
      const int cLabel = col(csv.header, "Label");
      for (const QStringList& row : csv.rows) {
        if (sharksOnly && at(row, cLabel).compare("Shark", Qt::CaseInsensitive) != 0) continue;
        QStringList r = row;
        while (r.size() < csv.header.size()) r << "";
        r << id << csvName;
        QStringList q; for (const QString& s : r) q << csvField(s);
        ts << q.join(',') << '\n';
        ++rows;
      }
    }
  }
  return rows ? QString() : QStringLiteral("No rows matched.");
}

bool ResultsStore::openInFileManager(const QString& path) const {
  return QDesktopServices::openUrl(QUrl::fromLocalFile(path));
}

// ---- CSV helpers (RFC 4180-ish: quotes, embedded commas/newlines) ----

QStringList ResultsStore::parseCsvLine(const QString& line) {
  QStringList out;
  QString cur;
  bool inQ = false;
  for (int i = 0; i < line.size(); ++i) {
    const QChar c = line[i];
    if (inQ) {
      if (c == '"') {
        if (i + 1 < line.size() && line[i + 1] == '"') { cur += '"'; ++i; }
        else inQ = false;
      } else cur += c;
    } else if (c == '"') inQ = true;
    else if (c == ',') { out << cur; cur.clear(); }
    else cur += c;
  }
  out << cur;
  return out;
}

bool ResultsStore::readCsv(const QString& path, Csv* out) {
  QFile f(path);
  if (!f.open(QIODevice::ReadOnly | QIODevice::Text)) return false;
  QTextStream ts(&f);
  QString pending;
  bool first = true;
  while (!ts.atEnd()) {
    QString line = ts.readLine();
    if (!pending.isEmpty()) line = pending + "\n" + line;
    if (line.count('"') % 2 == 1) { pending = line; continue; }  // quoted newline
    pending.clear();
    if (line.trimmed().isEmpty()) continue;
    const QStringList fields = parseCsvLine(line);
    if (first) { out->header = fields; first = false; }
    else out->rows << fields;
  }
  return !out->header.isEmpty();
}

QString ResultsStore::csvField(const QString& s) {
  if (!s.contains(',') && !s.contains('"') && !s.contains('\n')) return s;
  QString q = s;
  q.replace('"', "\"\"");
  return '"' + q + '"';
}

bool ResultsStore::writeCsv(const QString& path, const Csv& csv) {
  QFile f(path);
  if (!f.open(QIODevice::WriteOnly | QIODevice::Text)) return false;
  QTextStream ts(&f);
  QStringList h; for (const QString& s : csv.header) h << csvField(s);
  ts << h.join(',') << '\n';
  for (const QStringList& row : csv.rows) {
    QStringList r; for (const QString& s : row) r << csvField(s);
    ts << r.join(',') << '\n';
  }
  return true;
}
