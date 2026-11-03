// Reads and edits results/<MMDDYYYY_HHMMSS>/ runs: the experiment list (history dropdown),
// per-track CSV rows (Review table), experiment notes, label/manual-length edits, track
// deletion, combined CSV export. All synchronous: the files are small.
#pragma once

#include <QObject>
#include <QStringList>
#include <QVariantList>
#include <QVariantMap>
#include <qqml.h>

class ResultsStore : public QObject {
  Q_OBJECT
  QML_ELEMENT
  QML_SINGLETON
  Q_PROPERTY(QString resultsDir READ resultsDir CONSTANT)

 public:
  explicit ResultsStore(QObject* parent = nullptr);

  QString resultsDir() const;

  // Newest first. Each: {id, dir, display, dateText, videos, detections, note}. Only folders
  // whose name parses as MMddyyyy_HHmmss and whose detection_results/ holds a CSV.
  Q_INVOKABLE QVariantList experiments() const;
  Q_INVOKABLE QVariantMap experiment(const QString& id) const;
  Q_INVOKABLE QString note(const QString& id) const;
  Q_INVOKABLE void setNote(const QString& id, const QString& text);

  // One map per CSV row across every detection_results/*.csv of the experiment, plus
  // derived keys: csvPath, video, trackId, timeText, confidence, lengthFt, label,
  // framePath, boxPath, maskPath, clipDir, lowConfidence, significant.
  Q_INVOKABLE QVariantList tracks(const QString& id) const;

  // The review clip: {frameWidth, frameHeight, longestIndex, fps, frames: [{url, x, y, w, h
  // (normalized cx/cy/w/h), conf, length, tMs}]}. Empty map if the clip dir is missing.
  Q_INVOKABLE QVariantMap loadClip(const QString& clipDir) const;

  // Rewrites only the 'Label' column of the matching row. Returns "" or an error.
  Q_INVOKABLE QString setLabel(const QString& csvPath, const QString& trackId, const QString& label);
  // Writes manual_length_px / manual_length_ft and 'Length (ft)' (manual, else SAM).
  Q_INVOKABLE QString setManualLength(const QString& csvPath, const QString& trackId, double px, double ft);
  // Removes the track's images/clip and CSV row; deletes the CSV (and the experiment, when
  // it was the last track) like delete_track. Returns "" or an error.
  Q_INVOKABLE QString deleteTrack(const QString& experimentId, const QString& csvPath, const QString& trackId);
  Q_INVOKABLE bool deleteExperiment(const QString& id);
  // Joins every CSV of the given experiments into one file with experiment_folder and
  // csv_source columns. sharksOnly keeps rows whose Label is "Shark".
  Q_INVOKABLE QString exportCombinedCsv(const QStringList& ids, bool sharksOnly, const QUrl& outFile);
  Q_INVOKABLE bool openInFileManager(const QString& path) const;

 signals:
  void changed();

 private:
  struct Csv {
    QStringList header;
    QList<QStringList> rows;
  };
  static bool readCsv(const QString& path, Csv* out);
  static bool writeCsv(const QString& path, const Csv& csv);
  static QStringList parseCsvLine(const QString& line);
  static QString csvField(const QString& s);
};
