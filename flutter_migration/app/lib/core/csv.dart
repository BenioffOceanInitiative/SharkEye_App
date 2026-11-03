// RFC 4180-ish CSV read/write (quotes, embedded commas/newlines) for the
// detection_results/<video>.csv files the Python app writes with pandas.
import 'dart:io';

class CsvTable {
  CsvTable(this.header, this.rows);
  final List<String> header;
  final List<List<String>> rows;

  int col(String name) => header.indexOf(name);

  String at(List<String> row, int i) => (i >= 0 && i < row.length) ? row[i] : '';

  String cell(List<String> row, String name) => at(row, col(name));

  /// Adds the column if missing and returns its index; pads rows.
  int ensureColumn(String name) {
    var c = col(name);
    if (c < 0) {
      header.add(name);
      c = header.length - 1;
    }
    for (final r in rows) {
      while (r.length < header.length) {
        r.add('');
      }
    }
    return c;
  }

  static CsvTable? read(String path) {
    final f = File(path);
    if (!f.existsSync()) return null;
    return parse(f.readAsStringSync());
  }

  static CsvTable parse(String text) {
    final records = <List<String>>[];
    var field = StringBuffer();
    var record = <String>[];
    var inQuotes = false;
    var i = 0;
    while (i < text.length) {
      final c = text[i];
      if (inQuotes) {
        if (c == '"') {
          if (i + 1 < text.length && text[i + 1] == '"') {
            field.write('"');
            i++;
          } else {
            inQuotes = false;
          }
        } else {
          field.write(c);
        }
      } else if (c == '"') {
        inQuotes = true;
      } else if (c == ',') {
        record.add(field.toString());
        field = StringBuffer();
      } else if (c == '\n' || c == '\r') {
        if (c == '\r' && i + 1 < text.length && text[i + 1] == '\n') i++;
        record.add(field.toString());
        field = StringBuffer();
        if (record.length > 1 || record.first.trim().isNotEmpty) records.add(record);
        record = <String>[];
      } else {
        field.write(c);
      }
      i++;
    }
    if (field.isNotEmpty || record.isNotEmpty) {
      record.add(field.toString());
      if (record.length > 1 || record.first.trim().isNotEmpty) records.add(record);
    }
    if (records.isEmpty) return CsvTable(<String>[], <List<String>>[]);
    return CsvTable(records.first, records.skip(1).toList());
  }

  static String escape(String s) {
    if (!s.contains(',') && !s.contains('"') && !s.contains('\n') && !s.contains('\r')) return s;
    return '"${s.replaceAll('"', '""')}"';
  }

  String serialize() {
    final sb = StringBuffer();
    sb.writeln(header.map(escape).join(','));
    for (final r in rows) {
      final padded = List<String>.from(r);
      while (padded.length < header.length) {
        padded.add('');
      }
      sb.writeln(padded.map(escape).join(','));
    }
    return sb.toString();
  }

  void write(String path) => File(path).writeAsStringSync(serialize());
}

/// True if a CSV cell is missing, NaN, or blank (pandas-style optional values).
bool csvValueIsEmpty(String? v) {
  if (v == null) return true;
  final t = v.trim();
  return t.isEmpty || t.toLowerCase() == 'nan';
}

double csvDouble(String? v, [double fallback = 0]) {
  if (csvValueIsEmpty(v)) return fallback;
  return double.tryParse(v!.trim()) ?? fallback;
}
