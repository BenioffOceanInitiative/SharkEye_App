// QSettings("BOSL", "SharkEye_App") equivalent on SharedPreferences. Same keys, same string
// encodings and same seeded defaults as sharkeye_app.ensure_app_settings(), so a settings
// dump from either app reads the same.
import 'dart:convert';
import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:sharkeye_native/sharkeye_native.dart';

/// Where the key/value strings live. The default is the QSettings store the Python and Qt
/// apps use (shared on the same machine); SharedPreferences is the fallback when the native
/// store is unavailable, and tests use the in-memory backend.
abstract class SettingsBackend {
  Future<Map<String, String>> loadAll();
  void write(String key, String? value); // null removes
}

class QSettingsBackend implements SettingsBackend {
  QSettingsBackend([this.organization = 'BOSL', this.application = 'SharkEye_App']);
  final String organization;
  final String application;
  @override
  Future<Map<String, String>> loadAll() => SharkeyeNative.instance.loadPreferences(organization, application);
  @override
  void write(String key, String? value) {
    SharkeyeNative.instance.setPreference(organization, application, key, value).catchError((Object e) {
      debugPrint('[settings] could not write $key: $e');
    });
  }
}

class SharedPreferencesBackend implements SettingsBackend {
  SharedPreferences? _prefs;
  @override
  Future<Map<String, String>> loadAll() async {
    final p = _prefs = await SharedPreferences.getInstance();
    return {for (final k in p.getKeys()) k: '${p.get(k)}'};
  }

  @override
  void write(String key, String? value) {
    final p = _prefs;
    if (p == null) return;
    value == null ? p.remove(key) : p.setString(key, value);
  }
}

class MemorySettingsBackend implements SettingsBackend {
  MemorySettingsBackend([Map<String, String>? initial]) : values = {...?initial};
  final Map<String, String> values;
  @override
  Future<Map<String, String>> loadAll() async => Map.of(values);
  @override
  void write(String key, String? value) => value == null ? values.remove(key) : values[key] = value;
}

/// In-memory view of the store; every write goes through to the backend.
class _Prefs {
  _Prefs(this.backend, this.values);
  final SettingsBackend backend;
  final Map<String, String> values;
  String? getString(String key) => values[key];
  void setString(String key, String value) {
    values[key] = value;
    backend.write(key, value);
  }

  void remove(String key) {
    values.remove(key);
    backend.write(key, null);
  }
}

class DroneResolution {
  const DroneResolution(this.width, this.height, this.fovRadians);
  final int width;
  final int height;
  final double fovRadians;
  String get key => '($width, $height)';
  String get label => '${width}x$height';
}

class AppSettings extends ChangeNotifier {
  AppSettings._(this._prefs);

  static bool _truthy(String v) => const {'1', 'true', 'yes', 'on'}.contains(v.trim().toLowerCase());

  static const defaultLabels = <String>[
    'Shark', 'Kelp', 'Dolphin', 'Surfer', 'Boat', 'Bird', 'Duplicate', 'Glare', 'None', 'Other'
  ];
  static const defaultConfidence = 0.40;
  static const defaultMinFrames = 5;
  static const defaultPlaybackMinFrames = 5;
  static const playbackSpeeds = <double>[0.5, 1.0];
  static const defaultPlaybackSpeed = 0.5;
  static const defaultAnnotationColor = Color(0xFFFF601F); // neon orange 255,96,31
  static const addDroneItemText = '➕ Add New Drone…';

  final _Prefs _prefs;

  /// Loads the shared QSettings store (falls back to SharedPreferences), seeding defaults.
  static Future<AppSettings> load({SettingsBackend? backend}) async {
    var b = backend ?? QSettingsBackend();
    Map<String, String> values;
    try {
      values = await b.loadAll();
    } catch (e) {
      debugPrint('[settings] shared QSettings store unavailable ($e); using app preferences');
      b = SharedPreferencesBackend();
      values = await b.loadAll();
    }
    final s = AppSettings._(_Prefs(b, values));
    s._seedDefaults();
    return s;
  }

  /// tracking.DEFAULT_DRONE_SETTINGS
  static Map<String, dynamic> defaultDroneSettings() {
    double rad(double deg) => deg * math.pi / 180.0;
    return {
      'Mavic 2 Pro': {'Resolution': {'(2688, 1512)': rad(73)}},
      'Air 2S': {
        'Resolution': {'(2688, 1512)': rad(63.5), '(5472, 3078)': rad(82.9)}
      },
    };
  }

  void _seedDefaults() {
    if (_str('drone_settings').isEmpty) _prefs.setString('drone_settings', jsonEncode(defaultDroneSettings()));
    if (_str('confidence_threshold').isEmpty) _prefs.setString('confidence_threshold', '0.40');
    if (_str('min_frames').isEmpty) _prefs.setString('min_frames', '5');
    if (_str('playback_min_frames').isEmpty) _prefs.setString('playback_min_frames', '5');
    if (_str('playback_speed').isEmpty) _prefs.setString('playback_speed', '$defaultPlaybackSpeed');
    if (_str('enable_auto_upload').isEmpty) _prefs.setString('enable_auto_upload', 'false');
    if (_str('ignore_update').isEmpty) _prefs.setString('ignore_update', 'false');
    if (_str('detection_labels').isEmpty) _prefs.setString('detection_labels', jsonEncode(defaultLabels));
  }

  String _str(String key, [String def = '']) => _prefs.getString(key) ?? def;

  void _put(String key, String value) {
    _prefs.setString(key, value);
    notifyListeners();
  }

  void remove(String key) {
    _prefs.remove(key);
    notifyListeners();
  }

  /// Raw access for keys that only one dialog uses (feedback_name, …).
  String value(String key, [String def = '']) => _str(key, def);
  void setValue(String key, String value) => _put(key, value);

  // ---- detection thresholds
  double get confidenceThreshold => double.tryParse(_str('confidence_threshold', '0.40')) ?? defaultConfidence;
  set confidenceThreshold(double v) => _put('confidence_threshold', v.toStringAsFixed(2));
  int get minFrames => int.tryParse(_str('min_frames', '5')) ?? defaultMinFrames;
  set minFrames(int v) => _put('min_frames', '$v');

  // ---- playback
  int get playbackMinFrames => int.tryParse(_str('playback_min_frames', '5')) ?? defaultPlaybackMinFrames;
  set playbackMinFrames(int v) => _put('playback_min_frames', '$v');
  double get playbackSpeed => double.tryParse(_str('playback_speed', '0.5')) ?? defaultPlaybackSpeed;
  set playbackSpeed(double v) => _put('playback_speed', _num(v));

  // ---- cloud / updates
  bool get autoUpload => _truthy(_str('enable_auto_upload', 'false'));
  set autoUpload(bool v) => _put('enable_auto_upload', v ? 'true' : 'false');
  bool get ignoreUpdate => _truthy(_str('ignore_update', 'false'));
  set ignoreUpdate(bool v) => _put('ignore_update', v ? 'true' : 'false');

  // ---- home page memory
  String get lastDroneType => _str('last_drone_type');
  set lastDroneType(String v) => _put('last_drone_type', v);
  String get lastFlightLocation => _str('last_flight_location');
  set lastFlightLocation(String v) => _put('last_flight_location', v);

  // ---- review overlay
  bool get reviewShowBoxes => _truthy(_str('review_show_boxes', '1'));
  set reviewShowBoxes(bool v) => _put('review_show_boxes', v ? '1' : '0');
  bool get reviewShowConfidence => _truthy(_str('review_show_confidence', '1'));
  set reviewShowConfidence(bool v) => _put('review_show_confidence', v ? '1' : '0');

  // ---- accessibility (annotation look, also the live review overlay color)
  Color get annotationColor {
    final parts = _str('annotation_color', '255,96,31').split(',');
    if (parts.length == 3) {
      final r = int.tryParse(parts[0].trim()), g = int.tryParse(parts[1].trim()), b = int.tryParse(parts[2].trim());
      if (r != null && g != null && b != null) return Color.fromARGB(255, r, g, b);
    }
    return defaultAnnotationColor;
  }

  set annotationColor(Color c) {
    _prefs.remove('review_box_color'); // legacy overlay-only key, must not drift from Settings
    _put('annotation_color', '${c.r255},${c.g255},${c.b255}');
  }

  int get boxThickness => int.tryParse(_str('box_thickness', '2')) ?? 2;
  set boxThickness(int v) => _put('box_thickness', '$v');
  int get textThickness => int.tryParse(_str('text_thickness', '2')) ?? 2;
  set textThickness(int v) => _put('text_thickness', '$v');
  double get textScale => double.tryParse(_str('text_scale', '2.0')) ?? 2.0;
  set textScale(double v) => _put('text_scale', _num(v));

  void resetAccessibility() {
    _prefs.setString('annotation_color', '255,96,31');
    _prefs.setString('box_thickness', '2');
    _prefs.setString('text_thickness', '2');
    _put('text_scale', '2.0');
  }

  // ---- tutorial
  bool get tutorialCompleted => _truthy(_str('tutorial_completed', 'false'));
  set tutorialCompleted(bool v) => _put('tutorial_completed', v ? 'true' : 'false');

  // ---- detection labels
  List<String> get detectionLabels {
    try {
      final v = jsonDecode(_str('detection_labels'));
      if (v is List && v.isNotEmpty && v.every((e) => e is String)) return v.cast<String>();
    } catch (_) {}
    return List<String>.from(defaultLabels);
  }

  set detectionLabels(List<String> labels) => _put('detection_labels', jsonEncode(labels));

  // ---- drones: {name: {"Resolution": {"(w, h)": fov_radians}}}
  Map<String, dynamic> get droneSettings {
    try {
      final v = jsonDecode(_str('drone_settings'));
      if (v is Map<String, dynamic> && v.isNotEmpty) return v;
    } catch (_) {}
    return defaultDroneSettings();
  }

  void _writeDroneSettings(Map<String, dynamic> m) => _put('drone_settings', jsonEncode(m));

  /// Restore the built-in drone/FOV table (matches the Qt and PyQt6 apps' Reset to Default).
  void resetDroneSettings() => _writeDroneSettings(defaultDroneSettings());

  List<String> get droneNames => droneSettings.keys.toList();

  List<DroneResolution> droneResolutions(String drone) {
    final out = <DroneResolution>[];
    final res = (droneSettings[drone] as Map?)?['Resolution'] as Map?;
    if (res == null) return out;
    final re = RegExp(r'\(\s*(\d+)\s*,\s*(\d+)\s*\)');
    for (final e in res.entries) {
      final m = re.firstMatch(e.key.toString());
      if (m == null) continue;
      out.add(DroneResolution(int.parse(m[1]!), int.parse(m[2]!), (e.value as num).toDouble()));
    }
    return out;
  }

  /// FOV for an exact (w, h) match, or null when the drone has no such resolution.
  double? fovRadians(String drone, int w, int h) {
    final res = (droneSettings[drone] as Map?)?['Resolution'] as Map?;
    final v = res?['($w, $h)'];
    return v == null ? null : (v as num).toDouble();
  }

  /// add_drone_to_settings: returns an error message, or null on success.
  String? addDrone(String droneName, String width, String height, String fovInput) {
    droneName = droneName.trim();
    width = width.trim();
    height = height.trim();
    fovInput = fovInput.trim();
    if (droneName.isEmpty || width.isEmpty || height.isEmpty || fovInput.isEmpty) {
      return 'All fields must be filled.';
    }
    final w = int.tryParse(width), h = int.tryParse(height);
    if (w == null || h == null || w <= 0 || h <= 0) return 'Width and Height must be positive integers.';
    final fov = double.tryParse(fovInput);
    if (fov == null || fov <= 0) return 'FOV must be a positive number (in radians).';
    final all = droneSettings;
    final entry = Map<String, dynamic>.from((all[droneName] as Map?)?.cast<String, dynamic>() ?? {});
    final res = Map<String, dynamic>.from((entry['Resolution'] as Map?)?.cast<String, dynamic>() ?? {});
    res['($w, $h)'] = fov;
    entry['Resolution'] = res;
    all[droneName] = entry;
    _writeDroneSettings(all);
    return null;
  }

  /// EditDroneDialog: replace (oldW, oldH) with (newW, newH, fov). Returns an error or null.
  String? editResolution(String drone, int oldW, int oldH, String width, String height, String fovInput) {
    width = width.trim();
    height = height.trim();
    fovInput = fovInput.trim();
    if (width.isEmpty || height.isEmpty || fovInput.isEmpty) return 'All fields must be filled.';
    final w = int.tryParse(width), h = int.tryParse(height);
    if (w == null || h == null || w <= 0 || h <= 0) return 'Width and Height must be positive integers.';
    final fov = double.tryParse(fovInput);
    if (fov == null || fov <= 0) return 'FOV must be a positive number (in radians).';
    final all = droneSettings;
    final entry = Map<String, dynamic>.from((all[drone] as Map?)?.cast<String, dynamic>() ?? {});
    final res = Map<String, dynamic>.from((entry['Resolution'] as Map?)?.cast<String, dynamic>() ?? {});
    if (oldW != w || oldH != h) res.remove('($oldW, $oldH)');
    res['($w, $h)'] = fov;
    entry['Resolution'] = res;
    all[drone] = entry;
    _writeDroneSettings(all);
    return null;
  }

  void removeResolution(String drone, int w, int h) {
    final all = droneSettings;
    final entry = Map<String, dynamic>.from((all[drone] as Map?)?.cast<String, dynamic>() ?? {});
    final res = Map<String, dynamic>.from((entry['Resolution'] as Map?)?.cast<String, dynamic>() ?? {});
    res.remove('($w, $h)');
    if (res.isEmpty) {
      all.remove(drone); // a drone with no resolutions is removed entirely
    } else {
      entry['Resolution'] = res;
      all[drone] = entry;
    }
    _writeDroneSettings(all);
  }

  void removeDrone(String drone) {
    final all = droneSettings..remove(drone);
    _writeDroneSettings(all);
  }

  static String _num(double v) => v == v.roundToDouble() && v.abs() < 1e9 ? v.toStringAsFixed(1) : v.toString();
}

extension ColorChannels on Color {
  int get r255 => (r * 255).round();
  int get g255 => (g * 255).round();
  int get b255 => (b * 255).round();
}
