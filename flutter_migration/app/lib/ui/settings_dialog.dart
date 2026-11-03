// Settings (SettingsDialog): category list on the left, one page on the right. Same
// pages, labels, validation and messages as the PyQt6 dialog; the look (navy title bar,
// accent sidebar, page headings, card panels, equal-width button rows) matches the Qt app's
// SettingsDialog.qml. Narrower than [_narrowWidth] (iPad portrait split view, small windows)
// the sidebar becomes a page picker above the page.
import 'dart:convert';
import 'dart:math' as math;

import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../core/results_store.dart' hide Clip;
import '../core/settings.dart';
import '../core/uploader.dart';
import 'theme.dart';
import 'widgets.dart';

Future<void> showSettingsDialog(BuildContext context, AppSettings settings, {int initialPage = 0}) {
  return showDialog<void>(context: context, builder: (_) => SettingsDialog(settings: settings, initialPage: initialPage));
}

/// "Add New Drone" (NewDroneDialog + add_drone_to_settings). Returns the new drone name.
/// With [droneName] it adds a resolution to that existing drone instead.
Future<String?> showNewDroneDialog(BuildContext context, AppSettings settings, {String? droneName}) {
  return showDialog<String>(context: context, builder: (_) => _NewDroneDialog(settings: settings, droneName: droneName));
}

class SettingsKeys {
  static const pagePicker = Key('settings-page-picker');
  static const sidebar = Key('settings-sidebar');
}

/// Below this dialog width the sidebar collapses into a page picker.
const double _narrowWidth = 700;

/// Row / control heights: roomier on touch so every target is at least 44pt.
double get _rowHeight => isTouchPlatform ? 48 : 40;
double get _buttonHeight => isTouchPlatform ? 44 : 34;

Color _stripe(BuildContext context) => isDark(context) ? const Color(0xFF2F2F2F) : const Color(0xFFF8F8F8);
Color _accent(BuildContext context) => isDark(context) ? const Color(0xFF6FA8F5) : const Color(0xFF2F80ED);

class SettingsDialog extends StatefulWidget {
  const SettingsDialog({super.key, required this.settings, this.initialPage = 0});
  final AppSettings settings;
  final int initialPage;
  @override
  State<SettingsDialog> createState() => _SettingsDialogState();
}

class _SettingsDialogState extends State<SettingsDialog> {
  static const categories = [
    'Drone Settings',
    'Past Experiments',
    'Confidence Threshold',
    'Detection Labels',
    'Cloud Features',
    'Accessibility',
    'Playback Settings',
  ];
  static const subtitles = [
    'Camera field of view for each drone and video resolution. Lengths are converted to feet with these values.',
    'Export or delete the results of past experiments.',
    'Decide which tracks count as sharks.',
    'Labels reviewers can assign to each detection.',
    'Share experiments with the Benioff Ocean Science Laboratory to improve the detection model.',
    'How bounding boxes and labels are drawn on frames.',
    'How detection clips play on the Review screen.',
  ];
  late int _index = widget.initialPage.clamp(0, categories.length - 1);

  @override
  Widget build(BuildContext context) {
    final s = widget.settings;
    final pages = <Widget>[
      _DroneSettingsPage(settings: s),
      const _HistoricalExperimentsPage(),
      _ConfidencePage(settings: s),
      _DetectionLabelsPage(settings: s),
      _CloudUploadPage(settings: s),
      _AccessibilityPage(settings: s),
      _PlaybackSettingsPage(settings: s),
    ];
    final screen = MediaQuery.sizeOf(context);
    // Desktop: a 960x620 sheet with a margin; touch: (nearly) the whole screen.
    final inset = isTouchPlatform ? 12.0 : 24.0;
    final width = isTouchPlatform ? screen.width - 2 * inset : math.min(960.0, screen.width - 2 * inset);
    final height = isTouchPlatform ? screen.height - 2 * inset : math.min(620.0, screen.height - 2 * inset);
    final narrow = width < _narrowWidth;
    final theme = Theme.of(context);

    final page = Padding(
      padding: EdgeInsets.all(narrow ? 14 : 20),
      child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
        if (narrow) ...[
          ComboBox<int>(
            key: SettingsKeys.pagePicker,
            value: _index,
            items: List.generate(categories.length, (i) => i),
            labelOf: (i) => categories[i],
            onChanged: (i) => setState(() => _index = i ?? _index),
          ),
          const SizedBox(height: 14),
        ],
        Text(categories[_index], style: theme.textTheme.titleLarge?.copyWith(fontSize: 20, fontWeight: FontWeight.bold)),
        const SizedBox(height: 4),
        Text(subtitles[_index], style: TextStyle(color: subtleText(context))),
        const SizedBox(height: 14),
        Expanded(child: IndexedStack(index: _index, children: pages)),
      ]),
    );

    return Dialog(
      insetPadding: EdgeInsets.all(inset),
      clipBehavior: Clip.antiAlias,
      backgroundColor: theme.scaffoldBackgroundColor,
      child: SizedBox(
        width: width,
        height: height,
        child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
          // Title bar
          Container(
            height: 52,
            color: brandNavy,
            padding: const EdgeInsets.only(left: 18, right: 6),
            child: Row(children: [
              svgIcon('gear-fill.svg', color: onBrand, size: 18),
              const SizedBox(width: 10),
              const Expanded(
                child: Text('Settings', style: TextStyle(color: onBrand, fontSize: 17, fontWeight: FontWeight.bold)),
              ),
              IconButton(
                tooltip: 'Close',
                onPressed: () => Navigator.of(context).pop(),
                icon: svgIcon('x-lg.svg', color: onBrand, size: 14),
                constraints: BoxConstraints.tightFor(width: isTouchPlatform ? 44 : 36, height: isTouchPlatform ? 44 : 36),
              ),
            ]),
          ),
          Expanded(
            child: narrow
                ? page
                : Row(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
                    _Sidebar(
                      key: SettingsKeys.sidebar,
                      items: categories,
                      index: _index,
                      onSelect: (i) => setState(() => _index = i),
                    ),
                    Expanded(child: page),
                  ]),
          ),
        ]),
      ),
    );
  }
}

class _Sidebar extends StatelessWidget {
  const _Sidebar({super.key, required this.items, required this.index, required this.onSelect});
  final List<String> items;
  final int index;
  final ValueChanged<int> onSelect;

  @override
  Widget build(BuildContext context) {
    final accent = _accent(context);
    return Container(
      width: 210,
      decoration: BoxDecoration(
        color: surfaceColor(context),
        border: Border(right: BorderSide(color: borderColor(context))),
      ),
      child: Material(
        type: MaterialType.transparency,
        child: ListView(padding: const EdgeInsets.only(top: 10), children: [
          for (var i = 0; i < items.length; i++)
            InkWell(
              onTap: () => onSelect(i),
              child: Container(
                height: _rowHeight,
                color: i == index ? (isDark(context) ? const Color(0xFF33405A) : const Color(0xFFE6EFFC)) : null,
                child: Row(children: [
                  Container(width: 3, color: i == index ? accent : Colors.transparent),
                  const SizedBox(width: 13),
                  Expanded(
                    child: Text(
                      items[i],
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        color: i == index ? accent : null,
                        fontWeight: i == index ? FontWeight.bold : FontWeight.normal,
                      ),
                    ),
                  ),
                ]),
              ),
            ),
        ]),
      ),
    );
  }
}

// ---- Shared pieces ------------------------------------------------------------------------------------

/// Bordered, rounded panel holding a list or form.
class _Card extends StatelessWidget {
  const _Card({required this.child, this.padding});
  final Widget child;
  final EdgeInsetsGeometry? padding;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: padding,
      decoration: BoxDecoration(
        color: surfaceColor(context),
        border: Border.all(color: borderColor(context)),
        borderRadius: BorderRadius.circular(6),
      ),
      clipBehavior: Clip.antiAlias,
      // Ink (InkWell, checkboxes, list tiles) paints on the nearest Material.
      child: Material(type: MaterialType.transparency, child: child),
    );
  }
}

/// Empty-state text centred in a card.
class _Empty extends StatelessWidget {
  const _Empty(this.text);
  final String text;
  @override
  Widget build(BuildContext context) =>
      Center(child: Padding(padding: const EdgeInsets.all(16), child: Text(text, style: TextStyle(color: subtleText(context)))));
}

/// A row of equal-width buttons under a page; stacks vertically when there isn't room.
class _ButtonRow extends StatelessWidget {
  const _ButtonRow(this.buttons);
  final List<QButton> buttons;

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(builder: (context, c) {
      final stack = c.maxWidth < buttons.length * 150;
      final sized = [for (final b in buttons) SizedBox(height: _buttonHeight, child: b)];
      if (stack) {
        return Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
          for (var i = 0; i < sized.length; i++) ...[if (i > 0) const SizedBox(height: 8), sized[i]],
        ]);
      }
      return Row(children: [
        for (var i = 0; i < sized.length; i++) ...[if (i > 0) const SizedBox(width: 8), Expanded(child: sized[i])],
      ]);
    });
  }
}

/// Label/field rows inside a card; labels sit above the fields when the card is narrow.
class _FormCard extends StatelessWidget {
  const _FormCard({required this.rows, this.labelWidth = 200});
  final List<(String, Widget)> rows;
  final double labelWidth;

  @override
  Widget build(BuildContext context) {
    return _Card(
      padding: const EdgeInsets.all(16),
      child: LayoutBuilder(builder: (context, c) {
        final stacked = c.maxWidth < labelWidth + 160;
        return Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
          for (var i = 0; i < rows.length; i++) ...[
            if (i > 0) const SizedBox(height: 10),
            if (stacked) ...[
              Text(rows[i].$1),
              const SizedBox(height: 4),
              rows[i].$2,
            ] else
              Row(children: [
                SizedBox(width: labelWidth, child: Text(rows[i].$1)),
                const SizedBox(width: 12),
                Expanded(child: rows[i].$2),
              ]),
          ],
        ]);
      }),
    );
  }
}

// ---- Drone Settings ----------------------------------------------------------------------------

class _DroneSettingsPage extends StatefulWidget {
  const _DroneSettingsPage({required this.settings});
  final AppSettings settings;
  @override
  State<_DroneSettingsPage> createState() => _DroneSettingsPageState();
}

class _DroneSettingsPageState extends State<_DroneSettingsPage> {
  AppSettings get s => widget.settings;

  @override
  void initState() {
    super.initState();
    s.addListener(_changed);
  }

  @override
  void dispose() {
    s.removeListener(_changed);
    super.dispose();
  }

  void _changed() {
    if (mounted) setState(() {});
  }

  Future<void> _edit(String drone, DroneResolution r) async {
    final result = await showDialog<_EditDroneResult>(
      context: context,
      builder: (_) => _EditDroneDialog(drone: drone, res: r),
    );
    if (result == null || !mounted) return;
    if (result.deleteResolution) {
      s.removeResolution(drone, r.width, r.height);
      return;
    }
    final err = s.editResolution(drone, r.width, r.height, result.width, result.height, result.fov);
    if (err != null && mounted) {
      await showMessage(context, err == 'All fields must be filled.' ? 'Incomplete Input' : 'Invalid Input', err);
    }
  }

  Future<void> _deleteResolution(String drone, DroneResolution r) async {
    final yes = await showQuestion(context, 'Confirm Delete', 'Are you sure you want to delete this resolution?');
    if (yes) s.removeResolution(drone, r.width, r.height);
  }

  Future<void> _deleteDrone(String drone) async {
    final yes = await showQuestion(context, 'Confirm Deletion', "Are you sure you want to delete the drone '$drone'?");
    if (yes) s.removeDrone(drone);
  }

  Widget _droneHeader(String drone, int count, bool compact) {
    final countText = '$count resolution${count == 1 ? '' : 's'}';
    return Container(
      constraints: BoxConstraints(minHeight: isTouchPlatform ? 52 : 46),
      padding: const EdgeInsets.only(left: 14, right: 6),
      child: Row(children: [
        // Name + count take all spare width so the actions sit at the right edge (as in Qt).
        Expanded(
          child: Row(children: [
            Flexible(child: Text(drone, overflow: TextOverflow.ellipsis, style: const TextStyle(fontWeight: FontWeight.bold, fontSize: 15))),
            const SizedBox(width: 8),
            Text(countText, overflow: TextOverflow.ellipsis, style: TextStyle(color: subtleText(context))),
          ]),
        ),
        if (compact) ...[
          _iconAction('Add resolution', const Icon(Icons.add, size: 18), () => showNewDroneDialog(context, s, droneName: drone)),
          _iconAction('Delete drone', svgIcon('trash-fill.svg', color: dangerColor, size: 14), () => _deleteDrone(drone)),
        ] else ...[
          TextButton(onPressed: () => showNewDroneDialog(context, s, droneName: drone), child: const Text('Add Resolution')),
          TextButton(
            onPressed: () => _deleteDrone(drone),
            style: TextButton.styleFrom(foregroundColor: dangerColor),
            child: const Text('Delete Drone'),
          ),
        ],
      ]),
    );
  }

  Widget _iconAction(String tip, Widget icon, VoidCallback onPressed) => IconButton(
        tooltip: tip,
        onPressed: onPressed,
        icon: icon,
        constraints: BoxConstraints.tightFor(width: isTouchPlatform ? 44 : 32, height: isTouchPlatform ? 44 : 32),
        padding: EdgeInsets.zero,
      );

  Widget _resolutionRow(String drone, DroneResolution r, bool compact) {
    final deg = (r.fovRadians * 180 / math.pi).toStringAsFixed(1);
    return InkWell(
      onTap: () => _edit(drone, r),
      child: Container(
        constraints: BoxConstraints(minHeight: _rowHeight - 2),
        color: isDark(context) ? const Color(0xFF262626) : const Color(0xFFFAFAFA),
        padding: EdgeInsets.only(left: compact ? 20 : 34, right: 6),
        child: Row(children: [
          SizedBox(
            width: compact ? 100 : 120,
            child: Text('${r.width} × ${r.height}', style: const TextStyle(fontFeatures: [FontFeature.tabularFigures()])),
          ),
          Expanded(
            child: Text(
              compact ? '${r.fovRadians.toStringAsFixed(4)} rad · $deg°' : 'FOV ${r.fovRadians.toStringAsFixed(6)} rad  ·  $deg°',
              overflow: TextOverflow.ellipsis,
              style: TextStyle(color: subtleText(context)),
            ),
          ),
          _iconAction('Edit resolution', svgIcon('pencil-fill.svg', color: iconTint(context), size: 13), () => _edit(drone, r)),
          _iconAction('Delete resolution', svgIcon('trash-fill.svg', color: dangerColor, size: 14), () => _deleteResolution(drone, r)),
        ]),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final drones = s.droneNames;
    return Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
      Expanded(
        child: _Card(
          child: drones.isEmpty
              ? const _Empty('No drones configured')
              : LayoutBuilder(builder: (context, c) {
                  final compact = c.maxWidth < 640; // icon actions instead of text buttons
                  return ListView(padding: EdgeInsets.zero, children: [
                    for (var d = 0; d < drones.length; d++) ...[
                      if (d > 0) Divider(height: 1, thickness: 1, color: borderColor(context)),
                      _droneHeader(drones[d], s.droneResolutions(drones[d]).length, compact),
                      for (final r in s.droneResolutions(drones[d])) _resolutionRow(drones[d], r, compact),
                    ],
                  ]);
                }),
        ),
      ),
      const SizedBox(height: 12),
      _ButtonRow([
        QButton('Add New Drone', primary: true, onPressed: () => showNewDroneDialog(context, s)),
        QButton('Reset to Default', onPressed: () async {
          if (await showQuestion(context, 'Reset Drone Settings',
              'Replace all drones and resolutions with the defaults? Custom drones will be removed.')) {
            s.resetDroneSettings();
          }
        }),
      ]),
    ]);
  }
}

class _EditDroneResult {
  const _EditDroneResult({this.width = '', this.height = '', this.fov = '', this.deleteResolution = false});
  final String width, height, fov;
  final bool deleteResolution;
}

class _EditDroneDialog extends StatefulWidget {
  const _EditDroneDialog({required this.drone, required this.res});
  final String drone;
  final DroneResolution res;
  @override
  State<_EditDroneDialog> createState() => _EditDroneDialogState();
}

class _EditDroneDialogState extends State<_EditDroneDialog> {
  late final _w = TextEditingController(text: '${widget.res.width}');
  late final _h = TextEditingController(text: '${widget.res.height}');
  late final _fov = TextEditingController(text: widget.res.fovRadians.toStringAsFixed(5));

  @override
  Widget build(BuildContext context) {
    return AlertDialog(
      title: const Text('Edit Drone'),
      content: SizedBox(
        width: 380,
        child: FormGrid(labelWidth: 140, rows: [
          ('Drone Name:', TextField(controller: TextEditingController(text: widget.drone), enabled: false)),
          ('Resolution Width:', TextField(controller: _w, inputFormatters: [FilteringTextInputFormatter.digitsOnly])),
          ('Resolution Height:', TextField(controller: _h, inputFormatters: [FilteringTextInputFormatter.digitsOnly])),
          ('FOV (radians):', TextField(controller: _fov)),
        ]),
      ),
      actionsAlignment: MainAxisAlignment.spaceBetween,
      actions: [
        OutlinedButton(
          onPressed: () async {
            final yes = await showQuestion(context, 'Confirm Delete', 'Are you sure you want to delete this resolution?');
            if (yes && context.mounted) Navigator.of(context).pop(const _EditDroneResult(deleteResolution: true));
          },
          style: OutlinedButton.styleFrom(foregroundColor: dangerColor),
          child: const Text('Delete Resolution'),
        ),
        Row(mainAxisSize: MainAxisSize.min, children: [
          OutlinedButton(onPressed: () => Navigator.of(context).pop(), child: const Text('Cancel')),
          const SizedBox(width: 8),
          FilledButton(
            onPressed: () => Navigator.of(context).pop(_EditDroneResult(width: _w.text, height: _h.text, fov: _fov.text)),
            child: const Text('OK'),
          ),
        ]),
      ],
    );
  }
}

class _NewDroneDialog extends StatefulWidget {
  const _NewDroneDialog({required this.settings, this.droneName});
  final AppSettings settings;

  /// Set when adding a resolution to an existing drone: the name is shown but locked.
  final String? droneName;
  @override
  State<_NewDroneDialog> createState() => _NewDroneDialogState();
}

class _NewDroneDialogState extends State<_NewDroneDialog> {
  late final _name = TextEditingController(text: widget.droneName ?? '');
  final _w = TextEditingController(), _h = TextEditingController(), _fov = TextEditingController();

  Future<void> _ok() async {
    final err = widget.settings.addDrone(_name.text, _w.text, _h.text, _fov.text);
    if (err != null) {
      await showMessage(context, 'Invalid Input', err);
      return;
    }
    if (mounted) Navigator.of(context).pop(_name.text.trim());
  }

  @override
  Widget build(BuildContext context) {
    final existing = widget.droneName != null;
    return AlertDialog(
      title: Text(existing ? 'Add Resolution' : 'Add New Drone'),
      content: SizedBox(
        width: 380,
        child: FormGrid(labelWidth: 140, rows: [
          ('Drone Name:', TextField(controller: _name, autofocus: !existing, enabled: !existing)),
          ('Resolution Width:', TextField(controller: _w, autofocus: existing, inputFormatters: [FilteringTextInputFormatter.digitsOnly])),
          ('Resolution Height:', TextField(controller: _h, inputFormatters: [FilteringTextInputFormatter.digitsOnly])),
          ('FOV (radians):', TextField(controller: _fov, onSubmitted: (_) => _ok())),
        ]),
      ),
      actions: [
        OutlinedButton(onPressed: () => Navigator.of(context).pop(), child: const Text('Cancel')),
        FilledButton(onPressed: _ok, child: const Text('OK')),
      ],
    );
  }
}

// ---- Past Experiments ------------------------------------------------------------------------------

class _ExperimentTable extends StatelessWidget {
  const _ExperimentTable({required this.experiments, required this.checked, required this.onToggle});
  final List<Experiment> experiments;
  final Set<String> checked;
  final void Function(String id, bool value) onToggle;

  @override
  Widget build(BuildContext context) {
    return _Card(
      child: experiments.isEmpty
          ? const _Empty('No past experiments')
          : ListView.builder(
              padding: EdgeInsets.zero,
              itemCount: experiments.length,
              itemBuilder: (context, i) {
                final e = experiments[i];
                final on = checked.contains(e.id);
                return InkWell(
                  onTap: () => onToggle(e.id, !on),
                  child: Container(
                    height: _rowHeight,
                    color: i.isOdd ? _stripe(context) : null,
                    padding: const EdgeInsets.only(left: 6, right: 10),
                    child: Row(children: [
                      Checkbox(value: on, onChanged: (v) => onToggle(e.id, v ?? false)),
                      Expanded(child: Text(e.displayNoNote, overflow: TextOverflow.ellipsis)),
                    ]),
                  ),
                );
              },
            ),
    );
  }
}

/// A checkbox with its label, tappable as a whole (CheckboxListTile without the tile padding).
class _CheckRow extends StatelessWidget {
  const _CheckRow({required this.label, required this.value, required this.onChanged});
  final String label;
  final bool value;
  final ValueChanged<bool?> onChanged;

  @override
  Widget build(BuildContext context) {
    return InkWell(
      onTap: () => onChanged(!value),
      borderRadius: BorderRadius.circular(4),
      child: SizedBox(
        height: isTouchPlatform ? 44 : 36,
        child: Row(children: [
          Checkbox(value: value, onChanged: onChanged),
          Flexible(child: Text(label)),
        ]),
      ),
    );
  }
}

class _HistoricalExperimentsPage extends StatefulWidget {
  const _HistoricalExperimentsPage();
  @override
  State<_HistoricalExperimentsPage> createState() => _HistoricalExperimentsPageState();
}

class _HistoricalExperimentsPageState extends State<_HistoricalExperimentsPage> {
  List<Experiment> _list = ResultsStore.instance.experiments();
  final Set<String> _checked = {};
  bool _sharksOnly = false;

  void _refresh() => setState(() {
        _list = ResultsStore.instance.experiments();
        _checked.removeWhere((id) => !_list.any((e) => e.id == id));
      });

  void _selectAll() {
    // on_select_all: toggles all on unless some (but not all) are checked.
    final some = _checked.isNotEmpty && _checked.length < _list.length;
    setState(() {
      if (!some && _checked.length == _list.length && _list.isNotEmpty) {
        _checked.clear();
      } else {
        _checked.addAll(_list.map((e) => e.id));
      }
    });
  }

  Future<void> _export() async {
    if (_checked.isEmpty) return showMessage(context, 'No Selection', 'Please select at least one experiment to export.');
    final (csv, err) = ResultsStore.instance.combinedCsv(_checked.toList(), _sharksOnly);
    if (err != null) return showMessage(context, 'No CSVs Found', err);
    final Uri? saved;
    try {
      saved = await FilePicker.saveFile(
        dialogTitle: 'Save Combined CSV',
        fileName: 'combined_results.csv',
        bytes: Uint8List.fromList(utf8.encode(csv!)),
        mimeType: 'text/csv',
        type: FileType.custom,
        allowedExtensions: ['csv'],
      );
    } catch (e) {
      if (mounted) await showMessage(context, 'Save Error', 'Failed to save combined CSV: $e');
      return;
    }
    if (saved == null || !mounted) return;
    final where = saved.scheme == 'file' ? saved.toFilePath() : saved.toString();
    await showMessage(context, 'Export Complete', 'Combined CSV saved to:\n$where');
  }

  Future<void> _delete() async {
    if (_checked.isEmpty) return showMessage(context, 'No Selection', 'Please select at least one experiment to delete.');
    final n = _checked.length;
    final yes = await showQuestion(context, 'Confirm Deletion',
        'This will permanently delete the results of $n historical experiment${n > 1 ? 's' : ''}. This action cannot be undone.\n\nDo you want to continue?');
    if (!yes || !mounted) return;
    var removed = 0;
    for (final id in _checked.toList()) {
      if (ResultsStore.instance.deleteExperiment(id)) removed++;
    }
    _refresh();
    if (mounted) await showMessage(context, 'Experiments Deleted', '$removed experiment${removed > 1 ? 's' : ''} deleted.');
  }

  @override
  Widget build(BuildContext context) {
    return Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
      Expanded(
          child: _ExperimentTable(
              experiments: _list, checked: _checked, onToggle: (id, v) => setState(() => v ? _checked.add(id) : _checked.remove(id)))),
      const SizedBox(height: 8),
      _CheckRow(label: 'Export only sharks to CSV', value: _sharksOnly, onChanged: (v) => setState(() => _sharksOnly = v ?? false)),
      const SizedBox(height: 8),
      _ButtonRow([
        QButton('Select All', onPressed: _selectAll),
        QButton('Export Selected Results', primary: true, onPressed: _export),
        QButton('Delete Selected Results', onPressed: _delete),
      ]),
    ]);
  }
}

// ---- Confidence Threshold ------------------------------------------------------------------------

class _ConfidencePage extends StatefulWidget {
  const _ConfidencePage({required this.settings});
  final AppSettings settings;
  @override
  State<_ConfidencePage> createState() => _ConfidencePageState();
}

class _ConfidencePageState extends State<_ConfidencePage> {
  late final _conf = TextEditingController(text: widget.settings.confidenceThreshold.toStringAsFixed(2));
  late final _min = TextEditingController(text: '${widget.settings.minFrames}');

  Future<void> _save() async {
    final conf = double.tryParse(_conf.text.trim());
    if (conf == null) return showMessage(context, 'Invalid Input', 'Please enter a numeric confidence value between 0 and 1.');
    if (conf < 0 || conf > 1) return showMessage(context, 'Invalid Range', 'Confidence must be between 0 and 1.');
    final min = int.tryParse(_min.text.trim());
    if (min == null) return showMessage(context, 'Invalid Input', 'Please enter an integer for Minimum Frames.');
    if (min < 1) return showMessage(context, 'Invalid Range', 'Minimum Frames must be >= 1.');
    widget.settings.confidenceThreshold = conf;
    widget.settings.minFrames = min;
    await showMessage(context, 'Saved', 'Settings saved');
  }

  Future<void> _reset() async {
    widget.settings.confidenceThreshold = AppSettings.defaultConfidence;
    widget.settings.minFrames = AppSettings.defaultMinFrames;
    setState(() {
      _conf.text = '0.40';
      _min.text = '5';
    });
    await showMessage(context, 'Reset', 'Confidence threshold reset to 0.40 and Minimum Frames reset to 5');
  }

  @override
  Widget build(BuildContext context) {
    return Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
      Expanded(
        child: SingleChildScrollView(
          child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
            _FormCard(rows: [
              (
                'Confidence Threshold:',
                TextField(controller: _conf, inputFormatters: [FilteringTextInputFormatter.allow(RegExp(r'[0-9.]'))])
              ),
              ('Minimum Frames:', TextField(controller: _min, inputFormatters: [FilteringTextInputFormatter.digitsOnly])),
            ]),
            const SizedBox(height: 12),
            Text(
              'Tracks need an average confidence above the threshold and at least the minimum number of detections to count as a shark.',
              style: TextStyle(color: subtleText(context)),
            ),
          ]),
        ),
      ),
      const SizedBox(height: 12),
      _ButtonRow([QButton('Reset to Default', onPressed: _reset), QButton('Save', primary: true, onPressed: _save)]),
    ]);
  }
}

// ---- Playback Settings ----------------------------------------------------------------------------

class _PlaybackSettingsPage extends StatefulWidget {
  const _PlaybackSettingsPage({required this.settings});
  final AppSettings settings;
  @override
  State<_PlaybackSettingsPage> createState() => _PlaybackSettingsPageState();
}

class _PlaybackSettingsPageState extends State<_PlaybackSettingsPage> {
  late final _min = TextEditingController(text: '${widget.settings.playbackMinFrames}');
  late double _speed =
      AppSettings.playbackSpeeds.contains(widget.settings.playbackSpeed) ? widget.settings.playbackSpeed : AppSettings.playbackSpeeds.first;

  static String _fmt(double v) => '${v == v.roundToDouble() ? v.toStringAsFixed(0) : v}x';

  Future<void> _save() async {
    final min = int.tryParse(_min.text.trim());
    if (min == null) return showMessage(context, 'Invalid Input', 'Please enter an integer for Minimum Frames.');
    if (min < 1) return showMessage(context, 'Invalid Range', 'Minimum Frames must be >= 1.');
    widget.settings.playbackMinFrames = min;
    widget.settings.playbackSpeed = _speed;
    await showMessage(context, 'Saved', 'Playback settings saved');
  }

  Future<void> _reset() async {
    widget.settings.playbackMinFrames = AppSettings.defaultPlaybackMinFrames;
    widget.settings.playbackSpeed = AppSettings.defaultPlaybackSpeed;
    setState(() {
      _min.text = '5';
      _speed = AppSettings.defaultPlaybackSpeed;
    });
    await showMessage(context, 'Reset', 'Playback settings reset (5 frames, ${_fmt(AppSettings.defaultPlaybackSpeed)})');
  }

  @override
  Widget build(BuildContext context) {
    return Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
      Expanded(
        child: SingleChildScrollView(
          child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
            _FormCard(rows: [
              ('Minimum Frames:', TextField(controller: _min, inputFormatters: [FilteringTextInputFormatter.digitsOnly])),
              (
                'Default Speed:',
                ComboBox<double>(
                    value: _speed,
                    items: AppSettings.playbackSpeeds,
                    labelOf: _fmt,
                    onChanged: (v) => setState(() => _speed = v ?? _speed)),
              ),
            ]),
            const SizedBox(height: 12),
            Text(
              'Minimum frame count for playback: animations with fewer frames than this value display a single center frame instead of playing, to avoid jittery playback.\n\n'
              'Default speed is the playback rate the Review screen starts at. Detection clips are built from sparsely sampled frames, so they replay much faster than real time — 0.5x gives you longer to judge each detection.',
              style: TextStyle(color: subtleText(context)),
            ),
          ]),
        ),
      ),
      const SizedBox(height: 12),
      _ButtonRow([QButton('Reset to Default', onPressed: _reset), QButton('Save', primary: true, onPressed: _save)]),
    ]);
  }
}

// ---- Detection Labels ---------------------------------------------------------------------------------

class _DetectionLabelsPage extends StatefulWidget {
  const _DetectionLabelsPage({required this.settings});
  final AppSettings settings;
  @override
  State<_DetectionLabelsPage> createState() => _DetectionLabelsPageState();
}

class _DetectionLabelsPageState extends State<_DetectionLabelsPage> {
  final _new = TextEditingController();

  Future<void> _add() async {
    final name = _new.text.trim();
    if (name.isEmpty) return showMessage(context, 'Invalid Input', 'Enter a label name.');
    final labels = widget.settings.detectionLabels;
    if (labels.contains(name)) return showMessage(context, 'Duplicate', '"$name" is already in the list.');
    widget.settings.detectionLabels = [...labels, name];
    setState(_new.clear);
  }

  Future<void> _delete(String label) async {
    final labels = widget.settings.detectionLabels;
    if (labels.length <= 1) return showMessage(context, 'Cannot Delete', 'At least one label must remain.');
    widget.settings.detectionLabels = labels.where((l) => l != label).toList();
    setState(() {});
  }

  Future<void> _reset() async {
    final yes = await showQuestion(context, 'Reset Detection Labels', 'Reset all detection labels to the defaults? This cannot be undone.');
    if (!yes || !mounted) return;
    widget.settings.detectionLabels = List<String>.from(AppSettings.defaultLabels);
    setState(() {});
    await showMessage(context, 'Reset', 'Detection labels reset to defaults.');
  }

  @override
  Widget build(BuildContext context) {
    final labels = widget.settings.detectionLabels;
    return Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
      Expanded(
        child: _Card(
          child: labels.isEmpty
              ? const _Empty('No labels')
              : ListView.builder(
                  padding: EdgeInsets.zero,
                  itemCount: labels.length,
                  itemBuilder: (context, i) => Container(
                    height: _rowHeight,
                    color: i.isOdd ? _stripe(context) : null,
                    padding: const EdgeInsets.only(left: 14, right: 4),
                    child: Row(children: [
                      Expanded(child: Text(labels[i], overflow: TextOverflow.ellipsis)),
                      FlatIconButton(
                        icon: svgIcon('x-lg.svg', color: iconTint(context), size: 12),
                        tooltip: 'Remove label',
                        size: isTouchPlatform ? 44 : 30,
                        onPressed: () => _delete(labels[i]),
                      ),
                    ]),
                  ),
                ),
        ),
      ),
      const SizedBox(height: 12),
      Row(children: [
        Expanded(
          child: SizedBox(
            height: _buttonHeight,
            child: TextField(controller: _new, decoration: const InputDecoration(hintText: 'New label name'), onSubmitted: (_) => _add()),
          ),
        ),
        const SizedBox(width: 8),
        SizedBox(width: 100, height: _buttonHeight, child: QButton('Add', primary: true, onPressed: _add)),
      ]),
      const SizedBox(height: 8),
      _ButtonRow([QButton('Reset to Default', onPressed: _reset)]),
    ]);
  }
}

// ---- Cloud Features -----------------------------------------------------------------------------------

class _CloudUploadPage extends StatefulWidget {
  const _CloudUploadPage({required this.settings});
  final AppSettings settings;
  @override
  State<_CloudUploadPage> createState() => _CloudUploadPageState();
}

class _CloudUploadPageState extends State<_CloudUploadPage> {
  List<Experiment> _list = ResultsStore.instance.experiments();
  final Set<String> _checked = {};

  AppSettings get s => widget.settings;

  void _selectAll() {
    final some = _checked.isNotEmpty && _checked.length < _list.length;
    setState(() {
      if (!some && _checked.length == _list.length && _list.isNotEmpty) {
        _checked.clear();
      } else {
        _checked.addAll(_list.map((e) => e.id));
      }
    });
  }

  Future<void> _upload() async {
    final dirs = _list.where((e) => _checked.contains(e.id)).map((e) => e.dir).toList();
    debugPrint('[upload] Manual upload requested for ${dirs.length} selected experiment(s)');
    final uploader = Uploader.instance;
    for (final dir in dirs) {
      final o = await uploader.uploadExperiment(dir);
      if (!mounted) return;
      await showMessage(
          context,
          o.ok ? 'Upload Finished' : 'Upload Error',
          o.ok
              ? o.message
              : (o.message.startsWith('Upload failed') ? 'Failed to Upload folder to cloud storage: ${o.message}' : o.message));
    }
  }

  Future<void> _onAutoUpload(bool checked) async {
    if (!checked) {
      debugPrint('[upload] Auto-upload disabled by user');
      setState(() => s.autoUpload = false);
      return;
    }
    final yes = await showQuestion(
      context,
      'Enable Automatic Cloud Upload',
      'When enabled, experiments are automatically shared with the development team after you save label changes in review mode.\n\nEnable automatic cloud upload when saving?',
    );
    if (!mounted) return;
    if (!yes) {
      debugPrint('[upload] Auto-upload enable declined at confirmation dialog');
      setState(() {});
      return;
    }
    debugPrint('[upload] Auto-upload enabled by user');
    setState(() => s.autoUpload = true);
  }

  @override
  Widget build(BuildContext context) {
    final uploader = Uploader.instance;
    return ListenableBuilder(
      listenable: uploader,
      builder: (context, _) => Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
        Text(
          'Uploading via cloud will share selected experiments with the SharkEye development team',
          style: TextStyle(fontStyle: FontStyle.italic, color: subtleText(context)),
        ),
        const SizedBox(height: 10),
        Expanded(
          child: _ExperimentTable(
            experiments: _list,
            checked: _checked,
            onToggle: (id, v) => setState(() => v ? _checked.add(id) : _checked.remove(id)),
          ),
        ),
        const SizedBox(height: 8),
        _CheckRow(label: 'Enable automatic Cloud upload when saving', value: s.autoUpload, onChanged: (v) => _onAutoUpload(v ?? false)),
        _CheckRow(
          label: 'Check for app updates on startup',
          value: !s.ignoreUpdate,
          onChanged: (v) => setState(() => s.ignoreUpdate = !(v ?? true)),
        ),
        const SizedBox(height: 8),
        _ButtonRow([
          QButton('Select All', onPressed: () {
            setState(() => _list = ResultsStore.instance.experiments());
            _selectAll();
          }),
          QButton(uploader.busy ? uploader.status : 'Upload Selected Results to Cloud',
              primary: true, onPressed: uploader.busy || _checked.isEmpty ? null : _upload),
        ]),
      ]),
    );
  }
}

// ---- Accessibility -----------------------------------------------------------------------------------

class _AccessibilityPage extends StatefulWidget {
  const _AccessibilityPage({required this.settings});
  final AppSettings settings;
  @override
  State<_AccessibilityPage> createState() => _AccessibilityPageState();
}

class _AccessibilityPageState extends State<_AccessibilityPage> {
  late Color _color = widget.settings.annotationColor;
  late int _boxT = widget.settings.boxThickness, _textT = widget.settings.textThickness;
  late double _scale = widget.settings.textScale;
  late final _boxC = TextEditingController(text: '$_boxT');
  late final _textC = TextEditingController(text: '$_textT');
  late final _scaleC = TextEditingController(text: _fmt(_scale));

  static String _fmt(double v) => v == v.roundToDouble() ? v.toStringAsFixed(1) : v.toString();

  /// Live field values, falling back to the last saved ones while a field is mid-edit.
  (int, int, double) get _preview {
    int asInt(String t, int fb, int lo, int hi) {
      final v = int.tryParse(t.trim());
      return v != null && v >= lo && v <= hi ? v : fb;
    }

    final s = double.tryParse(_scaleC.text.trim());
    return (asInt(_boxC.text, _boxT, 1, 20), asInt(_textC.text, _textT, 1, 20), s != null && s >= 0.1 && s <= 10 ? s : _scale);
  }

  Future<void> _pick() async {
    final c = await pickColor(context, _color, 'Select Annotation Color');
    if (c != null) setState(() => _color = c);
  }

  Future<void> _save() async {
    final bt = int.tryParse(_boxC.text.trim());
    if (bt == null) return showMessage(context, 'Invalid Input', 'Please enter an integer for Box Thickness.');
    if (bt < 1 || bt > 20) return showMessage(context, 'Invalid Range', 'Box Thickness must be between 1 and 20.');
    final tt = int.tryParse(_textC.text.trim());
    if (tt == null) return showMessage(context, 'Invalid Input', 'Please enter an integer for Text Thickness.');
    if (tt < 1 || tt > 20) return showMessage(context, 'Invalid Range', 'Text Thickness must be between 1 and 20.');
    final ts = double.tryParse(_scaleC.text.trim());
    if (ts == null) return showMessage(context, 'Invalid Input', 'Please enter a number for Text Scale.');
    if (ts < 0.1 || ts > 10) return showMessage(context, 'Invalid Range', 'Text Scale must be between 0.1 and 10.0.');
    final s = widget.settings;
    s.annotationColor = _color;
    s.boxThickness = bt;
    s.textThickness = tt;
    s.textScale = ts;
    setState(() {
      _boxT = bt;
      _textT = tt;
      _scale = ts;
    });
    await showMessage(context, 'Saved', 'Accessibility settings saved successfully.');
  }

  Future<void> _reset() async {
    setState(() {
      _color = AppSettings.defaultAnnotationColor;
      _boxT = 2;
      _textT = 2;
      _scale = 2.0;
      _boxC.text = '2';
      _textC.text = '2';
      _scaleC.text = '2.0';
    });
    await showMessage(context, 'Reset', 'Accessibility settings reset to defaults.');
  }

  @override
  Widget build(BuildContext context) {
    final (bt, tt, ts) = _preview;
    final c = _color;
    final rgb = '${(c.r * 255).round()}, ${(c.g * 255).round()}, ${(c.b * 255).round()}';
    final form = _FormCard(labelWidth: 140, rows: [
      (
        'Annotation Color:',
        Row(children: [
          ColorChip(color: _color, onTap: _pick),
          const SizedBox(width: 10),
          Flexible(child: Text(rgb, style: TextStyle(color: subtleText(context)))),
        ]),
      ),
      (
        'Box Thickness:',
        TextField(controller: _boxC, inputFormatters: [FilteringTextInputFormatter.digitsOnly], onChanged: (_) => setState(() {}))
      ),
      (
        'Text Thickness:',
        TextField(controller: _textC, inputFormatters: [FilteringTextInputFormatter.digitsOnly], onChanged: (_) => setState(() {}))
      ),
      (
        'Text Scale:',
        TextField(
            controller: _scaleC, inputFormatters: [FilteringTextInputFormatter.allow(RegExp(r'[0-9.]'))], onChanged: (_) => setState(() {}))
      ),
    ]);
    final preview = Column(crossAxisAlignment: CrossAxisAlignment.stretch, mainAxisSize: MainAxisSize.min, children: [
      const Text('Preview', style: TextStyle(fontWeight: FontWeight.bold)),
      const SizedBox(height: 6),
      AspectRatio(
        aspectRatio: 16 / 9,
        child: ClipRRect(
          borderRadius: BorderRadius.circular(6),
          child: CustomPaint(painter: _AnnotationPreviewPainter(color: _color, boxThickness: bt, textThickness: tt, textScale: ts)),
        ),
      ),
    ]);
    return Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
      Expanded(
        child: LayoutBuilder(builder: (context, box) {
          // Side by side when there's room; otherwise the preview stacks under the form.
          final sideBySide = box.maxWidth >= 600;
          return SingleChildScrollView(
            child: sideBySide
                ? Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
                    SizedBox(width: 370, child: form),
                    const SizedBox(width: 16),
                    Expanded(child: preview),
                  ])
                : Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
                    form,
                    const SizedBox(height: 14),
                    preview,
                  ]),
          );
        }),
      ),
      const SizedBox(height: 12),
      _ButtonRow([QButton('Reset to Default', onPressed: _reset), QButton('Save', primary: true, onPressed: _save)]),
    ]);
  }
}

/// render_annotation_preview: the sample box + "Shark: 0.87" drawn at 640x360 with the
/// literal cv2 parameters, shown scaled to the preview's width.
class _AnnotationPreviewPainter extends CustomPainter {
  _AnnotationPreviewPainter({required this.color, required this.boxThickness, required this.textThickness, required this.textScale});
  final Color color;
  final int boxThickness;
  final int textThickness;
  final double textScale;

  @override
  void paint(Canvas canvas, Size size) {
    final s = size.width / 640; // render-space -> display-space
    canvas.save();
    canvas.clipRect(Offset.zero & size);
    // Muted ocean backdrop: BGR (110,84,46) -> (138,106,62) gradient top to bottom.
    final bg = Paint()
      ..shader = const LinearGradient(
        begin: Alignment.topCenter,
        end: Alignment.bottomCenter,
        colors: [Color.fromARGB(255, 46, 84, 110), Color.fromARGB(255, 62, 106, 138)],
      ).createShader(Offset.zero & size);
    canvas.drawRect(Offset.zero & size, bg);
    canvas.scale(s, s);
    final rect = const Rect.fromLTRB(40, 150, 380, 290);
    canvas.drawRect(
        rect,
        Paint()
          ..color = color
          ..style = PaintingStyle.stroke
          ..strokeWidth = boxThickness.toDouble());
    // cv2.FONT_HERSHEY_SIMPLEX at scale 1 is ~22 px tall; thickness becomes a stroke.
    final tp = TextPainter(
      text: TextSpan(
        text: 'Shark: 0.87',
        style: TextStyle(
          fontSize: 22 * textScale,
          fontFamily: 'Helvetica',
          foreground: Paint()
            ..color = color
            ..style = PaintingStyle.stroke
            ..strokeWidth = math.max(1, textThickness.toDouble()),
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    tp.paint(canvas, Offset(40, 150 - 10 - tp.height));
    canvas.restore();
  }

  @override
  bool shouldRepaint(covariant _AnnotationPreviewPainter old) =>
      old.color != color || old.boxThickness != boxThickness || old.textThickness != textThickness || old.textScale != textScale;
}
