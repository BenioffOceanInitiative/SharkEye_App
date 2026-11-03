// Shared dialogs and small controls: QMessageBox equivalents, the pill switch
// (SwitchControl), a color picker (QColorDialog), and a labelled form grid.
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../core/settings.dart';
import 'theme.dart';

/// True on iOS/iPadOS/Android: the UI is touch-first there, so keyboard-shortcut hints are hidden
/// (the shortcuts still work if a hardware keyboard is attached).
final bool isTouchPlatform = Platform.isIOS || Platform.isAndroid;

/// QMessageBox.information/warning/critical: title + text + OK.
Future<void> showMessage(BuildContext context, String title, String text) {
  return showDialog<void>(
    context: context,
    builder: (ctx) => AlertDialog(
      title: Text(title),
      content: ConstrainedBox(constraints: const BoxConstraints(maxWidth: 520), child: SelectableText(text)),
      actions: [FilledButton(onPressed: () => Navigator.of(ctx).pop(), child: const Text('OK'))],
    ),
  );
}

/// QMessageBox.question with Yes/No; returns true for Yes.
Future<bool> showQuestion(BuildContext context, String title, String text,
    {String yes = 'Yes', String no = 'No'}) async {
  final r = await showChoice(context, title, text, [yes, no]);
  return r == yes;
}

/// A message box with custom buttons; returns the clicked label (null when dismissed).
Future<String?> showChoice(BuildContext context, String title, String text, List<String> buttons,
    {int primaryIndex = 0}) {
  return showDialog<String>(
    context: context,
    builder: (ctx) => AlertDialog(
      title: Text(title),
      content: ConstrainedBox(constraints: const BoxConstraints(maxWidth: 520), child: Text(text)),
      actions: [
        for (var i = 0; i < buttons.length; i++)
          i == primaryIndex
              ? FilledButton(onPressed: () => Navigator.of(ctx).pop(buttons[i]), child: Text(buttons[i]))
              : OutlinedButton(onPressed: () => Navigator.of(ctx).pop(buttons[i]), child: Text(buttons[i])),
      ],
    ),
  );
}

/// The pill switch between the two shark-fin icons (SwitchControl: bg #777777, knob #DDD).
class SwitchControl extends StatelessWidget {
  const SwitchControl({super.key, required this.checked, required this.onChanged, this.enabled = true});
  final bool checked;
  final ValueChanged<bool> onChanged;
  final bool enabled;

  @override
  Widget build(BuildContext context) {
    const w = 46.0, h = 24.0, knob = 18.0;
    return MouseRegion(
      cursor: enabled ? SystemMouseCursors.click : SystemMouseCursors.basic,
      child: GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTap: enabled ? () => onChanged(!checked) : null,
        child: Opacity(
          opacity: enabled ? 1 : 0.5,
          child: Container(
            width: w,
            height: h,
            decoration: BoxDecoration(color: const Color(0xFF777777), borderRadius: BorderRadius.circular(h / 2)),
            child: AnimatedAlign(
              duration: const Duration(milliseconds: 100),
              alignment: checked ? Alignment.centerRight : Alignment.centerLeft,
              child: Container(
                margin: const EdgeInsets.all(3),
                width: knob,
                height: knob,
                decoration: const BoxDecoration(color: Color(0xFFDDDDDD), shape: BoxShape.circle),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

/// A clickable color chip (QPushButton styled with the color).
class ColorChip extends StatelessWidget {
  const ColorChip({super.key, required this.color, this.onTap, this.width = 80, this.height = 30});
  final Color color;
  final VoidCallback? onTap;
  final double width;
  final double height;

  @override
  Widget build(BuildContext context) {
    return InkWell(
      onTap: onTap,
      child: Container(
        width: width,
        height: height,
        decoration: BoxDecoration(color: color, border: Border.all(color: const Color(0xFF888888)), borderRadius: BorderRadius.circular(4)),
      ),
    );
  }
}

/// QColorDialog.getColor: RGB sliders + hex, live preview. Returns null on Cancel.
Future<Color?> pickColor(BuildContext context, Color initial, String title) {
  return showDialog<Color>(context: context, builder: (ctx) => _ColorPickerDialog(initial: initial, title: title));
}

class _ColorPickerDialog extends StatefulWidget {
  const _ColorPickerDialog({required this.initial, required this.title});
  final Color initial;
  final String title;
  @override
  State<_ColorPickerDialog> createState() => _ColorPickerDialogState();
}

class _ColorPickerDialogState extends State<_ColorPickerDialog> {
  late int r = widget.initial.r255, g = widget.initial.g255, b = widget.initial.b255;
  late final TextEditingController _hex = TextEditingController(text: _hexOf());

  String _hexOf() => '#${r.toRadixString(16).padLeft(2, '0')}${g.toRadixString(16).padLeft(2, '0')}${b.toRadixString(16).padLeft(2, '0')}'.toUpperCase();

  Color get color => Color.fromARGB(255, r, g, b);

  static const _presets = <Color>[
    Color(0xFFFF601F), Color(0xFFFF0000), Color(0xFFFFA500), Color(0xFFFFFF00), Color(0xFF00FF00), Color(0xFF00FFFF),
    Color(0xFF0000FF), Color(0xFFFF00FF), Color(0xFFFFFFFF), Color(0xFF000000), Color(0xFF2F80ED), Color(0xFF39FF14),
  ];

  Widget _slider(String label, int value, ValueChanged<int> set) {
    return Row(children: [
      SizedBox(width: 20, child: Text(label)),
      Expanded(
        child: Slider(value: value.toDouble(), min: 0, max: 255, divisions: 255, onChanged: (v) => setState(() {
          set(v.round());
          _hex.text = _hexOf();
        })),
      ),
      SizedBox(width: 36, child: Text('$value', textAlign: TextAlign.right)),
    ]);
  }

  @override
  Widget build(BuildContext context) {
    return AlertDialog(
      title: Text(widget.title),
      content: SizedBox(
        width: 380,
        child: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
          Wrap(spacing: 6, runSpacing: 6, children: [
            for (final c in _presets)
              InkWell(
                onTap: () => setState(() {
                  r = c.r255;
                  g = c.g255;
                  b = c.b255;
                  _hex.text = _hexOf();
                }),
                child: Container(width: 24, height: 24, decoration: BoxDecoration(color: c, border: Border.all(color: Colors.grey))),
              ),
          ]),
          const SizedBox(height: 12),
          _slider('R', r, (v) => r = v),
          _slider('G', g, (v) => g = v),
          _slider('B', b, (v) => b = v),
          const SizedBox(height: 8),
          Row(children: [
            Container(width: 60, height: 36, decoration: BoxDecoration(color: color, border: Border.all(color: Colors.grey))),
            const SizedBox(width: 12),
            Expanded(
              child: TextField(
                controller: _hex,
                decoration: const InputDecoration(labelText: 'HTML'),
                inputFormatters: [FilteringTextInputFormatter.allow(RegExp(r'[#0-9a-fA-F]'))],
                onChanged: (t) {
                  final s = t.replaceFirst('#', '');
                  if (s.length == 6) {
                    final v = int.tryParse(s, radix: 16);
                    if (v != null) {
                      setState(() {
                        r = (v >> 16) & 0xFF;
                        g = (v >> 8) & 0xFF;
                        b = v & 0xFF;
                      });
                    }
                  }
                },
              ),
            ),
            const SizedBox(width: 12),
            Text('${r},${g},${b}', style: TextStyle(color: subtleText(context))),
          ]),
        ]),
      ),
      actions: [
        OutlinedButton(onPressed: () => Navigator.of(context).pop(), child: const Text('Cancel')),
        FilledButton(onPressed: () => Navigator.of(context).pop(color), child: const Text('OK')),
      ],
    );
  }
}

/// A two-column label/field grid (QGridLayout / QFormLayout).
class FormGrid extends StatelessWidget {
  const FormGrid({super.key, required this.rows, this.labelWidth = 190, this.fieldWidth, this.rowSpacing = 8});
  final List<(String, Widget)> rows;
  final double labelWidth;
  final double? fieldWidth;
  final double rowSpacing;

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        for (var i = 0; i < rows.length; i++) ...[
          if (i > 0) SizedBox(height: rowSpacing),
          Row(children: [
            SizedBox(width: labelWidth, child: Text(rows[i].$1)),
            const SizedBox(width: 8),
            fieldWidth == null ? Expanded(child: rows[i].$2) : SizedBox(width: fieldWidth, child: rows[i].$2),
          ]),
        ],
      ],
    );
  }
}

/// A list/table frame (QTableWidget look): bordered surface with an optional header row.
class TableFrame extends StatelessWidget {
  const TableFrame({super.key, required this.child, this.header, this.maxHeight, this.minHeight});
  final Widget child;
  final Widget? header;
  final double? maxHeight;
  final double? minHeight;

  @override
  Widget build(BuildContext context) {
    return Container(
      constraints: BoxConstraints(maxHeight: maxHeight ?? double.infinity, minHeight: minHeight ?? 0),
      decoration: BoxDecoration(
        color: surfaceColor(context),
        border: Border.all(color: borderColor(context)),
        borderRadius: BorderRadius.circular(4),
      ),
      clipBehavior: Clip.antiAlias,
      child: Column(mainAxisSize: MainAxisSize.min, children: [
        if (header != null)
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 6),
            decoration: BoxDecoration(border: Border(bottom: BorderSide(color: borderColor(context)))),
            child: DefaultTextStyle.merge(style: const TextStyle(fontWeight: FontWeight.w600), child: header!),
          ),
        // ListTiles paint their selected colour and ink on the nearest Material; without this
        // one they'd paint beneath the frame's opaque background and be invisible.
        Flexible(child: Material(type: MaterialType.transparency, child: child)),
      ]),
    );
  }
}

/// Flat icon-only button (FLAT_ICON_BUTTON).
class FlatIconButton extends StatelessWidget {
  const FlatIconButton({super.key, required this.icon, this.onPressed, this.tooltip, this.size = 28});
  final Widget icon;
  final VoidCallback? onPressed;
  final String? tooltip;
  final double size;

  @override
  Widget build(BuildContext context) {
    return IconButton(
      onPressed: onPressed,
      tooltip: tooltip,
      icon: icon,
      iconSize: size - 10,
      constraints: BoxConstraints.tightFor(width: size, height: size),
      padding: EdgeInsets.zero,
      style: IconButton.styleFrom(shape: const RoundedRectangleBorder(borderRadius: BorderRadius.all(Radius.circular(4)))),
    );
  }
}

/// QComboBox: a bordered dropdown that always shows its current text.
class ComboBox<T> extends StatelessWidget {
  const ComboBox({super.key, required this.value, required this.items, required this.onChanged, this.labelOf, this.enabled = true, this.width});
  final T? value;
  final List<T> items;
  final ValueChanged<T?>? onChanged;
  final String Function(T)? labelOf;
  final bool enabled;
  final double? width;

  @override
  Widget build(BuildContext context) {
    final box = Container(
      height: 32,
      padding: const EdgeInsets.only(left: 10, right: 4),
      decoration: BoxDecoration(
        border: Border.all(color: borderColor(context)),
        borderRadius: BorderRadius.circular(6),
        color: surfaceColor(context),
      ),
      child: DropdownButtonHideUnderline(
        child: DropdownButton<T>(
          value: items.contains(value) ? value : null,
          isExpanded: true,
          isDense: true,
          onChanged: enabled ? onChanged : null,
          items: [
            for (final it in items)
              DropdownMenuItem<T>(value: it, child: Text(labelOf?.call(it) ?? '$it', overflow: TextOverflow.ellipsis)),
          ],
        ),
      ),
    );
    return width == null ? box : SizedBox(width: width, child: box);
  }
}
