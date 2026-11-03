// theme.py equivalents: brand constants, light/dark adaptive colors, tinted SVG glyphs.
import 'package:flutter/material.dart';
import 'package:flutter_svg/flutter_svg.dart';

/// The home banner is a fixed brand surface (dark navy) in both themes.
const brandNavy = Color(0xFF1D2633);
const onBrand = Colors.white;
const bannerHeight = 60.0;
const tutorialOrange = Color(0xFFFF6020);

bool isDark(BuildContext context) => Theme.of(context).brightness == Brightness.dark;

/// Icon tint that keeps contrast against the themed window background.
Color iconTint(BuildContext context) => isDark(context) ? Colors.white : const Color(0xFF4A4A4A);

/// Amber warning text that stays legible in both light and dark mode.
Color warningTextColor(BuildContext context) => isDark(context) ? const Color(0xFFFFD166) : const Color(0xFF9A6A00);

Color subtleText(BuildContext context) => isDark(context) ? const Color(0xFFAAAAAA) : const Color(0xFF666666);
Color surfaceColor(BuildContext context) => isDark(context) ? const Color(0xFF2A2A2A) : Colors.white;
Color borderColor(BuildContext context) => isDark(context) ? const Color(0xFF444444) : const Color(0xFFCCCCCC);
Color selectionColor(BuildContext context) => isDark(context) ? const Color(0xFF3A4A66) : const Color(0xFFDBE7FF);
const dangerColor = Color(0xFFD9534F);

ThemeData buildTheme(Brightness brightness) {
  final scheme = ColorScheme.fromSeed(seedColor: const Color(0xFF0A5C8A), brightness: brightness);
  const radius = BorderRadius.all(Radius.circular(6));
  return ThemeData(
    useMaterial3: true,
    colorScheme: scheme,
    brightness: brightness,
    visualDensity: VisualDensity.compact,
    scaffoldBackgroundColor: brightness == Brightness.dark ? const Color(0xFF1E1E1E) : const Color(0xFFF3F3F3),
    dialogTheme: DialogThemeData(shape: const RoundedRectangleBorder(borderRadius: BorderRadius.all(Radius.circular(10)))),
    inputDecorationTheme: const InputDecorationTheme(
      isDense: true,
      border: OutlineInputBorder(borderRadius: radius),
      contentPadding: EdgeInsets.symmetric(horizontal: 10, vertical: 10),
    ),
    filledButtonTheme: FilledButtonThemeData(
      style: FilledButton.styleFrom(shape: const RoundedRectangleBorder(borderRadius: radius)),
    ),
    elevatedButtonTheme: ElevatedButtonThemeData(
      style: ElevatedButton.styleFrom(shape: const RoundedRectangleBorder(borderRadius: radius), elevation: 0),
    ),
    outlinedButtonTheme: OutlinedButtonThemeData(
      style: OutlinedButton.styleFrom(shape: const RoundedRectangleBorder(borderRadius: radius)),
    ),
    textButtonTheme: TextButtonThemeData(
      style: TextButton.styleFrom(shape: const RoundedRectangleBorder(borderRadius: radius)),
    ),
    tooltipTheme: const TooltipThemeData(waitDuration: Duration(milliseconds: 500)),
  );
}

/// An SVG from assets/images tinted to `color` (colored_svg_icon). Pass color=null to keep
/// the glyph's own fill (the two shark-fin icons).
Widget svgIcon(String name, {Color? color, double size = 16, double? width, double? height}) {
  return SvgPicture.asset(
    'assets/images/$name',
    width: width ?? size,
    height: height ?? size,
    colorFilter: color == null ? null : ColorFilter.mode(color, BlendMode.srcIn),
  );
}

/// Qt-style push button: outlined, compact, with optional leading icon.
class QButton extends StatelessWidget {
  const QButton(this.text, {super.key, this.onPressed, this.icon, this.primary = false, this.expand = false, this.tooltip});
  final String text;
  final VoidCallback? onPressed;
  final Widget? icon;
  final bool primary;
  final bool expand;
  final String? tooltip;

  @override
  Widget build(BuildContext context) {
    Widget child = primary
        ? FilledButton.icon(onPressed: onPressed, icon: icon ?? const SizedBox.shrink(), label: Text(text))
        : OutlinedButton.icon(onPressed: onPressed, icon: icon ?? const SizedBox.shrink(), label: Text(text));
    if (icon == null) {
      child = primary ? FilledButton(onPressed: onPressed, child: Text(text)) : OutlinedButton(onPressed: onPressed, child: Text(text));
    }
    if (tooltip != null) child = Tooltip(message: tooltip!, child: child);
    return expand ? SizedBox(width: double.infinity, child: child) : child;
  }
}
