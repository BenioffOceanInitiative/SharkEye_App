// The 60px navy header (setup_home_banner): left nav button, centred logo, right actions.
// Help and Report a Problem are reachable from every screen; Settings only from Home; the
// left button is "Review Previous Experiments" on Home and "Home" on Review. Narrower than
// [_compactWidth] (iPad portrait, split view) the buttons drop their labels so they never
// collide with the centred logo; tooltips still name them.
import 'package:flutter/material.dart';

import 'theme.dart';

const double _compactWidth = 960;

class BannerKeys {
  static final left = GlobalKey(debugLabel: 'banner.left');
  static final settings = GlobalKey(debugLabel: 'banner.settings');
  static final help = GlobalKey(debugLabel: 'banner.help');
  static final report = GlobalKey(debugLabel: 'banner.report');
}

class HomeBanner extends StatelessWidget {
  const HomeBanner({
    super.key,
    required this.onReview,
    required this.showHomeButton,
    required this.onHome,
    required this.onHistory,
    required this.onSettings,
    required this.onHelp,
    required this.onReport,
  });

  /// true while the Review screen is shown.
  final bool onReview;
  /// On Review: the Home button is hidden while a fresh run still has to be confirmed.
  final bool showHomeButton;
  final VoidCallback onHome;
  final VoidCallback onHistory;
  final VoidCallback onSettings;
  final VoidCallback onHelp;
  final VoidCallback onReport;

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(builder: (context, c) => _build(context, c.maxWidth < _compactWidth));
  }

  Widget _build(BuildContext context, bool compact) {
    return Container(
      height: bannerHeight,
      color: brandNavy,
      padding: EdgeInsets.symmetric(horizontal: compact ? 8 : 20),
      child: Stack(
        children: [
          Align(
            alignment: Alignment.centerLeft,
            child: onReview
                ? (showHomeButton
                    ? BannerButton(compact: compact, key: BannerKeys.left, text: 'Home', icon: 'house-fill.svg', tooltip: 'Go to Home', onPressed: onHome)
                    : const SizedBox.shrink())
                : BannerButton(
                    compact: compact,
                    key: BannerKeys.left,
                    text: 'Review Previous Experiments',
                    icon: 'clock-history.svg',
                    tooltip: 'Previous Experiments',
                    onPressed: onHistory),
          ),
          Center(child: Image.asset('assets/images/logo-white.png', height: 40, fit: BoxFit.contain)),
          Align(
            alignment: Alignment.centerRight,
            child: Row(mainAxisSize: MainAxisSize.min, children: [
              if (!onReview) ...[
                BannerButton(compact: compact, key: BannerKeys.settings, text: 'Settings', icon: 'gear-fill.svg', tooltip: 'Settings', onPressed: onSettings),
                SizedBox(width: compact ? 2 : 8),
              ],
              BannerButton(compact: compact, key: BannerKeys.help, text: 'Help', icon: 'question-circle-fill.svg', tooltip: 'Open the user guide', onPressed: onHelp),
              SizedBox(width: compact ? 2 : 8),
              BannerButton(
                  compact: compact,
                  key: BannerKeys.report,
                  text: 'Report a Problem',
                  icon: 'exclamation-circle-fill.svg',
                  tooltip: 'Send feedback to the SharkEye team',
                  onPressed: onReport),
            ]),
          ),
        ],
      ),
    );
  }
}

/// Labelled banner button (icon + text) on the fixed navy brand surface (BANNER_BUTTON).
class BannerButton extends StatelessWidget {
  const BannerButton({super.key, required this.text, required this.icon, required this.onPressed, this.tooltip, this.enabled = true, this.compact = false});
  final String text;
  final String icon;
  final VoidCallback onPressed;
  final String? tooltip;
  final bool enabled;

  /// Icon only (narrow windows); the tooltip falls back to [text].
  final bool compact;

  @override
  Widget build(BuildContext context) {
    final iconWidget = svgIcon(icon, color: enabled ? onBrand : Colors.white.withValues(alpha: 0.35), size: 20);
    if (compact) {
      return Tooltip(
        message: tooltip ?? text,
        child: IconButton(
          onPressed: enabled ? onPressed : null,
          icon: iconWidget,
          constraints: const BoxConstraints.tightFor(width: 44, height: 44),
          style: IconButton.styleFrom(overlayColor: Colors.white),
        ),
      );
    }
    final button = TextButton.icon(
      onPressed: enabled ? onPressed : null,
      style: TextButton.styleFrom(
        foregroundColor: onBrand,
        disabledForegroundColor: Colors.white.withValues(alpha: 0.35),
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
        minimumSize: const Size(0, 32),
        textStyle: const TextStyle(fontSize: 13),
        overlayColor: Colors.white,
        shape: const RoundedRectangleBorder(borderRadius: BorderRadius.all(Radius.circular(4))),
      ),
      icon: iconWidget,
      label: Text(text),
    );
    return tooltip == null ? button : Tooltip(message: tooltip!, child: button);
  }
}
