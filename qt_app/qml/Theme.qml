pragma Singleton
import QtQuick

// theme.py equivalents.
QtObject {
    readonly property color brandNavy: "#1d2633"
    readonly property color onBrand: "white"
    readonly property bool dark: Qt.styleHints.colorScheme === Qt.Dark
    // Touch-first platforms: hide keyboard-shortcut hints and say "tap" instead of "click".
    readonly property bool touch: Qt.platform.os === "ios" || Qt.platform.os === "android"
    readonly property color window: dark ? "#1e1e1e" : "#f3f3f3"
    readonly property color surface: dark ? "#2a2a2a" : "white"
    readonly property color text: dark ? "#eeeeee" : "#222222"
    readonly property color subtleText: dark ? "#aaaaaa" : "#666666"
    readonly property color border: dark ? "#444444" : "#cccccc"
    readonly property color accent: "#2f80ed"
    readonly property color danger: "#d9534f"
    readonly property color warning: dark ? "#ffd166" : "#9a6a00"
    readonly property color iconTint: dark ? "white" : "#4a4a4a"
    readonly property int bannerHeight: 60
}
