import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs

// A clickable colour swatch that opens the platform colour picker.
Rectangle {
    id: swatch
    signal colorPicked(color c)
    width: 48; height: 24; radius: 4
    border.color: "#888"
    TapHandler { onTapped: { picker.selectedColor = swatch.color; picker.open() } }
    ColorDialog { id: picker; onAccepted: swatch.colorPicked(selectedColor) }
}
