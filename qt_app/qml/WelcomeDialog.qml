import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import SharkEye

// First-launch welcome / tutorial (condensed guided tour with skip).
Dialog {
    id: dlg
    title: "Welcome to SharkEye"
    modal: true; anchors.centerIn: parent; width: 520
    standardButtons: Dialog.NoButton
    signal startTour()
    contentItem: ColumnLayout {
        spacing: 14
        Label {
            text: "SharkEye analyses drone footage to detect, track and measure sharks.\n\nThe guided tour walks you through a complete run on a bundled sample clip: selecting a video, processing it, and reviewing the detections. It takes about a minute."
            wrapMode: Text.Wrap; Layout.fillWidth: true; Layout.preferredWidth: 480
        }
        RowLayout {
            Layout.alignment: Qt.AlignRight
            Button { text: "Skip"; onClicked: { AppSettings.tutorialSeen = true; dlg.close() } }
            Button { text: "Start tour"; highlighted: true; onClicked: { dlg.close(); dlg.startTour() } }
        }
    }
}
