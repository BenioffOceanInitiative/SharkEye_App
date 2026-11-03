import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import SharkEye

// "Processing Preview": live frame, progress, status, elapsed, cancel.
Dialog {
    id: dlg
    signal cancelRequested()
    property alias statusLabel: statusLabel
    property bool cancelEnabled: true
    title: "Processing Preview"
    modal: false
    closePolicy: Popup.NoAutoClose
    width: 800
    height: 620
    anchors.centerIn: parent
    standardButtons: Dialog.NoButton

    onRejected: { if (ProcessingController.running) { open(); cancelRequested() } }

    contentItem: ColumnLayout {
        spacing: 10
        Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            color: "black"
            radius: 4
            PreviewImage {
                anchors.fill: parent
                anchors.margins: 2
                image: ProcessingController.preview
            }
            Label {
                anchors.centerIn: parent
                visible: ProcessingController.preview.width === 0
                text: "Waiting for first frame…"
                color: "white"
            }
        }
        ProgressBar {
            Layout.fillWidth: true
            indeterminate: ProcessingController.indeterminate
            value: ProcessingController.progress
        }
        RowLayout {
            Label {
                id: statusLabel
                Layout.fillWidth: true
                elide: Text.ElideRight
                text: ProcessingController.status
                    + (ProcessingController.videoCount > 1
                       ? "  (video " + (ProcessingController.currentIndex + 1) + "/" + ProcessingController.videoCount + ": " + ProcessingController.currentVideo + ")"
                       : "")
            }
            Label { text: ProcessingController.elapsed }
        }
        Button {
            Layout.alignment: Qt.AlignRight
            text: "Cancel Processing"
            enabled: dlg.cancelEnabled
            onClicked: dlg.cancelRequested()
        }
    }
}
