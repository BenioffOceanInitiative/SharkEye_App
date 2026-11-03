import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import SharkEye

// QMessageBox stand-in with arbitrary button labels. `clicked(label)` fires for the pressed one.
Dialog {
    id: dlg
    property alias text: body.text
    property var buttons: ["OK"]
    property bool checkable: false
    property alias checkText: check.text
    property alias checked: check.checked
    signal clicked(string button)

    modal: true
    anchors.centerIn: parent
    width: Math.min(520, parent ? parent.width - 40 : 520)
    standardButtons: Dialog.NoButton
    padding: 20

    contentItem: ColumnLayout {
        spacing: 14
        Label { id: body; wrapMode: Text.Wrap; Layout.fillWidth: true; Layout.preferredWidth: 460 }
        CheckBox { id: check; visible: dlg.checkable }
        RowLayout {
            Layout.alignment: Qt.AlignRight
            Repeater {
                model: dlg.buttons
                Button {
                    text: modelData
                    onClicked: { dlg.clicked(modelData); dlg.close() }
                }
            }
        }
    }
}
