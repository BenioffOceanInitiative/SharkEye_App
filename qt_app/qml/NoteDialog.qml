import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import SharkEye

// "Add Experiment Note": one line, Save / Cancel / Clear.
Dialog {
    id: dlg
    property string experimentId: ""
    property alias note: field.text
    signal noteSaved()
    title: "Add Experiment Note"
    modal: true
    anchors.centerIn: parent
    width: 480
    standardButtons: Dialog.NoButton
    contentItem: ColumnLayout {
        spacing: 12
        TextField { id: field; Layout.fillWidth: true; placeholderText: "Enter a note for this experiment..." }
        RowLayout {
            Layout.alignment: Qt.AlignRight
            Button { text: "Clear"; onClicked: { ResultsStore.setNote(dlg.experimentId, ""); field.text = ""; dlg.noteSaved(); dlg.close() } }
            Button { text: "Cancel"; onClicked: dlg.close() }
            Button { text: "Save"; highlighted: true; onClicked: { ResultsStore.setNote(dlg.experimentId, field.text); dlg.noteSaved(); dlg.close() } }
        }
    }
}
