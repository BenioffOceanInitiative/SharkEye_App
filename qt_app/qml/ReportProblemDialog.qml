import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import SharkEye

// "Report a Problem": collects a description and opens a pre-filled GitHub issue.
Dialog {
    id: dlg
    title: "Report a Problem"
    modal: true; anchors.centerIn: parent; width: 520
    standardButtons: Dialog.NoButton
    contentItem: ColumnLayout {
        spacing: 10
        Label { text: "Describe what went wrong. This opens a new GitHub issue in your browser with the text pre-filled."; wrapMode: Text.Wrap; Layout.fillWidth: true }
        ScrollView {
            Layout.fillWidth: true; Layout.preferredHeight: 160
            TextArea { id: body; wrapMode: TextEdit.Wrap; placeholderText: "What happened? What did you expect?" }
        }
        RowLayout {
            Layout.alignment: Qt.AlignRight
            Button { text: "Cancel"; onClicked: dlg.close() }
            Button {
                text: "Open Issue"; highlighted: true; enabled: body.text.trim() !== ""
                onClicked: {
                    const url = "https://github.com/BenioffOceanInitiative/SharkEye_App/issues/new?title="
                        + encodeURIComponent("SharkEye (Qt) problem report") + "&body="
                        + encodeURIComponent(body.text + "\n\n---\nApp: SharkEye Qt " + Qt.application.version + " on " + Qt.platform.os)
                    Qt.openUrlExternally(url)
                    dlg.close()
                }
            }
        }
    }
}
