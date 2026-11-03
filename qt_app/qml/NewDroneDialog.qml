import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import SharkEye

// "Add New Drone": name + resolution + FOV (radians). Also used to add a resolution to an
// existing drone when `droneName` is preset, and to edit one via editResolution().
Dialog {
    id: dlg
    property string droneName: ""
    property var editing: null   // {width, height, fov} of the resolution being edited
    function editResolution(drone, r) { droneName = drone; editing = r; open() }
    function addResolution(drone) { droneName = drone; editing = null; open() }
    title: editing ? "Edit " + droneName + " Resolution" : droneName === "" ? "Add New Drone" : "Add Resolution to " + droneName
    modal: true; anchors.centerIn: parent; width: Math.min(420, parent ? parent.width - 32 : 420)
    standardButtons: Dialog.NoButton
    onOpened: {
        nameField.text = droneName; error.text = ""
        wField.text = editing ? editing.width : ""
        hField.text = editing ? editing.height : ""
        fovField.text = editing ? editing.fov.toFixed(6) : ""
    }
    onClosed: editing = null
    contentItem: ColumnLayout {
        spacing: 10
        GridLayout {
            columns: 2; columnSpacing: 10; rowSpacing: 8
            Label { text: "Drone Name:" }
            TextField { id: nameField; Layout.fillWidth: true; readOnly: dlg.droneName !== "" }
            Label { text: "Resolution Width:" }
            TextField { id: wField; Layout.fillWidth: true; validator: IntValidator { bottom: 1; top: 20000 } }
            Label { text: "Resolution Height:" }
            TextField { id: hField; Layout.fillWidth: true; validator: IntValidator { bottom: 1; top: 20000 } }
            Label { text: "FOV (radians):" }
            TextField { id: fovField; Layout.fillWidth: true; placeholderText: "e.g. 1.2741 (73°)"; validator: DoubleValidator { bottom: 0; top: 3.2; decimals: 6; notation: DoubleValidator.StandardNotation } }
        }
        Label { id: error; color: Theme.danger; wrapMode: Text.Wrap; Layout.fillWidth: true }
        RowLayout {
            Layout.alignment: Qt.AlignRight
            Button { text: "Cancel"; onClicked: dlg.close() }
            Button {
                text: "Save"; highlighted: true
                onClicked: {
                    const w = parseInt(wField.text), h = parseInt(hField.text)
                    const e = AppSettings.addDrone(nameField.text, w, h, parseFloat(fovField.text))
                    if (e) { error.text = e; return }
                    // Editing a resolution's size: drop the old entry once the new one is saved.
                    if (dlg.editing && (dlg.editing.width !== w || dlg.editing.height !== h))
                        AppSettings.removeResolution(dlg.droneName, dlg.editing.width, dlg.editing.height)
                    dlg.close()
                }
            }
        }
    }
}
