import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs
import SharkEye

// Settings: left category list, right page (SettingsDialog + its QDialog pages).
Dialog {
    id: dlg
    modal: true; anchors.centerIn: parent
    // Near full-screen on touch devices; a centred sheet on desktop.
    readonly property int edge: Theme.touch ? 16 : 40
    width: Math.min(960, parent ? parent.width - edge : 960)
    height: Math.min(Theme.touch ? 900 : 620, parent ? parent.height - edge : 620)
    // Narrow (iPad split view, small windows): the sidebar becomes a page picker at the top.
    readonly property bool narrow: width < 700
    padding: 0
    onOpened: { pastPage.refresh(); cloudPage.refresh(); dronePage.refresh() }

    readonly property var pages: ["Drone Settings", "Past Experiments", "Confidence Threshold", "Detection Labels", "Cloud Features", "Accessibility", "Playback Settings"]
    readonly property var subtitles: [
        "Camera field of view for each drone and video resolution. Lengths are converted to feet with these values.",
        "Export or delete the results of past experiments.",
        "Decide which tracks count as sharks.",
        "Labels reviewers can assign to each detection.",
        "Share experiments with the Benioff Ocean Science Laboratory to improve the detection model.",
        "How bounding boxes and labels are drawn on frames.",
        "How detection clips play on the Review screen."
    ]
    function showPage(i) { categories.currentIndex = Math.max(0, Math.min(pages.length - 1, i)) }

    background: Rectangle { color: Theme.window; radius: 8; border.color: Theme.border }

    // ---- Reusable pieces
    // Bordered panel holding a list or form (PyQt6's framed QListWidget/QTreeWidget look).
    component Card: Rectangle {
        color: Theme.surface; border.color: Theme.border; radius: 6
        clip: true
    }
    // Uniform row of full-width buttons under a page (PyQt6 lays these out the same way).
    component ButtonRow: RowLayout {
        Layout.fillWidth: true
        spacing: 8
    }
    component WideButton: Button { Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.preferredHeight: Theme.touch ? 44 : 34 }
    component Divider: Rectangle { Layout.fillWidth: true; implicitHeight: 1; color: Theme.border }
    // Checkable experiment list shared by Past Experiments and Cloud Features.
    component ExperimentList: Card {
        id: el
        property var list: []
        property var checked: ({})
        signal toggledItem(string id, bool on)
        ListView {
            anchors.fill: parent; anchors.margins: 1
            clip: true
            model: el.list
            ScrollBar.vertical: ScrollBar {}
            delegate: Rectangle {
                width: ListView.view.width; height: 40
                color: index % 2 ? (Theme.dark ? "#2f2f2f" : "#f8f8f8") : "transparent"
                CheckBox {
                    anchors.fill: parent; anchors.leftMargin: 8
                    text: modelData.display
                    checked: el.checked[modelData.id] === true
                    onToggled: el.toggledItem(modelData.id, checked)
                }
            }
            Label { anchors.centerIn: parent; visible: el.list.length === 0; text: "No experiments yet"; color: Theme.subtleText }
        }
    }
    component FieldLabel: Label { Layout.preferredWidth: 200; color: Theme.text }

    contentItem: ColumnLayout {
        spacing: 0

        // Title bar
        Rectangle {
            Layout.fillWidth: true; Layout.preferredHeight: 52
            color: Theme.brandNavy; radius: 8
            Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 8; color: Theme.brandNavy }  // square off bottom corners
            RowLayout {
                anchors.fill: parent; anchors.leftMargin: 18; anchors.rightMargin: 8
                Image { source: "qrc:/images/gear-fill.svg"; sourceSize: Qt.size(18, 18) }
                Label { text: "Settings"; color: Theme.onBrand; font.pixelSize: 17; font.bold: true; Layout.fillWidth: true }
                ToolButton {
                    icon.source: "qrc:/images/x-lg.svg"; icon.color: Theme.onBrand; icon.width: 14; icon.height: 14
                    onClicked: dlg.close()
                }
            }
        }

        RowLayout {
            Layout.fillWidth: true; Layout.fillHeight: true
            spacing: 0

            // Category sidebar
            Rectangle {
                visible: !dlg.narrow
                Layout.preferredWidth: 210; Layout.fillHeight: true
                color: Theme.surface
                Rectangle { anchors.right: parent.right; width: 1; height: parent.height; color: Theme.border }
                ListView {
                    id: categories
                    anchors.fill: parent; anchors.topMargin: 10; anchors.rightMargin: 1
                    model: dlg.pages
                    currentIndex: 0
                    interactive: false
                    delegate: ItemDelegate {
                        id: cat
                        width: categories.width; height: Theme.touch ? 48 : 40
                        readonly property bool current: ListView.isCurrentItem
                        onClicked: categories.currentIndex = index
                        background: Rectangle {
                            color: cat.current ? (Theme.dark ? "#33405a" : "#e6effc") : cat.hovered ? (Theme.dark ? "#303030" : "#f2f2f2") : "transparent"
                            Rectangle { visible: cat.current; width: 3; height: parent.height; color: Theme.accent }
                        }
                        contentItem: Label {
                            leftPadding: 10
                            text: modelData
                            verticalAlignment: Text.AlignVCenter
                            font.bold: cat.current
                            color: cat.current ? Theme.accent : Theme.text
                        }
                    }
                }
            }

            // Page area
            ColumnLayout {
                Layout.fillWidth: true; Layout.fillHeight: true
                Layout.margins: dlg.narrow ? 14 : 20
                spacing: 14

                ComboBox {
                    visible: dlg.narrow
                    Layout.fillWidth: true; Layout.preferredHeight: Theme.touch ? 44 : 34
                    model: dlg.pages
                    currentIndex: categories.currentIndex
                    onActivated: (i) => categories.currentIndex = i
                }

                ColumnLayout {
                    spacing: 4
                    Layout.fillWidth: true
                    Label { text: dlg.pages[categories.currentIndex]; font.pixelSize: 20; font.bold: true; color: Theme.text }
                    Label { text: dlg.subtitles[categories.currentIndex]; color: Theme.subtleText; wrapMode: Text.Wrap; Layout.fillWidth: true }
                }

                StackLayout {
                    Layout.fillWidth: true; Layout.fillHeight: true
                    currentIndex: categories.currentIndex

                    // ---- Drone Settings
                    ColumnLayout {
                        id: dronePage
                        spacing: 12
                        property var drones: []
                        function refresh() {
                            const names = AppSettings.droneNames
                            drones = names.map(n => ({ name: n, res: AppSettings.droneResolutions(n) }))
                        }
                        Connections { target: AppSettings; function onChanged() { dronePage.refresh() } }
                        Card {
                            Layout.fillWidth: true; Layout.fillHeight: true
                            ScrollView {
                                id: droneScroll
                                anchors.fill: parent; anchors.margins: 1
                                contentWidth: availableWidth
                                ColumnLayout {
                                    width: droneScroll.availableWidth
                                    spacing: 0
                                    Repeater {
                                        model: dronePage.drones
                                        ColumnLayout {
                                            id: droneBlock
                                            property var drone: modelData
                                            Layout.fillWidth: true
                                            spacing: 0
                                            Divider { visible: index > 0 }
                                            RowLayout {
                                                Layout.fillWidth: true; Layout.preferredHeight: 46
                                                Layout.leftMargin: 14; Layout.rightMargin: 8
                                                Label { text: droneBlock.drone.name; font.bold: true; font.pixelSize: 15 }
                                                Label {
                                                    text: droneBlock.drone.res.length + (droneBlock.drone.res.length === 1 ? " resolution" : " resolutions")
                                                    color: Theme.subtleText
                                                    Layout.fillWidth: true
                                                }
                                                Button { text: "Add Resolution"; flat: true; palette.buttonText: Theme.accent; onClicked: addResDialog.addResolution(droneBlock.drone.name) }
                                                Button {
                                                    text: "Delete Drone"; flat: true
                                                    palette.buttonText: Theme.danger
                                                    onClicked: { confirmDeleteDrone.drone = droneBlock.drone.name; confirmDeleteDrone.open() }
                                                }
                                            }
                                            Repeater {
                                                model: droneBlock.drone.res
                                                Rectangle {
                                                    Layout.fillWidth: true; Layout.preferredHeight: Theme.touch ? 48 : 38
                                                    color: Theme.dark ? "#262626" : "#fafafa"
                                                    TapHandler { onDoubleTapped: addResDialog.editResolution(droneBlock.drone.name, modelData) }
                                                    RowLayout {
                                                        anchors.fill: parent; anchors.leftMargin: 34; anchors.rightMargin: 8
                                                        Label { text: modelData.width + " × " + modelData.height; Layout.preferredWidth: 120; font.family: "Menlo" }
                                                        Label {
                                                            text: "FOV " + modelData.fov.toFixed(6) + " rad  ·  " + (modelData.fov * 180 / Math.PI).toFixed(1) + "°"
                                                            color: Theme.subtleText; Layout.fillWidth: true
                                                        }
                                                        ToolButton {
                                                            icon.source: "qrc:/images/pencil-fill.svg"; icon.color: Theme.iconTint
                                                            icon.width: 14; icon.height: 14
                                                            ToolTip.visible: hovered; ToolTip.text: "Edit resolution"
                                                            onClicked: addResDialog.editResolution(droneBlock.drone.name, modelData)
                                                        }
                                                        ToolButton {
                                                            icon.source: "qrc:/images/trash-fill.svg"; icon.color: Theme.danger
                                                            icon.width: 14; icon.height: 14
                                                            ToolTip.visible: hovered; ToolTip.text: "Delete resolution"
                                                            onClicked: { confirmDeleteRes.drone = droneBlock.drone.name; confirmDeleteRes.res = modelData; confirmDeleteRes.open() }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            Label { anchors.centerIn: parent; visible: dronePage.drones.length === 0; text: "No drones configured"; color: Theme.subtleText }
                        }
                        ButtonRow {
                            WideButton { text: "Add New Drone"; highlighted: true; onClicked: addResDialog.addResolution("") }
                            WideButton { text: "Reset to Default"; onClicked: confirmResetDrones.open() }
                        }
                    }

                    // ---- Past Experiments
                    ColumnLayout {
                        id: pastPage
                        spacing: 12
                        property var list: []
                        property var checked: ({})
                        function refresh() { list = ResultsStore.experiments(); checked = {} }
                        function selectedIds() { return list.filter(e => checked[e.id]).map(e => e.id) }
                        ExperimentList {
                            Layout.fillWidth: true; Layout.fillHeight: true
                            list: pastPage.list; checked: pastPage.checked
                            onToggledItem: (id, on) => { const c = Object.assign({}, pastPage.checked); c[id] = on; pastPage.checked = c }
                        }
                        CheckBox { id: sharksOnly; text: "Export only sharks to CSV" }
                        ButtonRow {
                            WideButton { text: "Select All"; onClicked: { const c = {}; for (const e of pastPage.list) c[e.id] = true; pastPage.checked = c } }
                            WideButton { text: "Export Selected Results"; highlighted: true; enabled: pastPage.selectedIds().length > 0; onClicked: exportDialog.open() }
                            WideButton { text: "Delete Selected Results"; enabled: pastPage.selectedIds().length > 0; onClicked: confirmDeleteExp.open() }
                        }
                        FileDialog {
                            id: exportDialog
                            title: "Export combined CSV"
                            fileMode: FileDialog.SaveFile
                            defaultSuffix: "csv"
                            nameFilters: ["CSV files (*.csv)"]
                            onAccepted: {
                                const e = ResultsStore.exportCombinedCsv(pastPage.selectedIds(), sharksOnly.checked, selectedFile)
                                info.show(e ? "Export Failed" : "Export Complete", e ? e : "Results exported to " + selectedFile.toString().replace(/^file:\/\//, ""))
                            }
                        }
                        MessageDialogEx {
                            id: confirmDeleteExp; title: "Delete Experiments"; buttons: ["Delete", "Cancel"]
                            text: "Delete the selected experiment folders? This cannot be undone."
                            onClicked: (b) => { if (b === "Delete") { for (const id of pastPage.selectedIds()) ResultsStore.deleteExperiment(id); pastPage.refresh(); cloudPage.refresh() } }
                        }
                    }

                    // ---- Confidence Threshold
                    ColumnLayout {
                        spacing: 12
                        Card {
                            Layout.fillWidth: true
                            implicitHeight: confGrid.implicitHeight + 32
                            GridLayout {
                                id: confGrid
                                anchors.fill: parent; anchors.margins: 16
                                columns: 2; columnSpacing: 12; rowSpacing: 10
                                FieldLabel { text: "Confidence Threshold:" }
                                TextField { id: confField; Layout.fillWidth: true; text: AppSettings.confidenceThreshold.toFixed(2); validator: DoubleValidator { bottom: 0; top: 1; decimals: 2; notation: DoubleValidator.StandardNotation } }
                                FieldLabel { text: "Minimum Frames:" }
                                TextField { id: minFramesField; Layout.fillWidth: true; text: AppSettings.minFrames; validator: IntValidator { bottom: 1; top: 10000 } }
                            }
                        }
                        Label { text: "Tracks need an average confidence above the threshold and at least the minimum number of detections to count as a shark."; wrapMode: Text.Wrap; Layout.fillWidth: true; color: Theme.subtleText }
                        Item { Layout.fillHeight: true }
                        ButtonRow {
                            WideButton { text: "Reset to Default"; onClicked: { confField.text = "0.40"; minFramesField.text = "5" } }
                            WideButton { text: "Save"; highlighted: true; onClicked: { AppSettings.confidenceThreshold = parseFloat(confField.text); AppSettings.minFrames = parseInt(minFramesField.text); info.show("Saved", "Confidence settings saved.") } }
                        }
                    }

                    // ---- Detection Labels
                    ColumnLayout {
                        spacing: 12
                        Card {
                            Layout.fillWidth: true; Layout.fillHeight: true
                            ListView {
                                id: labelList
                                anchors.fill: parent; anchors.margins: 1
                                clip: true
                                model: AppSettings.detectionLabels
                                ScrollBar.vertical: ScrollBar {}
                                delegate: Rectangle {
                                    width: labelList.width; height: 40
                                    color: index % 2 ? (Theme.dark ? "#2f2f2f" : "#f8f8f8") : "transparent"
                                    RowLayout {
                                        anchors.fill: parent; anchors.leftMargin: 14; anchors.rightMargin: 6
                                        Label { text: modelData; Layout.fillWidth: true }
                                        ToolButton {
                                            icon.source: "qrc:/images/x-lg.svg"; icon.color: Theme.iconTint; icon.width: 12; icon.height: 12
                                            enabled: AppSettings.detectionLabels.length > 1
                                            ToolTip.visible: hovered; ToolTip.text: "Remove label"
                                            onClicked: { const l = AppSettings.detectionLabels.slice(); l.splice(index, 1); AppSettings.detectionLabels = l }
                                        }
                                    }
                                }
                            }
                        }
                        RowLayout {
                            Layout.fillWidth: true; spacing: 8
                            TextField { id: newLabel; placeholderText: "New label name"; Layout.fillWidth: true; Layout.preferredHeight: 34; onAccepted: addBtn.clicked() }
                            Button {
                                id: addBtn; text: "Add"; highlighted: true; Layout.preferredWidth: 100; Layout.preferredHeight: 34
                                enabled: newLabel.text.trim() !== ""
                                onClicked: { const l = AppSettings.detectionLabels.slice(); if (l.indexOf(newLabel.text.trim()) < 0) l.push(newLabel.text.trim()); AppSettings.detectionLabels = l; newLabel.text = "" }
                            }
                        }
                        ButtonRow {
                            WideButton { text: "Reset to Default"; onClicked: AppSettings.detectionLabels = ["Shark", "Kelp", "Dolphin", "Surfer", "Boat", "Bird", "Duplicate", "Glare", "None", "Other"] }
                        }
                    }

                    // ---- Cloud Features
                    ColumnLayout {
                        id: cloudPage
                        spacing: 12
                        property var list: []
                        property var checked: ({})
                        function refresh() { list = ResultsStore.experiments(); checked = {} }
                        function selectedDirs() { return list.filter(e => checked[e.id]).map(e => e.dir) }
                        Label { text: "Images are downscaled to 1080p before upload."; font.italic: true; color: Theme.subtleText; wrapMode: Text.Wrap; Layout.fillWidth: true }
                        ExperimentList {
                            Layout.fillWidth: true; Layout.fillHeight: true
                            list: cloudPage.list; checked: cloudPage.checked
                            onToggledItem: (id, on) => { const c = Object.assign({}, cloudPage.checked); c[id] = on; cloudPage.checked = c }
                        }
                        CheckBox {
                            text: "Enable automatic Cloud upload when saving"
                            checked: AppSettings.autoUpload
                            onToggled: { if (checked) { checked = false; confirmAuto.open() } else AppSettings.autoUpload = false }
                        }
                        CheckBox { text: "Check for app updates on startup"; checked: !AppSettings.ignoreUpdate; onToggled: AppSettings.ignoreUpdate = !checked }
                        ButtonRow {
                            WideButton { text: "Select All"; onClicked: { const c = {}; for (const e of cloudPage.list) c[e.id] = true; cloudPage.checked = c } }
                            WideButton { text: Uploader.busy ? Uploader.status : "Upload Selected Results to Cloud"; highlighted: true; enabled: !Uploader.busy && cloudPage.selectedDirs().length > 0; onClicked: Uploader.upload(cloudPage.selectedDirs()) }
                        }
                        MessageDialogEx {
                            id: confirmAuto; title: "Enable Automatic Upload"; buttons: ["Enable", "Cancel"]
                            text: "Automatically upload an experiment to the cloud every time you save label changes?"
                            onClicked: (b) => { if (b === "Enable") AppSettings.autoUpload = true }
                        }
                        Connections { target: Uploader; function onUploadFinished(dir, ok, msg) { info.show(ok ? "Upload Complete" : "Upload Error", msg) } }
                    }

                    // ---- Accessibility
                    ColumnLayout {
                        id: accPage
                        spacing: 12
                        property color previewColor: AppSettings.annotationQColor()
                        GridLayout {
                            Layout.fillWidth: true
                            columns: dlg.narrow ? 1 : 2
                            columnSpacing: 16; rowSpacing: 12
                            Card {
                                Layout.preferredWidth: dlg.narrow ? -1 : 320; Layout.fillWidth: dlg.narrow; Layout.alignment: Qt.AlignTop
                                implicitHeight: accGrid.implicitHeight + 32
                                GridLayout {
                                    id: accGrid
                                    anchors.fill: parent; anchors.margins: 16
                                    columns: 2; columnSpacing: 12; rowSpacing: 10
                                    Label { text: "Annotation Color:" }
                                    RowLayout {
                                        ColorSwatch { id: accSwatch; color: accPage.previewColor; onColorPicked: (c) => accPage.previewColor = c }
                                        Label { text: Math.round(accPage.previewColor.r * 255) + ", " + Math.round(accPage.previewColor.g * 255) + ", " + Math.round(accPage.previewColor.b * 255); color: Theme.subtleText }
                                    }
                                    Label { text: "Box Thickness:" }
                                    SpinBox { id: boxT; from: 1; to: 20; value: AppSettings.boxThickness; Layout.fillWidth: true }
                                    Label { text: "Text Thickness:" }
                                    SpinBox { id: textT; from: 1; to: 20; value: AppSettings.textThickness; Layout.fillWidth: true }
                                    Label { text: "Text Scale:" }
                                    TextField { id: textS; text: AppSettings.textScale; Layout.fillWidth: true; validator: DoubleValidator { bottom: 0.1; top: 10; decimals: 2; notation: DoubleValidator.StandardNotation } }
                                }
                            }
                            ColumnLayout {
                                Layout.fillWidth: true; Layout.alignment: Qt.AlignTop
                                spacing: 6
                                Label { text: "Preview"; font.bold: true }
                                Rectangle {
                                    Layout.fillWidth: true; Layout.preferredHeight: Math.min(width * 9 / 16, dlg.narrow ? 200 : 260)
                                    radius: 6
                                    gradient: Gradient { GradientStop { position: 0; color: "#2c5c86" } GradientStop { position: 1; color: "#3b6ea5" } }
                                    Rectangle {
                                        anchors.centerIn: parent; width: parent.width * 0.4; height: parent.height * 0.35
                                        color: "transparent"; border.color: accPage.previewColor; border.width: boxT.value
                                        Label { anchors.bottom: parent.top; text: "ID 1  0.92  8.4 ft"; color: "white"; font.pixelSize: 8 * Math.max(0.1, parseFloat(textS.text) || 2); font.bold: textT.value > 2; background: Rectangle { color: accPage.previewColor } }
                                    }
                                }
                            }
                        }
                        Item { Layout.fillHeight: true }
                        ButtonRow {
                            WideButton { text: "Reset to Default"; onClicked: { accPage.previewColor = Qt.rgba(1, 96 / 255, 31 / 255, 1); boxT.value = 2; textT.value = 2; textS.text = "2.0" } }
                            WideButton {
                                text: "Save"; highlighted: true
                                onClicked: {
                                    const c = accPage.previewColor
                                    AppSettings.annotationColor = Math.round(c.r * 255) + "," + Math.round(c.g * 255) + "," + Math.round(c.b * 255)
                                    AppSettings.boxThickness = boxT.value; AppSettings.textThickness = textT.value; AppSettings.textScale = parseFloat(textS.text) || 2
                                    info.show("Saved", "Accessibility settings saved.")
                                }
                            }
                        }
                    }

                    // ---- Playback Settings
                    ColumnLayout {
                        spacing: 12
                        Card {
                            Layout.fillWidth: true
                            implicitHeight: pbGrid.implicitHeight + 32
                            GridLayout {
                                id: pbGrid
                                anchors.fill: parent; anchors.margins: 16
                                columns: 2; columnSpacing: 12; rowSpacing: 10
                                FieldLabel { text: "Minimum Frames:" }
                                TextField { id: pbMin; Layout.fillWidth: true; text: AppSettings.playbackMinFrames; validator: IntValidator { bottom: 1; top: 10000 } }
                                FieldLabel { text: "Default Speed:" }
                                ComboBox { id: pbSpeed; Layout.fillWidth: true; model: ["0.5x", "1x"]; currentIndex: AppSettings.playbackSpeed >= 1 ? 1 : 0 }
                            }
                        }
                        Label { text: "Clips with fewer frames than the minimum show a single centre frame instead of playing. Review clips are built from sparsely sampled frames, so 1x already plays faster than real time; 0.5x gives reviewers more time per detection."; wrapMode: Text.Wrap; Layout.fillWidth: true; color: Theme.subtleText }
                        Item { Layout.fillHeight: true }
                        ButtonRow {
                            WideButton { text: "Reset to Default"; onClicked: { pbMin.text = "5"; pbSpeed.currentIndex = 0 } }
                            WideButton { text: "Save"; highlighted: true; onClicked: { AppSettings.playbackMinFrames = parseInt(pbMin.text); AppSettings.playbackSpeed = pbSpeed.currentIndex === 1 ? 1.0 : 0.5; info.show("Saved", "Playback settings saved.") } }
                        }
                    }
                }
            }
        }
    }

    NewDroneDialog { id: addResDialog }
    MessageDialogEx {
        id: confirmDeleteDrone; property string drone: ""
        title: "Delete Drone"; text: "Delete " + drone + " and all of its resolutions?"; buttons: ["Delete", "Cancel"]
        onClicked: (b) => { if (b === "Delete") AppSettings.removeDrone(drone) }
    }
    MessageDialogEx {
        id: confirmDeleteRes; property string drone: ""; property var res: null
        title: "Delete Resolution"; buttons: ["Delete", "Cancel"]
        text: res ? "Delete " + res.width + " × " + res.height + " from " + drone + "?" : ""
        onClicked: (b) => { if (b === "Delete" && res) AppSettings.removeResolution(drone, res.width, res.height) }
    }
    MessageDialogEx {
        id: confirmResetDrones
        title: "Reset Drone Settings"; text: "Replace all drones and resolutions with the defaults? Custom drones will be removed."
        buttons: ["Reset", "Cancel"]
        onClicked: (b) => { if (b === "Reset") AppSettings.resetDroneSettings() }
    }
    MessageDialogEx { id: info; function show(t, m) { title = t; text = m; open() } }
}
