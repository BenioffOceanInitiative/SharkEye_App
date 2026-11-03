import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import SharkEye

// Review screen: confirm a fresh run's detections, or browse/edit past experiments.
Item {
    id: review
    property bool confirming: false
    property bool editing: false
    property string experimentId: ""
    property var pendingChanges: ({})     // key "csvPath|trackId" -> {csvPath, trackId, label} | "Delete"
    property var pendingDeletes: []
    readonly property bool hasUnsavedChanges: Object.keys(pendingChanges).length > 0 || pendingDeletes.length > 0
    readonly property int trackCount: trackModel.count
    property int currentRow: -1
    signal confirmed()
    signal tutorialAction(string name)
    property alias framePlayer: player
    property alias maskButton: maskBtn
    property alias editFrameButton: editFrameBtn
    property alias gearButton: gearBtn
    property alias confirmButton: confirmBtn
    property alias headerVideo: hVideo
    property alias headerTime: hTime
    property alias headerConfidence: hConf
    property alias headerLength: hLen
    property alias headerLabel: hLabel

    ListModel { id: trackModel }

    function reset() {
        pendingChanges = {}; pendingDeletes = []; editing = false; confirming = false
        trackModel.clear(); currentRow = -1; experimentId = ""
        player.setClip("", "", "")
        editorStack.currentIndex = 0
    }
    function loadHistory() {
        editing = false
        const list = ResultsStore.experiments()
        experimentCombo.model = list.map(e => e.display)
        experimentCombo.ids = list.map(e => e.id)
        if (list.length) { experimentCombo.currentIndex = 0; loadExperiment(list[0].id) }
        else { trackModel.clear(); experimentId = ""; player.setClip("", "", "") }
    }
    function loadExperiment(id) {
        experimentId = id
        pendingChanges = {}; pendingDeletes = []
        trackModel.clear()
        const rows = ResultsStore.tracks(id)
        for (const r of rows) trackModel.append(r)
        currentRow = -1
        if (trackModel.count) selectRow(0)
        else player.setClip("", "", "")
    }
    function refreshCombo() {
        const list = ResultsStore.experiments()
        experimentCombo.model = list.map(e => e.display)
        experimentCombo.ids = list.map(e => e.id)
        experimentCombo.currentIndex = experimentCombo.ids.indexOf(experimentId)
    }
    function selectRow(i) {
        if (i < 0 || i >= trackModel.count) return
        currentRow = i
        const t = trackModel.get(i)
        player.setClip(t.clipDir, t.framePath, t.maskPath)
        if (player.count > 1) player.playing = true
        editorStack.currentIndex = 0
    }
    function queueLabel(i, label) {
        const t = trackModel.get(i)
        trackModel.setProperty(i, "label", label)
        const c = Object.assign({}, pendingChanges)
        c[t.csvPath + "|" + t.trackId] = { csvPath: t.csvPath, trackId: t.trackId, label: label }
        pendingChanges = c
    }
    function queueDelete(i) {
        const t = trackModel.get(i)
        const c = Object.assign({}, pendingChanges)
        delete c[t.csvPath + "|" + t.trackId]
        pendingChanges = c
        pendingDeletes = pendingDeletes.concat([{ csvPath: t.csvPath, trackId: t.trackId }])
        trackModel.remove(i)
        if (trackModel.count) selectRow(Math.min(i, trackModel.count - 1)); else player.setClip("", "", "")
    }
    // _save_historical_label_changes
    function saveChanges(then) {
        let errors = [], applied = 0
        for (const k in pendingChanges) {
            const c = pendingChanges[k]
            const e = ResultsStore.setLabel(c.csvPath, c.trackId, c.label)
            if (e) errors.push(e); else ++applied
        }
        for (const d of pendingDeletes) {
            const e = ResultsStore.deleteTrack(experimentId, d.csvPath, d.trackId)
            if (e) errors.push(e); else ++applied
        }
        const changedLabels = Object.keys(pendingChanges).length > 0
        pendingChanges = {}; pendingDeletes = []; editing = false
        if (errors.length && applied) resultDialog.show("Partial Save", "Some changes could not be saved:\n" + errors.join("\n"))
        else if (errors.length) resultDialog.show("Save Failed", errors.join("\n"))
        else resultDialog.show("Changes Saved", "Your changes were saved.")
        if (changedLabels && AppSettings.autoUpload) Uploader.upload([ResultsStore.resultsDir + "/" + experimentId])
        if (then) then()
    }

    Connections {
        target: Uploader
        function onAllFinished(ok, fail) {
            if (ok + fail === 0) return
            resultDialog.show(fail ? "Upload Error" : "Upload Complete", fail ? fail + " upload(s) failed, " + ok + " succeeded." : ok + " experiment(s) uploaded.")
        }
    }

    Keys.onPressed: (ev) => {
        if (ev.key === Qt.Key_Space) { player.togglePlay(); ev.accepted = true }
        else if (ev.key === Qt.Key_Left) { player.playing = false; player.step(-1); ev.accepted = true }
        else if (ev.key === Qt.Key_Right) { player.playing = false; player.step(1); ev.accepted = true }
        else if (ev.key === Qt.Key_J) { selectRow(currentRow - 1); ev.accepted = true }
        else if (ev.key === Qt.Key_K) { selectRow(currentRow + 1); ev.accepted = true }
    }
    focus: true
    onVisibleChanged: if (visible) forceActiveFocus()

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 16
        spacing: 10

        // Experiment chooser (history mode only)
        RowLayout {
            visible: !review.confirming
            Layout.fillWidth: true
            ComboBox {
                id: experimentCombo
                property var ids: []
                Layout.fillWidth: true
                onActivated: (i) => {
                    if (review.hasUnsavedChanges) { review.pendingChanges = {}; review.pendingDeletes = [] }
                    review.loadExperiment(ids[i])
                }
            }
            ToolButton {
                icon.source: "qrc:/images/pencil-fill.svg"; icon.color: Theme.iconTint
                enabled: review.experimentId !== ""
                onClicked: { noteDialog.experimentId = review.experimentId; noteDialog.note = ResultsStore.note(review.experimentId); noteDialog.open() }
            }
        }

        // Frame area: player or in-place line editor
        StackLayout {
            id: editorStack
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumHeight: 405
            currentIndex: 0
            Item {
                FramePlayer { id: player; anchors.fill: parent }
                // mask <-> box switch (bottom-right)
                Button {
                    id: maskBtn
                    anchors.right: parent.right; anchors.bottom: parent.bottom; anchors.margins: 10
                    visible: player.count > 0
                    icon.source: player.showMask ? "qrc:/images/MdiSharkFin.svg" : "qrc:/images/MdiSharkFinOutline.svg"
                    icon.color: "white"
                    text: player.showMask ? " Mask" : " Boxes"
                    palette.buttonText: "white"
                    background: Rectangle { color: "#80000000"; radius: 4 }
                    onClicked: {
                        if (!player.showMask && player.maskImage === "") { resultDialog.show("Error", "No mask drawn for this track"); return }
                        player.showMask = !player.showMask
                        review.tutorialAction(player.showMask ? "maskOn" : "maskOff")
                    }
                }
                // Edit Frame (bottom-left)
                Button {
                    id: editFrameBtn
                    anchors.left: parent.left; anchors.bottom: parent.bottom; anchors.margins: 10
                    visible: review.currentRow >= 0
                    icon.source: "qrc:/images/draw-line.svg"; icon.color: "white"
                    text: " Edit Frame"
                    palette.buttonText: "white"
                    background: Rectangle { color: "#80000000"; radius: 4 }
                    onClicked: {
                        const t = trackModel.get(review.currentRow)
                        player.playing = false
                        lineEditor.open(t.framePath, t.drone, t.altitude)
                        editorStack.currentIndex = 1
                    }
                }
                Label {
                    anchors.top: parent.top; anchors.horizontalCenter: parent.horizontalCenter; anchors.margins: 10
                    visible: review.currentRow >= 0 && trackModel.get(review.currentRow).lowConfidence
                    text: "⚠️ Low confidence in this detection. Please review before saving!"
                    color: "white"; padding: 6
                    background: Rectangle { color: "#b0b03a00"; radius: 4 }
                }
            }
            FrameLineEditor {
                id: lineEditor
                onCancelled: { editorStack.currentIndex = 0; review.forceActiveFocus() }
                onSaved: (px, ft) => {
                    const t = trackModel.get(review.currentRow)
                    const e = ResultsStore.setManualLength(t.csvPath, t.trackId, px, ft)
                    if (e) resultDialog.show("Save Failed", e)
                    else {
                        if (ft > 0) trackModel.setProperty(review.currentRow, "lengthFt", ft)
                        resultDialog.show(ft > 0 ? "Length Saved" : "Pixel Length Saved (no feet)",
                                          ft > 0 ? "Manual length " + ft.toFixed(2) + " ft saved." : "Pixel length " + px.toFixed(1) + " px saved (no FOV configured for feet).")
                    }
                    editorStack.currentIndex = 0
                    review.forceActiveFocus()
                }
            }
        }

        // Playback row
        RowLayout {
            Layout.fillWidth: true
            spacing: 8
            Button {
                icon.source: player.playing ? "qrc:/images/pause-button-svg.svg" : "qrc:/images/play-button-svg.svg"
                icon.color: Theme.iconTint
                enabled: player.count > 1
                onClicked: player.togglePlay()
            }
            Label { text: "Speed:" }
            Button {
                text: player.speed + "x"
                onClicked: { player.speed = player.speed === 0.5 ? 1.0 : 0.5; AppSettings.playbackSpeed = player.speed }
            }
            Slider {
                Layout.fillWidth: true
                from: 0; to: Math.max(0, player.count - 1); stepSize: 1
                value: player.index
                enabled: player.count > 1
                onMoved: { player.playing = false; player.index = Math.round(value) }
            }
            Label { text: player.count > 0 ? (player.index + 1) + " / " + player.count : "0 / 0"; Layout.preferredWidth: 70; horizontalAlignment: Text.AlignRight }
            ToolButton { id: gearBtn; icon.source: "qrc:/images/gear-fill.svg"; icon.color: Theme.iconTint; onClicked: overlaySettings.open() }
        }

        // Track table
        Frame {
            id: trackFrame
            Layout.fillWidth: true
            Layout.preferredHeight: 170
            // Fixed implicit width so the proportional columns below can't feed back into
            // the frame's size (they're computed from its width).
            implicitWidth: 0
            padding: 0
            background: Rectangle { color: Theme.surface; border.color: Theme.border; radius: 6 }
            ColumnLayout {
                anchors.fill: parent
                spacing: 0
                RowLayout {
                    Layout.fillWidth: true; Layout.margins: 6; spacing: 6
                    Label { id: hVideo; Layout.preferredWidth: trackList.colW(0.30); text: "Video"; font.bold: true }
                    Label { id: hTime; Layout.preferredWidth: trackList.colW(0.12); text: "Time"; font.bold: true }
                    Label { id: hConf; Layout.preferredWidth: trackList.colW(0.14); text: "Confidence"; font.bold: true }
                    Label { id: hLen; Layout.preferredWidth: trackList.colW(0.12); text: "Length"; font.bold: true }
                    Label { id: hLabel; Layout.preferredWidth: trackList.colW(0.32); text: "Label"; font.bold: true }
                    Item { Layout.preferredWidth: 40 }
                }
                ListView {
                    id: trackList
                    // Video, Time, Confidence, Length, Label share what's left after margins,
                    // the trash column (40) and RowLayout spacing (5 gaps x 6).
                    readonly property real colSpace: Math.max(0, trackFrame.width - 12 - 40 - 30)
                    function colW(f) { return colSpace * f }
                    Layout.fillWidth: true; Layout.fillHeight: true
                    clip: true
                    model: trackModel
                    currentIndex: review.currentRow
                    ScrollBar.vertical: ScrollBar {}
                    delegate: Rectangle {
                        width: Math.min(trackList.width, trackFrame.width)
                        height: 34
                        color: index === review.currentRow ? (Theme.dark ? "#3a4a66" : "#dbe7ff") : "transparent"
                        TapHandler { onTapped: review.selectRow(index) }
                        RowLayout {
                            anchors.fill: parent; anchors.leftMargin: 6; anchors.rightMargin: 6; spacing: 6
                            Label { text: model.video; Layout.preferredWidth: trackList.colW(0.30); elide: Text.ElideMiddle }
                            Label { text: model.timeText; Layout.preferredWidth: trackList.colW(0.12) }
                            Label { text: model.confidence.toFixed(2); Layout.preferredWidth: trackList.colW(0.14); color: model.lowConfidence ? Theme.danger : Theme.text }
                            Label { text: model.lengthFt.toFixed(1) + "ft"; Layout.preferredWidth: trackList.colW(0.12) }
                            ComboBox {
                                Layout.preferredWidth: trackList.colW(0.32)
                                model: AppSettings.detectionLabels
                                enabled: review.editing || review.confirming
                                currentIndex: Math.max(0, AppSettings.detectionLabels.indexOf(modelData === undefined ? "" : trackModel.get(index).label))
                                onActivated: (i) => review.queueLabel(index, currentText)
                            }
                            ToolButton {
                                Layout.preferredWidth: 40
                                icon.source: "qrc:/images/trash-fill.svg"; icon.color: Theme.danger
                                enabled: review.editing
                                onClicked: { deleteDialog.row = index; deleteDialog.open() }
                            }
                        }
                    }
                    Label { anchors.centerIn: parent; visible: trackModel.count === 0; text: "No detections"; color: Theme.subtleText }
                }
            }
        }

        // Action buttons
        // Full-width, equal buttons like the PyQt6 and Flutter apps.
        RowLayout {
            Layout.fillWidth: true
            spacing: 8
            Button {
                id: confirmBtn
                Layout.fillWidth: true; Layout.preferredHeight: Theme.touch ? 44 : 34
                visible: review.confirming
                text: "Confirm Detections"
                highlighted: true
                onClicked: confirmDialog.open()
            }
            Button {
                visible: !review.confirming
                Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.preferredHeight: Theme.touch ? 44 : 34
                text: review.editing ? "Cancel Changes" : "Edit Tracks"
                enabled: trackModel.count > 0 || review.editing
                onClicked: {
                    if (review.editing) { review.loadExperiment(review.experimentId); review.editing = false }
                    else review.editing = true
                }
            }
            Button {
                visible: !review.confirming
                Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.preferredHeight: Theme.touch ? 44 : 34
                text: "Save Changes"
                highlighted: true
                enabled: review.editing && trackModel.count >= 0 && review.hasUnsavedChanges
                onClicked: saveDialog.open()
            }
        }
    }

    NoteDialog { id: noteDialog; onNoteSaved: review.refreshCombo() }
    MessageDialogEx { id: resultDialog; function show(t, m) { title = t; text = m; open() } }
    MessageDialogEx {
        id: confirmDialog; title: "Confirm Detections"; text: "Save changes to experiment results?"; buttons: ["Yes", "No"]
        onClicked: (b) => { if (b === "Yes") { review.saveChanges(null); review.confirmed(); review.refreshCombo(); review.tutorialAction("confirm") } }
    }
    MessageDialogEx {
        id: saveDialog; title: "Save Changes"; text: "Save changes to experiment results?"; buttons: ["Yes", "No"]
        onClicked: (b) => { if (b === "Yes") { review.saveChanges(null); review.refreshCombo() } }
    }
    MessageDialogEx {
        id: deleteDialog; property int row: -1
        title: "Delete Track"; text: "Delete this track? It will be removed when you save."; buttons: ["Delete", "Cancel"]
        onClicked: (b) => { if (b === "Delete") review.queueDelete(row) }
    }
    Dialog {
        id: overlaySettings
        title: "Overlay Settings"
        modal: true; anchors.centerIn: parent; standardButtons: Dialog.Close
        width: 360
        contentItem: ColumnLayout {
            spacing: 8
            CheckBox { text: "Show bounding boxes"; checked: AppSettings.reviewShowBoxes; onToggled: AppSettings.reviewShowBoxes = checked }
            CheckBox { text: "Show confidence value on the box"; checked: AppSettings.reviewShowConfidence; onToggled: AppSettings.reviewShowConfidence = checked }
            RowLayout {
                Label { text: "Bounding box color:" }
                ColorSwatch { color: AppSettings.annotationQColor(); onColorPicked: (c) => AppSettings.annotationColor = Math.round(c.r * 255) + "," + Math.round(c.g * 255) + "," + Math.round(c.b * 255) }
            }
        }
    }
}
