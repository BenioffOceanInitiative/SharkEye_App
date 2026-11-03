import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs
import SharkEye

// Video selection + run parameters (MainWindow.setup_home_page).
Item {
    id: home
    signal runFinished(string experimentId)
    signal tutorialAction(string name)
    property bool tutorialMode: false
    property alias selectButton: selectBtn
    property alias droneCombo: droneCombo
    property alias altitudeField: altitudeField
    property alias locationField: locationField
    property alias processButton: processButton
    property alias progressDialog: progressDialog
    function setupTutorialRun() {
        const i = AppSettings.droneNames.indexOf("Air 2S")   // combo model = droneNames + "Add New Drone…"
        if (i >= 0) droneCombo.currentIndex = i
        altitudeField.text = "40"
        locationField.text = "Goleta"
    }

    readonly property string addDroneText: "➕ Add New Drone…"
    property var videoStatus: ({})   // path -> "" | "running" | "done" | "failed"

    function refreshDrones() {
        const names = AppSettings.droneNames.slice()
        names.push(addDroneText)
        const last = AppSettings.lastDroneType
        droneCombo.model = names
        const i = names.indexOf(last)
        droneCombo.currentIndex = i >= 0 ? i : 0
    }

    function addVideos(urls) {
        for (const u of urls) {
            const p = u.toString().replace(/^file:\/\//, "")
            let dup = false
            for (let i = 0; i < videoModel.count; ++i) if (videoModel.get(i).path === p) dup = true
            if (!dup) videoModel.append({ path: p, name: p.split("/").pop() })
        }
    }

    function startProcessing() {
        if (ProcessingController.running) { cancelDialog.open(); return }
        const location = locationField.text.trim()
        const altitudeText = altitudeField.text.trim()
        if (location === "") { failDialog.show("Please enter the flight location for the selected videos"); return }
        if (altitudeText === "") { failDialog.show("Please enter the flight altitude for the selected videos"); return }
        const drone = droneCombo.currentText
        if (drone === addDroneText || drone === "") { failDialog.show("Please select a drone model for the selected videos"); return }
        if (!Engine.ready) { pendingStart = true; return }

        const paths = []
        for (let i = 0; i < videoModel.count; ++i) paths.push(videoModel.get(i).path)
        const probes = ProcessingController.probeVideos(paths)
        const bad = probes.filter(p => !p.ok).map(p => p.path.split("/").pop())
        if (bad.length) { videoErrorDialog.text = "Could not open video(s):\n" + bad.join("\n"); videoErrorDialog.open(); return }

        const fovByPath = {}
        const mismatches = []
        const valid = AppSettings.droneResolutions(drone).map(r => r.width + "×" + r.height).join(", ")
        for (const p of probes) {
            const fov = AppSettings.fovRadians(drone, p.width, p.height)
            if (fov < 0) mismatches.push(p.path.split("/").pop() + ": " + p.width + "×" + p.height)
            else fovByPath[p.path] = fov
        }
        if (mismatches.length) {
            mismatchDialog.text = "The following video(s) do not match a resolution configured for " + drone + ":\n\n"
                + mismatches.join("\n") + "\n\nValid resolutions: " + valid
            mismatchDialog.open()
            return
        }

        AppSettings.lastFlightLocation = location
        AppSettings.lastDroneType = drone
        videoStatus = {}
        const ok = ProcessingController.start(paths, drone, parseFloat(altitudeText), location, fovByPath,
                                              AppSettings.confidenceThreshold, AppSettings.minFrames, true)
        if (ok) { progressDialog.open(); home.tutorialAction("process") }
    }

    property bool pendingStart: false
    Connections {
        target: Engine
        function onLoaded() { if (home.pendingStart) { home.pendingStart = false; home.startProcessing() } }
    }
    Connections {
        target: ProcessingController
        function onVideoStarted(index, path) { const s = home.videoStatus; s[path] = "running"; home.videoStatus = s }
        function onVideoFinished(index, path, tracks) { const s = home.videoStatus; s[path] = "done"; home.videoStatus = s }
        function onVideoFailed(index, path, error) { const s = home.videoStatus; s[path] = "failed"; home.videoStatus = s }
        function onFinished(dir, sharks, elapsed) {
            progressDialog.close()
            completeDialog.text = "Processing completed!\n\nSharks detected: " + sharks + "\nTime taken: " + elapsed
            completeDialog.experimentId = ProcessingController.experimentId
            if (home.autorun || home.tutorialMode) home.runFinished(completeDialog.experimentId); else completeDialog.open()
        }
        function onCancelled() { progressDialog.close(); home.videoStatus = {} }
    }

    readonly property bool autorun: typeof autorunVideo !== "undefined" && autorunVideo !== ""
    Component.onCompleted: {
        refreshDrones()
        if (autorun) { addVideos(["file://" + autorunVideo]); if (locationField.text.trim() === "") locationField.text = "autorun"; startProcessing() }
    }
    Connections { target: AppSettings; function onChanged() { if (!droneCombo.popup.visible) home.refreshDrones() } }

    ListModel { id: videoModel }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 24
        spacing: 8

        Button {
            id: selectBtn
            Layout.fillWidth: true
            text: "Select Video(s)"
            enabled: !ProcessingController.running
            onClicked: {
                if (home.tutorialMode) {
                    const sample = Engine.sampleVideoPath()
                    if (sample === "") { failDialog.show("Could not find example_footage.mp4 under sample_data/."); return }
                    videoModel.clear(); home.addVideos(["file://" + sample]); home.tutorialAction("selectVideos")
                } else fileDialog.open()
            }
        }
        Button {
            text: "Remove All Videos"
            Layout.fillWidth: true
            visible: videoModel.count > 0
            enabled: !ProcessingController.running
            onClicked: videoModel.clear()
        }

        Frame {
            Layout.fillWidth: true
            Layout.preferredHeight: Math.min(250, Math.max(190, videoModel.count * 34 + 24))
            background: Rectangle { color: Theme.surface; border.color: Theme.border; radius: 6 }
            ListView {
                id: videoList
                anchors.fill: parent
                clip: true
                model: videoModel
                ScrollBar.vertical: ScrollBar {}
                delegate: RowLayout {
                    width: videoList.width
                    height: 34
                    Label {
                        Layout.fillWidth: true
                        elide: Text.ElideMiddle
                        text: (home.videoStatus[model.path] === "running" ? "🔎 " :
                               home.videoStatus[model.path] === "done" ? "✅ " :
                               home.videoStatus[model.path] === "failed" ? "❌ " : "") + model.name
                    }
                    ToolButton {
                        icon.source: "qrc:/images/x-lg.svg"
                        icon.color: Theme.iconTint
                        icon.width: 14; icon.height: 14
                        enabled: !ProcessingController.running
                        onClicked: videoModel.remove(index)
                    }
                }
                Label {
                    anchors.centerIn: parent
                    visible: videoModel.count === 0
                    text: "No videos selected"
                    color: Theme.subtleText
                }
            }
        }

        GridLayout {
            columns: 2
            columnSpacing: 12
            rowSpacing: 10
            Layout.fillWidth: true

            Label { text: "Select Drone Model:" }
            ComboBox {
                id: droneCombo
                Layout.fillWidth: true
                enabled: !ProcessingController.running
                onActivated: (i) => { if (currentText === home.addDroneText) newDrone.open() }
            }
            Label { text: "Enter Drone Altitude (m):" }
            TextField {
                id: altitudeField
                Layout.fillWidth: true
                text: "40"
                enabled: !ProcessingController.running
                validator: DoubleValidator { bottom: 0; top: 999; decimals: 2; notation: DoubleValidator.StandardNotation }
            }
            Label { text: "Enter Flight Location:" }
            TextField {
                id: locationField
                Layout.fillWidth: true
                text: AppSettings.lastFlightLocation
                enabled: !ProcessingController.running
            }
        }

        Button {
            id: processButton
            text: ProcessingController.running ? "Cancel Processing"
                : (Engine.loading || (home.pendingStart && !Engine.ready)) ? "Loading model…"
                : "Process Videos"
            enabled: videoModel.count > 0 && !home.pendingStart
            highlighted: true
            Layout.fillWidth: true
            onClicked: home.startProcessing()
        }

        Label {
            visible: Engine.error !== ""
            text: Engine.modelsPresent ? "Model load failed: " + Engine.error
                : "Model files not found in " + Engine.modelsDir + "\nRun flutter_migration/export_models.py or set SHARKEYE_MODELS_DIR."
            color: Theme.danger
            wrapMode: Text.Wrap
            Layout.fillWidth: true
        }

        Item { Layout.fillHeight: true }
    }

    FileDialog {
        id: fileDialog
        title: "Select Video Files"
        fileMode: FileDialog.OpenFiles
        nameFilters: ["Video files (*.mp4 *.avi *.mov *.MP4 *.MOV)"]
        onAccepted: home.addVideos(selectedFiles)
    }

    MessageDialogEx { id: failDialog; title: "Failed to Start Processing"; function show(msg) { text = msg; open() } }
    MessageDialogEx { id: videoErrorDialog; title: "Video Error" }
    MessageDialogEx { id: mismatchDialog; title: "Resolution Mismatch" }
    MessageDialogEx {
        id: cancelDialog
        title: "Cancel Processing"
        text: "Are you sure you want to cancel?"
        buttons: ["Yes", "No"]
        onClicked: (b) => { if (b === "Yes") ProcessingController.cancel() }
    }
    MessageDialogEx {
        id: completeDialog
        property string experimentId: ""
        title: "Processing Complete"
        onClicked: home.runFinished(experimentId)
    }
    ProcessingDialog { id: progressDialog; onCancelRequested: cancelDialog.open() }
    NewDroneDialog { id: newDrone; onClosed: home.refreshDrones() }
}
