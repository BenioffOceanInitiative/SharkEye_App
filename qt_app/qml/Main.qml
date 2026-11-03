import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import SharkEye

ApplicationWindow {
    id: root
    title: "SharkEye"
    width: 1280
    height: 820
    minimumWidth: Theme.touch ? 0 : 900
    minimumHeight: 640
    visible: true
    color: Theme.window

    // "home" | "review"
    property string page: "home"
    // Review opens either to confirm a fresh run (confirming=true) or to browse history.
    property bool confirming: false
    property string selectedExperiment: ""

    function goHome() {
        if (review.hasUnsavedChanges) { unsavedDialog.open(); return }
        review.reset()
        page = "home"
        tour.actionDone("home")
    }

    function openHistory() {
        confirming = false
        selectedExperiment = ""
        page = "review"
        review.loadHistory()
    }

    function openConfirm(experimentId) {
        confirming = true
        selectedExperiment = experimentId
        page = "review"
        review.loadExperiment(experimentId)
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        Banner {
            id: banner
            Layout.fillWidth: true
            page: root.page
            hideHome: root.confirming && review.trackCount > 0
            onHomeClicked: root.goHome()
            onHistoryClicked: root.openHistory()
            onSettingsClicked: settings.open()
            onHelpClicked: helpDialog.open()
            onReportClicked: reportDialog.open()
        }

        StackLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            currentIndex: root.page === "home" ? 0 : 1

            HomePage {
                id: home
                onRunFinished: (experimentId) => root.openConfirm(experimentId)
            }
            ReviewPage {
                id: review
                confirming: root.confirming
                onConfirmed: root.confirming = false
            }
        }
    }

    SettingsDialog { id: settings; onClosed: home.refreshDrones() }

    // ---- Guided tour (mirrors tutorial.GuidedTour's step order)
    function startTour() {
        home.tutorialMode = true
        root.page = "home"
        tour.steps = [
            { target: () => banner.historyButton, mode: "next", text: "Revisit saved experiments and review past detection results using this button." },
            { target: () => banner.settingsButton, mode: "next", text: "Open Settings to configure drones, detection settings, cloud features, and other options." },
            { target: () => banner.helpButton, mode: "next", text: "The help menu provides an in-depth walkthrough of SharkEye features." },
            { target: () => banner.reportButton, mode: "next", text: "Report a problem or send feedback to the SharkEye team." },
            { target: () => home.selectButton, mode: "click", action: "selectVideos", text: "Click Select Video(s) to select videos for processing. We'll load an example video for this tutorial." },
            { target: () => home.droneCombo, mode: "next", enter: () => home.setupTutorialRun(), text: "Confirm the drone model. We've selected Air 2S for this tutorial." },
            { target: () => home.altitudeField, mode: "next", text: "Confirm altitude (40 m) and flight location (Goleta)." },
            { target: () => home.processButton, mode: "click", action: "process", text: "Press Process Videos to run detection on the sample video." },
            { target: () => home.progressDialog.statusLabel, mode: "wait", action: "runFinished", enter: () => home.progressDialog.cancelEnabled = false, text: "Processing logs show live status, progress, and elapsed time while inference runs." },
            { target: () => review.framePlayer, mode: "next", enter: () => home.progressDialog.cancelEnabled = true, text: "This is the review screen. Here you can inspect and refine the detection results before saving your experiment." },
            { target: () => review.maskButton, mode: "click", action: "maskOn", text: "Click the mask toggle to preview the segmentation mask on this frame." },
            { target: () => review.editFrameButton, mode: "next", text: "This button opens an editor allowing you to manually trace the shark with connected points; their total length is used for length estimation." },
            { target: () => review.maskButton, mode: "click", action: "maskOff", text: "Click the mask toggle again to turn the overlay off and continue." },
            { target: () => review.gearButton, mode: "next", text: "This menu allows you to configure the overlay settings, such as whether to show or hide bounding boxes or confidence values, and the box color and thickness." },
            { target: () => review.headerVideo, mode: "next", text: "Video: the source file for the detection." },
            { target: () => review.headerTime, mode: "next", text: "Time: the timestamp in the video the detection was recorded." },
            { target: () => review.headerConfidence, mode: "next", text: "Confidence: the model's confidence in the detection." },
            { target: () => review.headerLength, mode: "next", text: "Length: estimated shark length." },
            { target: () => review.headerLabel, mode: "next", text: "Label: the type of object the model detected. You can correct the object type before confirming if needed." },
            { target: () => review.confirmButton, mode: "click", action: "confirm", text: "When you're satisfied with the labels, press Confirm Detections to finish." },
            { target: () => banner.homeButton, mode: "click", action: "home", text: "Press Home to return to the main screen and start your own experiments." }
        ]
        tour.start()
    }
    GuidedTour {
        id: tour
        parent: Overlay.overlay
        onFinished: { home.tutorialMode = false; AppSettings.tutorialSeen = true }
        onSkipped: { home.tutorialMode = false; AppSettings.tutorialSeen = true; home.progressDialog.cancelEnabled = true }
    }
    Connections { target: home; function onTutorialAction(n) { tour.actionDone(n) } function onRunFinished(id) { tour.actionDone("runFinished") } }
    Connections { target: review; function onTutorialAction(n) { tour.actionDone(n) } }
    HelpDialog { id: helpDialog; onReplayTutorial: root.startTour() }
    ReportProblemDialog { id: reportDialog }

    MessageDialogEx {
        id: unsavedDialog
        title: "Unsaved Label Changes"
        text: "You have unsaved label changes. Save them before returning home?"
        buttons: ["Save and Return", "Return Without Saving", "Cancel"]
        onClicked: (b) => {
            if (b === "Save and Return") { review.saveChanges(function() { review.reset(); root.page = "home" }) }
            else if (b === "Return Without Saving") { review.reset(); root.page = "home" }
        }
    }

    Component.onCompleted: {
        if (typeof startPage !== "undefined" && startPage === "review") openHistory()
        else if (typeof startPage !== "undefined" && startPage.startsWith("settings")) { settings.open(); settings.showPage(parseInt(startPage.substring(8)) || 0) }
        else if (typeof startPage !== "undefined" && startPage.startsWith("tour")) { startTour(); const n = parseInt(startPage.substring(4)); if (n > 0) tour.goTo(n) }
        else if (!AppSettings.tutorialSeen && !(typeof autorunVideo !== "undefined" && autorunVideo !== "")) welcome.open()
    }
    WelcomeDialog { id: welcome; onStartTour: root.startTour() }
}
