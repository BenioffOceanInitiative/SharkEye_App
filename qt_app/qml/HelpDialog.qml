import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import SharkEye

// Help: a condensed version of docs/USER_GUIDE_VISUAL.md plus the tutorial replay.
Dialog {
    id: dlg
    title: "SharkEye Help"
    modal: true; anchors.centerIn: parent
    width: Math.min(760, parent ? parent.width - 60 : 760)
    height: Math.min(600, parent ? parent.height - 60 : 600)
    standardButtons: Dialog.Close
    contentItem: ColumnLayout {
        ScrollView {
            Layout.fillWidth: true; Layout.fillHeight: true
            TextArea {
                readOnly: true
                wrapMode: TextEdit.Wrap
                textFormat: TextEdit.MarkdownText
                background: null
                text: "# Using SharkEye\n\n" +
                      "**1. Select videos.** On the Home screen click *Select Video(s)* and pick one or more drone clips (.mp4, .mov, .avi).\n\n" +
                      "**2. Set the flight.** Choose the drone model, enter the altitude in metres and the flight location. The video resolution must match one configured for the drone (Settings → Drone Settings).\n\n" +
                      "**3. Process.** Click *Process Videos*. A preview window shows inference progress; you can cancel at any time (the run is discarded).\n\n" +
                      "**4. Confirm detections.** When processing finishes the Review screen opens. Each row is one tracked object. Play the clip, toggle the SAM mask, correct the label, or measure a manual length with *Edit Frame* (" + (Theme.touch ? "tap" : "click") + " along the shark from nose to tail to add connected points; drag a point to adjust it). Click *Confirm Detections* to save.\n\n" +
                      "**5. Review past experiments.** From Home click *Review Previous Experiments*. *Edit Tracks* enables label changes and deletion; *Save Changes* writes them to the experiment's CSV. Enable automatic cloud upload in Settings → Cloud Features.\n\n" +
                      (Theme.touch ? "" : "**Keyboard:** Space play/pause · ←/→ step a frame · J/K previous/next track.\n\n") +
                      "Results live in `" + ResultsStore.resultsDir + "`."
            }
        }
        Button { text: "Replay tutorial"; onClicked: { dlg.close(); dlg.replayTutorial() } }
    }
    signal replayTutorial()
}
