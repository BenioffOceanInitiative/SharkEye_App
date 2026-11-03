import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import SharkEye

// Interactive walkthrough (tutorial.GuidedTour): dims the window, cuts a hole around the
// current target, draws an orange ring and a tooltip bubble. "next" steps advance with the
// Next button; "click" steps advance when the user performs the action on the target.
Item {
    id: tour
    property bool active: false
    property int step: -1
    // Each step: { target: function() -> Item|null, text, mode: "next"|"click"|"wait", enter: function }
    property var steps: []
    property rect targetRect: Qt.rect(0, 0, 0, 0)
    signal finished()
    signal skipped()

    anchors.fill: parent
    visible: active
    z: 100000

    function start() { active = true; goTo(0) }
    function stop(didFinish) { active = false; step = -1; if (didFinish) finished(); else skipped() }
    function goTo(i) {
        if (i >= steps.length) { stop(true); return }
        step = i
        const s = steps[i]
        if (s.enter) s.enter()
        retarget.restart()
    }
    function next() { goTo(step + 1) }
    function back() { if (step > 0) goTo(step - 1) }
    // Called by the app when a "click"/"wait" step's action completed.
    function actionDone(name) {
        if (!active || step < 0) return
        const s = steps[step]
        if ((s.mode === "click" || s.mode === "wait") && s.action === name) next()
    }
    function updateTarget() {
        if (!active || step < 0) return
        const item = steps[step].target ? steps[step].target() : null
        if (!item || !item.visible) { targetRect = Qt.rect(0, 0, 0, 0); return }
        const p = item.mapToItem(tour, 0, 0)
        targetRect = Qt.rect(p.x - 4, p.y - 4, item.width + 8, item.height + 8)
    }
    Timer { id: retarget; interval: 120; repeat: true; running: tour.active; onTriggered: tour.updateTarget() }

    readonly property bool hasTarget: targetRect.width > 0

    // Dim everything except the target hole; the dim parts swallow input.
    component Dim: Rectangle { color: "#99000000"; MouseArea { anchors.fill: parent; hoverEnabled: true; onWheel: (w) => w.accepted = true } }
    Dim { x: 0; y: 0; width: parent.width; height: tour.hasTarget ? tour.targetRect.y : parent.height }
    Dim { x: 0; y: tour.targetRect.y + tour.targetRect.height; width: parent.width; height: Math.max(0, parent.height - y); visible: tour.hasTarget }
    Dim { x: 0; y: tour.targetRect.y; width: tour.targetRect.x; height: tour.targetRect.height; visible: tour.hasTarget }
    Dim { x: tour.targetRect.x + tour.targetRect.width; y: tour.targetRect.y; width: Math.max(0, parent.width - x); height: tour.targetRect.height; visible: tour.hasTarget }

    Rectangle {
        visible: tour.hasTarget
        x: tour.targetRect.x; y: tour.targetRect.y; width: tour.targetRect.width; height: tour.targetRect.height
        color: "transparent"; border.color: "#ff6020"; border.width: 2; radius: 4
        // A "next" step's target must not be clickable (matches the PyQt input guard).
        MouseArea { anchors.fill: parent; enabled: tour.step >= 0 && tour.steps[tour.step].mode === "next" }
    }

    // Tooltip bubble below the target (above when there's no room), centred on it.
    Rectangle {
        id: bubble
        readonly property bool below: tour.targetRect.y + tour.targetRect.height + height + 16 < tour.height
        width: Math.min(420, tour.width - 32)
        height: bubbleCol.implicitHeight + 24
        x: tour.hasTarget ? Math.max(8, Math.min(tour.width - width - 8, tour.targetRect.x + tour.targetRect.width / 2 - width / 2)) : (tour.width - width) / 2
        y: tour.hasTarget ? (below ? tour.targetRect.y + tour.targetRect.height + 12 : tour.targetRect.y - height - 12) : (tour.height - height) / 2
        radius: 8
        color: Theme.surface
        border.color: "#ff6020"
        border.width: 2
        ColumnLayout {
            id: bubbleCol
            anchors { fill: parent; margins: 12 }
            spacing: 10
            Label { text: tour.step >= 0 ? tour.steps[tour.step].text : ""; wrapMode: Text.Wrap; Layout.fillWidth: true; color: Theme.text }
            RowLayout {
                Label { text: tour.step >= 0 ? (tour.step + 1) + " / " + tour.steps.length : ""; color: Theme.subtleText }
                Item { Layout.fillWidth: true }
                Button { text: "Skip tutorial"; flat: true; onClicked: tour.stop(false) }
                Button { text: "Back"; visible: tour.step > 0 && tour.steps[tour.step].mode === "next"; onClicked: tour.back() }
                Button { text: tour.step === tour.steps.length - 1 ? "Done" : "Next"; highlighted: true; visible: tour.step >= 0 && tour.steps[tour.step].mode === "next"; onClicked: tour.next() }
            }
        }
    }
}
