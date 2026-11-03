import QtQuick
import QtQuick.Controls
import SharkEye

// Review clip player: frames come pre-decoded from ClipPlayer (C++), painted by
// ImagePainter, with the box/confidence overlay in the same item — no per-frame reload.
Item {
    id: player
    property alias clip: clipPlayer
    property string maskImage: ""
    property bool showMask: false
    readonly property int count: clipPlayer.count
    readonly property int index: clipPlayer.index
    property alias playing: clipPlayer.playing
    property alias speed: clipPlayer.speed
    property bool showBoxes: AppSettings.reviewShowBoxes
    property bool showConfidence: AppSettings.reviewShowConfidence
    property color boxColor: AppSettings.annotationQColor()
    property int boxThickness: AppSettings.boxThickness

    function setClip(clipDir, fallback, mask) {
        showMask = false
        maskImage = mask || ""
        clipPlayer.load(clipDir || "", fallback || "")
    }
    function step(d) { clipPlayer.step(d) }
    function togglePlay() { clipPlayer.togglePlay() }

    ClipPlayer { id: clipPlayer; speed: AppSettings.playbackSpeed }
    Connections {
        target: AppSettings
        function onChanged() {
            player.boxColor = AppSettings.annotationQColor(); player.boxThickness = AppSettings.boxThickness
            player.showBoxes = AppSettings.reviewShowBoxes; player.showConfidence = AppSettings.reviewShowConfidence
        }
    }

    Rectangle { anchors.fill: parent; color: "black" }

    ImagePainter {
        id: painter
        anchors.fill: parent
        visible: !player.showMask
        image: clipPlayer.image
    }
    Image {
        anchors.fill: parent
        visible: player.showMask && player.maskImage !== ""
        fillMode: Image.PreserveAspectFit
        asynchronous: true
        source: player.showMask && player.maskImage !== "" ? "file://" + player.maskImage : ""
    }

    Rectangle {
        id: box
        visible: !player.showMask && player.showBoxes && clipPlayer.hasBox
        x: painter.paintedRect.x + (clipPlayer.boxX - clipPlayer.boxW / 2) * painter.paintedRect.width
        y: painter.paintedRect.y + (clipPlayer.boxY - clipPlayer.boxH / 2) * painter.paintedRect.height
        width: clipPlayer.boxW * painter.paintedRect.width
        height: clipPlayer.boxH * painter.paintedRect.height
        color: "transparent"
        border.color: player.boxColor
        border.width: player.boxThickness
        Label {
            visible: player.showConfidence
            anchors.bottom: parent.top
            anchors.left: parent.left
            padding: 2
            color: "white"
            font.pixelSize: 13
            background: Rectangle { color: player.boxColor }
            text: clipPlayer.confidence.toFixed(2) + (clipPlayer.lengthFt > 0 ? "  " + clipPlayer.lengthFt.toFixed(1) + " ft" : "")
        }
    }

    Label {
        anchors.centerIn: parent
        visible: clipPlayer.count === 0
        text: clipPlayer.error !== "" ? clipPlayer.error : "No clip for this track"
        color: "white"
    }
}
