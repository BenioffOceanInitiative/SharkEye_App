import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import SharkEye

// Manual length: trace the shark on the full-resolution best frame (frames/<...>.jpg) as a
// multi-segment line. Tap/click empty space to append a point (consecutive points connect),
// drag a point to move it, tap a point to select it (× or Delete removes it), drag empty space
// to pan. Pixel length is the summed segment length in SOURCE pixels; feet use the
// drone/altitude from the CSV row.
Item {
    id: editor
    property string imagePath: ""
    property string drone: ""
    property double altitude: 40
    signal saved(double px, double ft)
    signal cancelled()

    property var points: []          // ordered polyline vertices, source-pixel coords
    property var undoStack: []       // snapshots of `points` before each edit
    property int selected: -1        // index of the selected point, -1 = none
    property int dragIndex: -1       // index of the point being dragged, -1 = none
    property double zoom: 1

    readonly property real hitRadius: Theme.touch ? 28 : 22   // screen px, independent of zoom
    readonly property real tapSlop: 8                          // press->release movement that still counts as a tap

    function open(path, droneName, altitudeM) {
        imagePath = path; drone = droneName; altitude = altitudeM
        points = []; undoStack = []; selected = -1; dragIndex = -1; zoom = 1
        flick.contentX = 0; flick.contentY = 0
        forceActiveFocus()
    }
    function fitZoom() { return Math.min(flick.width / Math.max(1, img.sourceSize.width), flick.height / Math.max(1, img.sourceSize.height)) }
    function pixelLength() {
        let total = 0
        for (let i = 1; i < points.length; ++i)
            total += Math.hypot(points[i].x - points[i - 1].x, points[i].y - points[i - 1].y)
        return total
    }
    function feetLength() {
        const w = img.sourceSize.width, h = img.sourceSize.height
        const fov = AppSettings.fovRadians(drone, w, h)
        if (fov <= 0 || w === 0) return -1
        const ar = w / h
        const longSide = (2 * ar * altitude * Math.tan(fov / 2)) / Math.sqrt(1 + ar * ar)
        return pixelLength() * (longSide / w) * 3.28084
    }
    function lengthText() {
        const ft = feetLength()
        return pixelLength().toFixed(1) + " px" + (ft >= 0 ? "  =  " + ft.toFixed(2) + " ft" : "")
    }

    // --- coordinate mapping (view = the overlay over the Flickable) -----------------------------
    function toView(p) {
        return Qt.point(img.x + p.x * img.s - flick.contentX, img.y + p.y * img.s - flick.contentY)
    }
    function toImage(vx, vy) {
        const s = Math.max(1e-6, img.s)
        return Qt.point((vx + flick.contentX - img.x) / s, (vy + flick.contentY - img.y) / s)
    }
    function clampToImage(p) {
        return Qt.point(Math.max(0, Math.min(img.sourceSize.width, p.x)), Math.max(0, Math.min(img.sourceSize.height, p.y)))
    }
    function insideImage(p) { return p.x >= 0 && p.y >= 0 && p.x <= img.sourceSize.width && p.y <= img.sourceSize.height }
    function hitTest(vx, vy) {
        let best = -1, bestD = hitRadius
        for (let i = 0; i < points.length; ++i) {
            const v = toView(points[i])
            const d = Math.hypot(v.x - vx, v.y - vy)
            if (d <= bestD) { best = i; bestD = d }
        }
        return best
    }

    // --- edits (each pushes an undo snapshot) ----------------------------------------------------
    function snapshot() { undoStack = undoStack.concat([points.slice()]) }
    function addPoint(p) { snapshot(); points = points.concat([p]); selected = -1 }
    function deletePoint(i) {
        if (i < 0 || i >= points.length) return
        snapshot()
        const copy = points.slice(); copy.splice(i, 1); points = copy   // neighbours join directly
        selected = -1
    }
    function clearPoints() { if (points.length) { snapshot(); points = []; selected = -1 } }
    function undo() {
        if (!undoStack.length) return
        points = undoStack[undoStack.length - 1]
        undoStack = undoStack.slice(0, -1)
        selected = -1; dragIndex = -1
    }
    function setZoom(z) { zoom = Math.max(1, Math.min(8, z)) }

    Keys.onPressed: (ev) => {
        if ((ev.key === Qt.Key_Delete || ev.key === Qt.Key_Backspace) && selected >= 0) { deletePoint(selected); ev.accepted = true }
        else if (ev.key === Qt.Key_Escape) { selected = -1; ev.accepted = true }
        // Swallow the Review page's playback/row keys so J/K can't switch tracks mid-edit.
        else if ([Qt.Key_Space, Qt.Key_Left, Qt.Key_Right, Qt.Key_J, Qt.Key_K].includes(ev.key)) ev.accepted = true
    }
    Shortcut { sequences: [StandardKey.Undo]; enabled: editor.visible; onActivated: editor.undo() }

    Rectangle { anchors.fill: parent; color: "black" }

    ColumnLayout {
        anchors.fill: parent
        spacing: 6
        Item {
            id: view
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true

            Flickable {
                id: flick
                anchors.fill: parent
                interactive: false            // panning is driven by `input` so taps/point drags win
                contentWidth: canvas.width
                contentHeight: canvas.height
                Item {
                    id: canvas
                    width: Math.max(flick.width, img.sourceSize.width * editor.fitZoom() * editor.zoom)
                    height: Math.max(flick.height, img.sourceSize.height * editor.fitZoom() * editor.zoom)
                    Image {
                        id: img
                        anchors.centerIn: parent
                        width: sourceSize.width * editor.fitZoom() * editor.zoom
                        height: sourceSize.height * editor.fitZoom() * editor.zoom
                        source: editor.imagePath !== "" ? "file://" + editor.imagePath : ""
                        asynchronous: true
                        smooth: true
                        readonly property real s: width / Math.max(1, sourceSize.width)   // display px per source px
                    }
                }
                PinchHandler {
                    target: null
                    onScaleChanged: (d) => editor.setZoom(editor.zoom * d)
                }
                WheelHandler {
                    acceptedModifiers: Qt.ControlModifier
                    onWheel: (ev) => editor.setZoom(editor.zoom * (ev.angleDelta.y > 0 ? 1.1 : 0.9))
                }
            }

            // Polyline + handles, drawn in view coords so handle size is constant at any zoom.
            Canvas {
                id: overlay
                anchors.fill: parent
                onPaint: {
                    const ctx = getContext("2d")
                    ctx.clearRect(0, 0, width, height)
                    const pts = editor.points
                    if (!pts.length) return
                    const color = AppSettings.annotationQColor()
                    const vs = pts.map(p => editor.toView(p))
                    ctx.strokeStyle = color; ctx.lineWidth = 3
                    ctx.beginPath(); ctx.moveTo(vs[0].x, vs[0].y)
                    for (let i = 1; i < vs.length; ++i) ctx.lineTo(vs[i].x, vs[i].y)
                    ctx.stroke()
                    for (let i = 0; i < vs.length; ++i) {
                        const sel = i === editor.selected || i === editor.dragIndex
                        ctx.beginPath(); ctx.arc(vs[i].x, vs[i].y, sel ? 9 : 7, 0, 2 * Math.PI)
                        ctx.fillStyle = sel ? "white" : color; ctx.fill()
                        ctx.lineWidth = 2; ctx.strokeStyle = sel ? color : "white"; ctx.stroke()
                    }
                }
                Connections {
                    target: editor
                    function onPointsChanged() { overlay.requestPaint() }
                    function onSelectedChanged() { overlay.requestPaint() }
                    function onDragIndexChanged() { overlay.requestPaint() }
                    function onZoomChanged() { overlay.requestPaint() }
                }
                Connections {
                    target: flick
                    function onContentXChanged() { overlay.requestPaint() }
                    function onContentYChanged() { overlay.requestPaint() }
                    function onWidthChanged() { overlay.requestPaint() }
                    function onHeightChanged() { overlay.requestPaint() }
                }
                Connections { target: img; function onStatusChanged() { overlay.requestPaint() } }
            }

            // Single-pointer input: tap empty = add, tap point = select, right-click point = delete,
            // drag point = move, drag empty = pan. Two-finger pinch goes to the PinchHandler.
            MouseArea {
                id: input
                anchors.fill: parent
                acceptedButtons: Qt.LeftButton | Qt.RightButton
                property point pressPos
                property point startContent
                property int hit: -1
                property bool moved: false
                onPressed: (m) => {
                    editor.forceActiveFocus()
                    pressPos = Qt.point(m.x, m.y)
                    startContent = Qt.point(flick.contentX, flick.contentY)
                    hit = editor.hitTest(m.x, m.y)
                    moved = false
                }
                onPositionChanged: (m) => {
                    if (!(m.buttons & Qt.LeftButton)) return
                    if (!moved && Math.hypot(m.x - pressPos.x, m.y - pressPos.y) < editor.tapSlop) return
                    if (!moved) {
                        moved = true
                        if (hit >= 0) { editor.snapshot(); editor.dragIndex = hit; editor.selected = -1 }
                    }
                    if (hit >= 0) {
                        const copy = editor.points.slice()
                        copy[hit] = editor.clampToImage(editor.toImage(m.x, m.y))
                        editor.points = copy
                        loupe.at = Qt.point(m.x, m.y)
                    } else {
                        flick.contentX = Math.max(0, Math.min(flick.contentWidth - flick.width, startContent.x - (m.x - pressPos.x)))
                        flick.contentY = Math.max(0, Math.min(flick.contentHeight - flick.height, startContent.y - (m.y - pressPos.y)))
                    }
                }
                onReleased: (m) => {
                    editor.dragIndex = -1
                    if (moved) return
                    if (m.button === Qt.RightButton) { if (hit >= 0) editor.deletePoint(hit); return }
                    if (hit >= 0) { editor.selected = editor.selected === hit ? -1 : hit; return }
                    const p = editor.toImage(m.x, m.y)
                    if (img.status === Image.Ready && editor.insideImage(p)) editor.addPoint(p)
                    else editor.selected = -1
                }
                onCanceled: editor.dragIndex = -1
            }

            // × delete button beside the selected point.
            RoundButton {
                id: deleteButton
                visible: editor.selected >= 0 && editor.selected < editor.points.length
                readonly property point v: visible ? editor.toView(editor.points[editor.selected]) : Qt.point(0, 0)
                x: v.x + 12; y: v.y - height - 12
                width: Theme.touch ? 40 : 30; height: width
                text: "×"
                font.pixelSize: 18
                onClicked: editor.deletePoint(editor.selected)
                ToolTip.visible: hovered
                ToolTip.text: "Delete point"
            }

            // Length HUD next to the dragged (or last) point.
            Label {
                id: hud
                readonly property int idx: editor.dragIndex >= 0 ? editor.dragIndex : editor.points.length - 1
                visible: editor.points.length >= 2 && !loupe.visible
                readonly property point v: idx >= 0 && idx < editor.points.length ? editor.toView(editor.points[idx]) : Qt.point(0, 0)
                x: Math.max(4, Math.min(view.width - width - 4, v.x + 14))
                y: Math.max(4, Math.min(view.height - height - 4, v.y + 14))
                text: editor.lengthText()
                color: "white"; padding: 6
                background: Rectangle { color: "#b0000000"; radius: 4 }
            }

            // Magnifier while dragging a point, offset above the finger/cursor.
            Rectangle {
                id: loupe
                property point at: Qt.point(0, 0)
                readonly property real size: 130
                readonly property real magnify: 3
                visible: editor.dragIndex >= 0
                width: size; height: size; radius: size / 2
                x: Math.max(0, Math.min(view.width - width, at.x - width / 2))
                y: at.y - height - 40 >= 0 ? at.y - height - 40 : at.y + 40
                color: "black"; border.color: "white"; border.width: 2
                clip: true
                ShaderEffectSource {
                    anchors.fill: parent; anchors.margins: 2
                    sourceItem: img
                    live: true
                    readonly property point c: editor.dragIndex >= 0 && editor.dragIndex < editor.points.length
                                              ? Qt.point(editor.points[editor.dragIndex].x * img.s, editor.points[editor.dragIndex].y * img.s)
                                              : Qt.point(0, 0)
                    readonly property real span: loupe.size / loupe.magnify
                    sourceRect: Qt.rect(c.x - span / 2, c.y - span / 2, span, span)
                }
                Rectangle { anchors.centerIn: parent; width: 1; height: parent.height * 0.4; color: "red" }
                Rectangle { anchors.centerIn: parent; height: 1; width: parent.width * 0.4; color: "red" }
            }
        }
        RowLayout {
            Layout.fillWidth: true
            Layout.margins: 6
            Label {
                color: "white"
                Layout.fillWidth: true
                wrapMode: Text.WordWrap
                text: editor.points.length < 2
                    ? (Theme.touch ? "Tap along the shark from nose to tail to add points. Drag a point to adjust it; tap it to delete."
                                   : "Click along the shark from nose to tail to add points. Drag a point to adjust it; click it to delete.")
                    : editor.lengthText() + (editor.feetLength() >= 0 ? "" : "  (no FOV for this drone/resolution: feet unavailable)")
            }
            Button { text: "Zoom −"; onClicked: editor.setZoom(editor.zoom / 1.25) }
            Button { text: "Zoom +"; onClicked: editor.setZoom(editor.zoom * 1.25) }
            Button { text: "Undo"; enabled: editor.undoStack.length > 0; onClicked: editor.undo() }
            Button { text: "Clear"; enabled: editor.points.length > 0; onClicked: editor.clearPoints() }
            Button { text: "Cancel"; onClicked: editor.cancelled() }
            Button { text: "Save Length"; highlighted: true; enabled: editor.points.length >= 2; onClicked: editor.saved(editor.pixelLength(), editor.feetLength()) }
        }
    }
}
