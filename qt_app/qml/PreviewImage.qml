import QtQuick
import SharkEye

// Shows a QImage property (the worker's downscaled preview) without going through a URL.
ImagePainter {
    fillMode: ImagePainter.PreserveAspectFit
}
