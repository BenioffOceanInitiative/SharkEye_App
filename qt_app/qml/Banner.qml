import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import SharkEye

// The 60px navy header: left nav button, centred logo, right action buttons.
Rectangle {
    id: banner
    property string page: "home"
    property bool hideHome: false
    signal homeClicked()
    signal historyClicked()
    signal settingsClicked()
    signal helpClicked()
    signal reportClicked()
    property alias historyButton: historyBtn
    property alias homeButton: homeBtn
    property alias settingsButton: settingsBtn
    property alias helpButton: helpBtn
    property alias reportButton: reportBtn

    // Too narrow for the text labels next to the centred logo (iPad portrait, split view):
    // show icon-only buttons with tooltips instead.
    readonly property bool compact: width < 900

    height: Theme.bannerHeight
    color: Theme.brandNavy

    component BannerButton: ToolButton {
        property string iconSource: ""
        icon.source: iconSource
        icon.color: Theme.onBrand
        icon.width: 18
        icon.height: 18
        font.pixelSize: 13
        palette.buttonText: Theme.onBrand
        display: banner.compact ? AbstractButton.IconOnly : AbstractButton.TextBesideIcon
        Layout.preferredWidth: banner.compact ? (Theme.touch ? 44 : 36) : -1
        Layout.preferredHeight: banner.compact && Theme.touch ? 44 : -1
        ToolTip.visible: banner.compact && hovered
        ToolTip.text: text.trim()
        background: Rectangle { color: parent.hovered ? "#2b3648" : "transparent"; radius: 4 }
    }

    RowLayout {
        anchors.fill: parent
        anchors.leftMargin: 12
        anchors.rightMargin: 12

        BannerButton {
            id: historyBtn
            visible: banner.page === "home"
            text: " Review Previous Experiments"
            iconSource: "qrc:/images/clock-history.svg"
            onClicked: banner.historyClicked()
        }
        BannerButton {
            id: homeBtn
            visible: banner.page === "review" && !banner.hideHome
            text: " Home"
            iconSource: "qrc:/images/house-fill.svg"
            onClicked: banner.homeClicked()
        }
        Item { Layout.fillWidth: true }
        Image {
            source: "qrc:/images/logo-white.png"
            fillMode: Image.PreserveAspectFit
            Layout.preferredHeight: 40
            Layout.preferredWidth: implicitWidth * 40 / Math.max(1, implicitHeight)
        }
        Item { Layout.fillWidth: true }
        BannerButton {
            id: settingsBtn
            visible: banner.page === "home"
            text: " Settings"
            iconSource: "qrc:/images/gear-fill.svg"
            onClicked: banner.settingsClicked()
        }
        BannerButton { id: helpBtn; text: " Help"; iconSource: "qrc:/images/question-circle-fill.svg"; onClicked: banner.helpClicked() }
        BannerButton { id: reportBtn; text: " Report a Problem"; iconSource: "qrc:/images/exclamation-circle-fill.svg"; onClicked: banner.reportClicked() }
    }
}
