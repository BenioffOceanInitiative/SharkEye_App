"""Report-a-problem dialog: collect feedback and POST it as JSON.

The POST runs on a background thread (sharkeye.services.feedback.send_feedback), so
the GUI stays responsive for its up-to-30 s timeout."""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QDialog,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from log_config import get_logger
# The payload and the POST are a Qt-free service; re-exported for existing callers.
from sharkeye.services.feedback import (  # noqa: F401
    FEEDBACK_ENDPOINT,
    FEEDBACK_MAX_CHARS,
    build_feedback_payload,
    get_commit_hash,
    send_feedback,
    submit_feedback_payload,
)
from sharkeye.ui.background import BackgroundTask

logger = get_logger("sharkeye.feedback")


class ReportProblemDialog(QDialog):
    """Modal form for sending feedback to the team."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._sending = False
        self.setWindowTitle("Report a Problem")
        self.setMinimumWidth(480)
        self.resize(520, 520)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        self.feedback_label = QLabel(f"Feedback (750 characters remaining):")
        layout.addWidget(self.feedback_label)
        self.feedback_edit = QPlainTextEdit()
        self.feedback_edit.setPlaceholderText("Describe the problem…")
        self.feedback_edit.textChanged.connect(self._on_feedback_changed)
        layout.addWidget(self.feedback_edit, 1)

        self.share_button = QPushButton("Submit")
        self.share_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.share_button.setEnabled(False)
        self.share_button.clicked.connect(self._share_feedback)
        layout.addWidget(self.share_button)

    def _on_feedback_changed(self) -> None:
        text = self.feedback_edit.toPlainText()
        if len(text) > FEEDBACK_MAX_CHARS:
            cursor = self.feedback_edit.textCursor()
            position = min(cursor.position(), FEEDBACK_MAX_CHARS)
            self.feedback_edit.blockSignals(True)
            self.feedback_edit.setPlainText(text[:FEEDBACK_MAX_CHARS])
            cursor.setPosition(position)
            self.feedback_edit.setTextCursor(cursor)
            self.feedback_edit.blockSignals(False)
            text = text[:FEEDBACK_MAX_CHARS]
        self.feedback_label.setText(f"Feedback ({FEEDBACK_MAX_CHARS - len(text)} characters remaining):")
        self.share_button.setEnabled(bool(text.strip()) and not self._sending)

    def _share_feedback(self) -> None:
        feedback = self.feedback_edit.toPlainText().strip()
        if not feedback:
            QMessageBox.warning(self, "Feedback Required", "Please enter your feedback.")
            return

        # Off the GUI thread; one send at a time.
        self._sending = True
        self.share_button.setEnabled(False)
        self._task = BackgroundTask(lambda: send_feedback(feedback), name="sharkeye-feedback")
        self._task.start(self._on_feedback_sent, self._on_feedback_failed)

    def _on_feedback_failed(self, message: str) -> None:
        self._sending = False
        self._task = None
        self.share_button.setEnabled(bool(self.feedback_edit.toPlainText().strip()))
        logger.error(f"Feedback submission failed: {message}")
        if not self.isVisible():
            return  # the dialog was closed while sending
        QMessageBox.critical(
            self,
            "Send Failed",
            f"Could not share feedback with the team:\n{message}",
        )

    def _on_feedback_sent(self, payload: dict) -> None:
        self._sending = False
        self._task = None
        logger.info(
            "Feedback submitted (commit=%s, docs=%s)",
            payload["commit_hash"],
            payload["help_docs_version"],
        )
        if not self.isVisible():
            return  # the dialog was closed while sending
        QMessageBox.information(
            self,
            "Thank You",
            "Your feedback has been shared with the team.",
        )
        self.accept()
