"""Review: the track list grouped by video (2026-12-24).

One top-level row per video (name shown once, with its shark count and how many are
unreviewed) and that video's sharks nested beneath it (ID, time, confidence, length,
label, delete). Videos start expanded. Selecting a video row selects its first shark,
so the player always shows a track; ``track_changed`` fires only for shark rows.
"""
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QAbstractItemView, QHeaderView, QTreeWidget, QTreeWidgetItem

import review_status as rs

# Columns. The first holds the video name on a video row (spanning the row) and the
# shark's ID on a shark row.
COL_ID, COL_TIME, COL_CONF, COL_LENGTH, COL_LABEL, COL_DELETE = range(6)
HEADERS = ["Video / ID", "Time", "Confidence", "Length", "Label", ""]

# Data roles on column 0.
KEY_ROLE = Qt.ItemDataRole.UserRole            # shark: (experiment, video_path, csv_name, track_id)
STATUS_ROLE = Qt.ItemDataRole.UserRole + 1     # shark: saved review_status
INFO_ROLE = Qt.ItemDataRole.UserRole + 2       # shark: dict (see add_track); video: video path
KIND_ROLE = Qt.ItemDataRole.UserRole + 3       # "video" | "track"

KIND_VIDEO = "video"
KIND_TRACK = "track"

LABEL_COLUMN_WIDTH = 160


def video_summary(video_name, sharks, unreviewed):
    """The text of a video row: 'clip.mp4 · 3 sharks · 1 unreviewed'."""
    noun = "shark" if sharks == 1 else "sharks"
    text = f"{video_name}  ·  {sharks} {noun}"
    text += f"  ·  {unreviewed} unreviewed" if unreviewed else "  ·  all reviewed"
    return text


class ReviewTrackTree(QTreeWidget):
    """The Review screen's track list: sharks grouped under their video."""

    # The selected shark row (a QTreeWidgetItem) changed; None when nothing is selected.
    track_changed = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setColumnCount(len(HEADERS))
        self.setHeaderLabels(HEADERS)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setUniformRowHeights(False)
        self.setAllColumnsShowFocus(True)
        self.setRootIsDecorated(True)
        self.setExpandsOnDoubleClick(True)
        self.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.setIndentation(16)
        self._redirecting = False
        self._key = None  # the key being handled, so Up past a video row keeps going up
        self.currentItemChanged.connect(self._on_current_item_changed)

    # --- building -----------------------------------------------------------------

    def clear_tracks(self):
        self.clear()

    def add_video(self, video_path, video_name):
        item = QTreeWidgetItem(self)
        item.setData(0, KIND_ROLE, KIND_VIDEO)
        item.setData(0, INFO_ROLE, video_path)
        item.setData(0, Qt.ItemDataRole.UserRole + 4, video_name)
        item.setFlags(Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled)
        item.setFirstColumnSpanned(True)
        font = item.font(0)
        font.setBold(True)
        item.setFont(0, font)
        item.setToolTip(0, video_path or video_name)
        item.setText(0, video_name)
        return item

    def add_track(self, video_item, values, info):
        """Append a shark row under ``video_item``.

        ``values`` = (id, time, confidence text, length text); ``info`` = dict with
        experiment, video_path, video_basename, csv_name, track_id, review_status,
        confidence (float). Label and delete widgets are set by the page."""
        item = QTreeWidgetItem(video_item)
        item.setData(0, KIND_ROLE, KIND_TRACK)
        item.setData(0, KEY_ROLE, (info["experiment"], info["video_path"], info["csv_name"],
                                   info["track_id"]))
        item.setData(0, STATUS_ROLE, info["review_status"])
        item.setData(0, INFO_ROLE, dict(info))
        item.setFlags(Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled)
        for col, value in zip((COL_ID, COL_TIME, COL_CONF, COL_LENGTH), values):
            item.setText(col, value)
            item.setTextAlignment(col, Qt.AlignmentFlag.AlignCenter)
        return item

    def size_columns(self):
        """ID, Time, Confidence and Length share the spare width evenly (a video row
        spans the whole row, so the first column need not be wide); Label is fixed and
        the delete column hugs its button."""
        header = self.header()
        header.setStretchLastSection(False)
        header.setMinimumSectionSize(40)
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignCenter)
        for col in (COL_ID, COL_TIME, COL_CONF, COL_LENGTH):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(COL_LABEL, QHeaderView.ResizeMode.Fixed)
        self.setColumnWidth(COL_LABEL, LABEL_COLUMN_WIDTH)
        header.setSectionResizeMode(COL_DELETE, QHeaderView.ResizeMode.ResizeToContents)

    # --- reading ------------------------------------------------------------------

    @staticmethod
    def is_video(item):
        return item is not None and item.data(0, KIND_ROLE) == KIND_VIDEO

    @staticmethod
    def is_track(item):
        return item is not None and item.data(0, KIND_ROLE) == KIND_TRACK

    def video_items(self):
        return [self.topLevelItem(i) for i in range(self.topLevelItemCount())]

    def track_items(self):
        """Every shark row, in display order (video by video)."""
        out = []
        for video in self.video_items():
            out.extend(video.child(j) for j in range(video.childCount()))
        return out

    def track_count(self):
        return sum(v.childCount() for v in self.video_items())

    def track_index(self, item):
        """Position of a shark row in display order, or -1."""
        for i, track in enumerate(self.track_items()):
            if track is item:
                return i
        return -1

    def current_track(self):
        item = self.currentItem()
        return item if self.is_track(item) else None

    @staticmethod
    def track_key(item):
        experiment, video_name, csv_name, track_id = item.data(0, KEY_ROLE)
        return (experiment, video_name, csv_name, int(track_id))

    @staticmethod
    def track_info(item):
        return item.data(0, INFO_ROLE) or {}

    def track_for_widget(self, widget, column):
        """The shark row whose cell widget in ``column`` is ``widget``, or None."""
        for track in self.track_items():
            if self.itemWidget(track, column) is widget:
                return track
        return None

    # --- selecting ----------------------------------------------------------------

    def select_track(self, item, notify=True, expand=True):
        """Make ``item`` (a shark row) the current, selected row; expand its video."""
        if not self.is_track(item):
            return
        parent = item.parent()
        if expand and parent is not None and not parent.isExpanded():
            parent.setExpanded(True)
        if not notify:
            self.blockSignals(True)
        try:
            self.setCurrentItem(item, 0)
        finally:
            if not notify:
                self.blockSignals(False)
        self.scrollToItem(item)

    def select_first_track(self, notify=True):
        """Select the first shark of the first expanded video (a video the reviewer
        collapsed stays collapsed); if every video is collapsed, the very first shark."""
        tracks = self.track_items()
        if not tracks:
            return None
        shown = [t for t in tracks if t.parent() is None or t.parent().isExpanded()]
        first = shown[0] if shown else tracks[0]
        self.select_track(first, notify=notify, expand=False)
        return first

    def keyPressEvent(self, event):
        self._key = event.key()
        try:
            super().keyPressEvent(event)
        finally:
            self._key = None

    def _on_current_item_changed(self, current, previous):
        if self._redirecting:
            return
        if self.is_track(current):
            self.track_changed.emit(current)
            return
        if not self.is_video(current) or current.childCount() == 0 or not current.isExpanded():
            # A collapsed video row: keep showing the last shark.
            return
        target = current.child(0)
        # Up arrow from a video's first shark lands on the video row: go on to the
        # shark above it, or selecting the row would put the user straight back.
        if self._key == Qt.Key.Key_Up and previous is not None and previous is current.child(0):
            tracks = self.track_items()
            i = self.track_index(previous)
            if i > 0:
                target = tracks[i - 1]
        self._redirecting = True
        try:
            parent = target.parent()
            if parent is not None and not parent.isExpanded():
                parent.setExpanded(True)
            self.setCurrentItem(target, 0)
        finally:
            self._redirecting = False
        self.scrollToItem(target)
        self.track_changed.emit(target)

    # --- updating -----------------------------------------------------------------

    def refresh_video_summary(self, video_item, pending_keys=()):
        """Re-count a video row's sharks and unreviewed sharks."""
        if video_item is None:
            return
        sharks = video_item.childCount()
        unreviewed = 0
        for j in range(sharks):
            track = video_item.child(j)
            status = rs.normalize_review_status(track.data(0, STATUS_ROLE))
            if status == rs.STATUS_UNREVIEWED and self.track_key(track) not in pending_keys:
                unreviewed += 1
        name = video_item.data(0, Qt.ItemDataRole.UserRole + 4) or ""
        video_item.setText(0, video_summary(name, sharks, unreviewed))

    def remove_track(self, item):
        """Remove a shark row (and its video row when it was the last). Returns the
        shark row to select next (the one above, else the one below), or None."""
        tracks = self.track_items()
        i = self.track_index(item)
        neighbour = None
        if i > 0:
            neighbour = tracks[i - 1]
        elif i + 1 < len(tracks):
            neighbour = tracks[i + 1]
        parent = item.parent()
        self._redirecting = True
        try:
            if parent is not None:
                parent.removeChild(item)
                if parent.childCount() == 0:
                    self.takeTopLevelItem(self.indexOfTopLevelItem(parent))
        finally:
            self._redirecting = False
        return neighbour
