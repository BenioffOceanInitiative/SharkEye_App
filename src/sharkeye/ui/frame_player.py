"""FramePlayer: the Review screen's frame / video / GIF player."""
import os

import cv2
from PyQt6.QtWidgets import (QLabel, QSizePolicy)
from PyQt6.QtCore import Qt, pyqtSignal, QTimer, QSize, QRect
from PyQt6.QtGui import (QImage, QPixmap, QColor, QMovie,
                         QPainter, QPen)

from sharkeye.settings import AppSettings



class FramePlayer(QLabel):
    resized = pyqtSignal()
    # (current index, total frames) — drives the review scrubber and frame counter.
    frame_changed = pyqtSignal(int, int)
    # "frames" | "movie" | "static" | "empty" — tells the review controls which of the
    # three playback backends is live so they can enable/disable themselves.
    playback_mode_changed = pyqtSignal(str)

    # Clips are written at 10 fps by encode_track_clips(), so one frame per 100 ms is 1x.
    BASE_INTERVAL_MS = 100

    def __init__(self, settings_obj=None, parent=None):
        super().__init__(parent)
        self.settings_obj = AppSettings.wrap(settings_obj)
        self._movie = None
        self.setScaledContents(False)
        # Fill the parent stack like ZoomableFrameView; image fits inside via KeepAspectRatio.
        # Do not inherit QLabel's pixmap/movie sizeHint — native drone frames are huge and
        # would force the window wider than the screen once frame_stack is height-capped.
        self.setMinimumSize(0, 0)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.frames = []
        self.current_frame = 0
        self._speed = 1.0
        self.timer = QTimer()
        self.timer.timeout.connect(self.next_frame)
        self.timer.setInterval(self.BASE_INTERVAL_MS)
        self._static_pixmap = None

        # Bounding-box overlay, drawn at paint time rather than baked into the frames, so
        # it can be toggled on/off and recolored live. self._boxes[i] is the box for
        # self.frames[i] as (x_center, y_center, w, h) in native frame pixels, or None.
        self._boxes = []
        self._show_boxes = True
        self._show_confidence = True
        self._box_color = QColor(255, 96, 31)
        self._longest_index = None  # index of the frame the length was measured on
        # A clip shorter than playback_min_frames is shown as a single static center frame
        # (see set_video). self._static_box is that frame's box so the overlay still draws
        # on the still; self._static_frame_index is which clip frame is on screen, used to
        # pick the matching box once set_overlay_boxes supplies them (which happens *after*
        # set_video has already rendered the static image).
        self._static_box = None
        self._static_frame_index = None

        # Segmentation mask overlay. The mask corresponds to one existing clip frame (the
        # length-source frame), so it's painted in place on that frame rather than
        # swapping the player into a static image — the scrubber and media controls stay
        # live. self._mask_frame is a full-res BGR array; self._mask_index is its frame.
        self._mask_frame = None
        self._mask_index = None
        self._show_mask = False

    # --- playback control -------------------------------------------------
    # Two backends sit behind these: a QTimer stepping self.frames (MP4 clips, the
    # current format) and a QMovie (legacy .gif clips). Both must honour every call.

    def set_speed(self, multiplier):
        """Set playback rate as a multiple of the clip's native 10 fps."""
        multiplier = float(multiplier) or 1.0
        self._speed = multiplier
        self.timer.setInterval(max(1, int(round(self.BASE_INTERVAL_MS / multiplier))))
        if self._movie:
            self._movie.setSpeed(int(round(multiplier * 100)))

    def is_playing(self):
        if self._movie:
            return self._movie.state() == QMovie.MovieState.Running
        return self.timer.isActive()

    def play(self):
        if self._movie:
            self._movie.setPaused(False)
        elif self.frames:
            self.timer.start()

    def pause(self):
        if self._movie:
            self._movie.setPaused(True)
        else:
            self.timer.stop()

    def toggle_play_pause(self):
        self.pause() if self.is_playing() else self.play()

    def seek(self, index):
        """Jump to a frame without changing play/pause state (frame-list mode only)."""
        if not self.frames:
            return
        self.current_frame = max(0, min(int(index), len(self.frames) - 1))
        self.show_frame(self.current_frame)

    # --- bounding-box overlay --------------------------------------------
    # Boxes are drawn on top of the frame in paintEvent (frame-sequence mode only), not
    # baked into the pixels, so visibility and color are live. Callers supply a list
    # parallel to self.frames via set_overlay_boxes().

    def set_overlay_boxes(self, boxes, longest_index=None):
        """Provide per-frame boxes (parallel to self.frames) for the paint-time overlay.

        Each entry is (x_center, y_center, w, h) in native frame pixels, or None for a
        frame with no box. Pass [] to clear the overlay."""
        self._boxes = list(boxes) if boxes else []
        self._longest_index = longest_index
        # If a short clip is being shown as a static still (set_video ran before these
        # boxes arrived), grab the box for the on-screen frame so paintEvent can draw it.
        if self._static_pixmap is not None and self._static_frame_index is not None:
            idx = self._static_frame_index
            self._static_box = self._boxes[idx] if 0 <= idx < len(self._boxes) else None
        self.update()

    def has_boxes(self):
        return any(b is not None for b in self._boxes)

    def set_boxes_visible(self, visible):
        self._show_boxes = bool(visible)
        self.update()

    def boxes_visible(self):
        return self._show_boxes

    def set_confidence_visible(self, visible):
        """Show/hide the per-frame confidence value next to the box."""
        self._show_confidence = bool(visible)
        self.update()

    def set_box_color(self, color):
        if color is not None:
            self._box_color = QColor(color)
            self.update()

    def set_mask(self, mask_bgr, index):
        """Register the segmentation mask overlay (a full-res BGR frame) and the clip
        frame index it belongs to. Pass mask_bgr=None to clear."""
        self._mask_frame = mask_bgr
        self._mask_index = index

    def has_mask(self):
        return self._mask_frame is not None and self._mask_index is not None

    def mask_visible(self):
        return self._show_mask

    def set_mask_visible(self, visible):
        """Toggle the mask overlay. When enabling, pause and seek to the mask's frame so
        it's actually on screen; the scrubber/media controls remain usable throughout."""
        self._show_mask = bool(visible)
        if self._show_mask and self._mask_index is not None and self.frames:
            self.pause()
            self.seek(self._mask_index)
        self.update()

    def _paint_box_overlay(self, painter, dx, dy, dw, dh, frame_w, frame_h, box=None):
        """Draw a box (and optionally its confidence), mapping native pixel coords into the
        displayed (KeepAspectRatio-scaled, centered) rect. Matches content_rect()'s
        geometry. With box=None, draws the current frame's box from self._boxes (frame-
        sequence mode); pass an explicit box to draw over a static still."""
        if not self._show_boxes or frame_w <= 0 or frame_h <= 0:
            return
        if box is None:
            if not self._boxes or not (0 <= self.current_frame < len(self._boxes)):
                return
            box = self._boxes[self.current_frame]
        if box is None:
            return
        cx, cy, bw, bh = box[0], box[1], box[2], box[3]
        conf = box[4] if len(box) > 4 else None
        sx = dw / frame_w
        sy = dh / frame_h
        rx = dx + (cx - bw / 2) * sx
        ry = dy + (cy - bh / 2) * sy
        painter.save()
        pen = QPen(self._box_color)
        pen.setWidth(max(2, round(min(dw, dh) / 250)))
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(int(rx), int(ry), int(bw * sx), int(bh * sy))
        if self._show_confidence and conf is not None:
            font = painter.font()
            font.setPointSize(max(9, round(min(dw, dh) / 45)))
            painter.setFont(font)
            painter.drawText(int(rx), max(int(ry) - 5, 14), f"{conf:.2f}")
        painter.restore()

    def current_frame_pixmap(self):
        """Return the currently displayed clip frame as a full-resolution QPixmap.

        Frame-list ("frames") mode only — the frames are the native-resolution clip
        frames, so a line drawn on one measures at the original scale. Returns None when
        no such frame is available (empty player, movie/static backend).
        """
        if not self.frames or not (0 <= self.current_frame < len(self.frames)):
            return None
        frame = self.frames[self.current_frame]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        # .copy() detaches the QImage from the transient numpy buffer before it's freed.
        return QPixmap.fromImage(qimg.copy())

    def sizeHint(self):
        # Prefer filling the stack, not growing the window to native clip resolution.
        return QSize(640, 360)

    def minimumSizeHint(self):
        return QSize(0, 0)

    def _clear_height_constraints(self):
        """Ensure the player can expand to the full stack (no leftover fixed height)."""
        self.setMinimumHeight(0)
        self.setMaximumHeight(16777215)

    def _detach_movie(self):
        if self._movie:
            on_frame = getattr(self, "_on_movie_frame", None)
            if on_frame is not None:
                try:
                    self._movie.frameChanged.disconnect(on_frame)
                except TypeError:
                    pass
            self._movie.stop()
            self._movie = None
        # Avoid QLabel::setMovie sizeHint = native frame size.
        self.setMovie(None)

    def set_frames(self, frames):
        self._clear_height_constraints()
        self.frames = frames
        self.current_frame = 0
        if frames:
            self.show_frame(0)
            self.set_speed(self._speed)  # re-apply the interval for the new clip
            self.timer.start()
            self.playback_mode_changed.emit("frames")
        else:
            self.clear()
            self.timer.stop()
            self.playback_mode_changed.emit("empty")
        self.resized.emit()

    def show_frame(self, index):
        if 0 <= index < len(self.frames):
            self.current_frame = index
            # Painting fits KeepAspectRatio to the current widget size (like ZoomableFrameView).
            self.update()
            self.frame_changed.emit(index, len(self.frames))

    def next_frame(self):
        if not self.frames:
            self.timer.stop()
            return
        self.current_frame = (self.current_frame + 1) % len(self.frames)
        self.show_frame(self.current_frame)

    def format_time(self, seconds: float) -> str:
        """Format seconds into a readable time string."""
        if seconds < 60:
            return f"{seconds:.2f} seconds"
        elif seconds < 120:
            return f"1 minute {seconds % 60:.0f} seconds"
        else:
            minutes = int(seconds // 60)
            remaining_seconds = int(seconds % 60)
            return f"{minutes} minutes {remaining_seconds} seconds"

    def finish_processing(self):
        self.is_processing = False
        self.timer.stop()
        
        # Calculate total time
        time_str = self.format_time(self.elapsed_time)
        
        # Calculate total detections
        total_detections = sum(len(tracks) for tracks in self.tracks.values())
        
        # Show completion popup with both time and detections
        self.show_completion_popup(time_str, total_detections)

    def set_static_pixmap(self, pixmap: QPixmap):
        """Display a still image. Detach the movie if one is active."""
        self._detach_movie()
        self.timer.stop()
        self.frames = []
        self._boxes = []
        # Reset the static-frame box; set_video re-arms _static_frame_index for a short
        # clip so set_overlay_boxes can populate _static_box afterwards. Other callers
        # (legacy gif, mask) leave it None, so they draw no static box.
        self._static_box = None
        self._static_frame_index = None
        self._mask_frame = None
        self._mask_index = None
        self._show_mask = False
        self._clear_height_constraints()
        self._static_pixmap = pixmap
        self.clear()  # drop any QLabel pixmap/text so sizeHint stays small
        self.update()
        self.playback_mode_changed.emit("static")
        self.resized.emit()

    def set_video(self, path: str):
        """Play an MP4 clip by decoding it into frames and animating them via the
        frame timer. QMovie can't decode MP4, so this is the MP4 counterpart to
        set_gif(); it reuses the existing set_frames() playback path."""
        self._detach_movie()
        self._static_pixmap = None
        self.timer.stop()
        self.frames = []
        self._boxes = []
        self._mask_frame = None
        self._mask_index = None
        self._show_mask = False
        self._clear_height_constraints()
        self.clear()

        frames = []
        cap = cv2.VideoCapture(path)
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(frame)
        finally:
            cap.release()

        if not frames:
            self.clear()
            self.setText(f"Clip not found or empty:\n{os.path.basename(path)}")
            self.playback_mode_changed.emit("empty")
            return

        # Very short clips look jittery animated; show the center frame instead
        # (mirrors set_gif's playback_min_frames behavior).
        playback_min_frames = self.settings_obj.playback_min_frames
        if 0 < len(frames) < playback_min_frames:
            mid_index = len(frames) // 2
            mid = frames[mid_index]
            frame_rgb = cv2.cvtColor(mid, cv2.COLOR_BGR2RGB)
            h, w, _ = frame_rgb.shape
            q_image = QImage(frame_rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
            self.set_static_pixmap(QPixmap.fromImage(q_image))
            # Remember which clip frame is on screen so set_overlay_boxes (called next by
            # the review flow, after this returns) can pick the matching box to draw.
            self._static_frame_index = mid_index
            return

        self.set_frames(frames)

    def set_gif(self, path: str):
        self._static_pixmap = None
        self._boxes = []
        self._mask_frame = None
        self._mask_index = None
        self._show_mask = False
        self._clear_height_constraints()
        self._detach_movie()
        self.clear()

        movie = QMovie(path)
        movie.setCacheMode(QMovie.CacheMode.CacheAll)
        frame_count = movie.frameCount()

        # Very short animations look jittery; show only the center frame instead.
        playback_min_frames = self.settings_obj.playback_min_frames
        if 0 < frame_count < playback_min_frames:
            middle_index = frame_count // 2
            if movie.jumpToFrame(middle_index):
                self.set_static_pixmap(movie.currentPixmap())
                return

        movie = QMovie(path)
        movie.setCacheMode(QMovie.CacheMode.CacheAll)
        self._movie = movie
        # Paint via paintEvent — do not setMovie on QLabel (native size blows out window width).
        self._movie.frameChanged.connect(self._on_movie_frame)
        self._movie.setSpeed(int(round(self._speed * 100)))
        self._movie.start()
        self._movie.finished.connect(lambda: self._movie.start())
        self.update()
        self.playback_mode_changed.emit("movie")
        self.resized.emit()

    def _on_movie_frame(self, _frame_number=0):
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        widget_size = self.size()

        # Same as ZoomableFrameView: KeepAspectRatio, centered in the full widget.
        # 1) Static Image Mode
        if self._static_pixmap:
            frame = self._static_pixmap
            scaled = frame.size().scaled(widget_size, Qt.AspectRatioMode.KeepAspectRatio)
            x = (widget_size.width() - scaled.width()) // 2
            y = (widget_size.height() - scaled.height()) // 2
            painter.drawPixmap(QRect(x, y, scaled.width(), scaled.height()), frame)
            # Short-clip stills still get their detection box drawn (a 1–few-frame track
            # would otherwise show no box at all, hiding what was detected from review).
            if self._static_box is not None:
                self._paint_box_overlay(painter, x, y, scaled.width(), scaled.height(),
                                        frame.width(), frame.height(), box=self._static_box)
            return

        # 2) Movie Mode
        if self._movie:
            frame = self._movie.currentPixmap()
            if not frame.isNull():
                scaled = frame.size().scaled(widget_size, Qt.AspectRatioMode.KeepAspectRatio)
                x = (widget_size.width() - scaled.width()) // 2
                y = (widget_size.height() - scaled.height()) // 2
                painter.drawPixmap(QRect(x, y, scaled.width(), scaled.height()), frame)
            return

        # 3) Frame-sequence Mode (MP4 path) — paint from native frames so resize
        #    refits like the editor instead of using a stale pre-scaled QLabel pixmap.
        if self.frames:
            # On the mask's own frame, paint the mask overlay instead of the raw frame
            # (and skip the box — the mask already shows the shark). Every other frame is
            # normal, so scrubbing off the mask frame returns to the clip seamlessly.
            showing_mask = (self._show_mask and self._mask_frame is not None
                            and self.current_frame == self._mask_index)
            frame = self._mask_frame if showing_mask else self.frames[self.current_frame]
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, _ = frame_rgb.shape
            q_image = QImage(frame_rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
            pixmap = QPixmap.fromImage(q_image)
            scaled = pixmap.size().scaled(widget_size, Qt.AspectRatioMode.KeepAspectRatio)
            x = (widget_size.width() - scaled.width()) // 2
            y = (widget_size.height() - scaled.height()) // 2
            painter.drawPixmap(QRect(x, y, scaled.width(), scaled.height()), pixmap)
            if not showing_mask:
                self._paint_box_overlay(painter, x, y, scaled.width(), scaled.height(), w, h)
            return

        # 4) Fallback
        super().paintEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Do not setFixedHeight — fill the stack; content_rect / paint handle fit.
        self.resized.emit()
        self.update()

    def clear_frame(self):
        self._static_pixmap = None
        self._boxes = []
        self._mask_frame = None
        self._mask_index = None
        self._show_mask = False
        self._detach_movie()
        self.timer.stop()
        self.frames = []
        self._clear_height_constraints()
        self.clear()
        self.update()
        self.playback_mode_changed.emit("empty")
    
    def content_rect(self):
        """
        Returns the QRect of the actually displayed pixmap/movie/frame
        inside the widget (KeepAspectRatio, centered), matching paintEvent.
        """
        frame_size = None

        if self._static_pixmap and not self._static_pixmap.isNull():
            frame_size = self._static_pixmap.size()
        elif self._movie:
            frame = self._movie.currentPixmap()
            if not frame.isNull():
                frame_size = frame.size()
        elif self.frames:
            height, width = self.frames[0].shape[:2]
            frame_size = QSize(width, height)
        else:
            pixmap = self.pixmap()
            if pixmap is not None and not pixmap.isNull():
                frame_size = pixmap.size()

        if frame_size is None or frame_size.isEmpty():
            return QRect()

        widget_size = self.size()
        scaled = frame_size.scaled(widget_size, Qt.AspectRatioMode.KeepAspectRatio)
        x = (widget_size.width() - scaled.width()) // 2
        y = (widget_size.height() - scaled.height()) // 2
        return QRect(x, y, scaled.width(), scaled.height())
