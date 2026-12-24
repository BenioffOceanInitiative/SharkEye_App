"""Per-video post-processing shared by the GUI's PostProcessJob and the headless batch.

``segment_tracks`` runs SAM on each significant track's best-confidence frame (setting
its length and writing frames/ and masks/). The GUI adds progress previews through
the ``on_track_start`` / ``on_track_done`` hooks; the headless batch passes none.
No Qt.
"""
from log_config import get_logger

logger = get_logger("sharkeye.app")


def segment_tracks(tracker, tracks, best_frames, output_dir, video_path, *,
                   on_track_start=None, on_track_done=None):
    """SAM for each track in ``tracks`` (in order); returns how many images were saved.

    ``best_frames`` (track id -> full-res BGR frame) is consumed: each frame is popped
    and dropped after its track so at most one full-res frame is held at a time.
    ``on_track_start(i, track_id, track, frame)`` may return an ``on_mask(mask)``
    callable for a preview; ``on_track_done(i, track_id, track)`` runs after each track.
    A SAM failure on one track keeps that track's bbox length and is logged."""
    saved = 0
    for i, (track_id, track) in enumerate(tracks.items(), start=1):
        frame = best_frames.pop(track_id, None)
        on_mask = on_track_start(i, track_id, track, frame) if on_track_start else None
        try:
            if tracker.segment_track(track_id, track, output_dir, video_path,
                                     best_frame=frame, on_mask=on_mask):
                saved += 1
        except Exception as e:
            logger.error(f"[segmentation] track {track_id} failed, keeping bbox length: {e}")
        frame = None  # free the full-res frame before the next track
        if on_track_done is not None:
            on_track_done(i, track_id, track)
    logger.info(f"[segmentation] saved {saved} track image(s)")
    return saved
