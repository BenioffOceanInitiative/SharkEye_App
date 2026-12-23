"""Shared shark tracking + length calibration.

Single source of truth for the ``CustomTracker`` and the ground-sample-distance /
length math that were previously duplicated (and had drifted) across
``sharkeye_app.py`` and ``headless_prediction.py``. Every prediction path — the GUI,
the offscreen harness, the embedded ``mass_prediction`` batch, and the standalone
``headless_prediction`` CLI — imports the tracker and length helpers from here so a
fix lands once instead of in N copies.

This module is intentionally PyQt-free at import time: QSettings is imported lazily
inside ``CustomTracker.__init__`` only when detection thresholds are not passed in, so
the headless CLI can use it without a hard Qt dependency.
"""

import os
import json
import time
import math
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from log_config import get_logger
from segmentation.segmentation_model import (
    segment_box, find_pixel_length, calculate_shark_length_from_pixel, draw_mask,
)

logger = get_logger("sharkeye.tracking")

# Track frame buffers are stored at most this size. Their only consumers (the
# per-track clip, the shark_frames/ JPGs and the training export) write <=1080p
# anyway, and one 5.3K BGR frame is ~50 MB against ~6 MB at 1080p, so keeping full
# resolution here cost GBs per dense clip. Only best_frame (what SAM segments and
# frames/masks are written from) stays full resolution.
TRACK_BUFFER_MAX_W, TRACK_BUFFER_MAX_H = 1920, 1080


def downscale_to_fit(frame, max_w, max_h):
    """Resize ``frame`` down to fit within ``(max_w, max_h)`` keeping aspect; return it
    unchanged if already within bounds. INTER_LINEAR, and the same size rounding as the
    export path, so a frame downscaled here is not resized again there."""
    h, w = frame.shape[:2]
    if w <= max_w and h <= max_h:
        return frame
    scale = min(max_w / w, max_h / h)
    return cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))),
                      interpolation=cv2.INTER_LINEAR)

# Default drone field of view (radians); used only when a drone/resolution can't be
# resolved. ~73 degrees; matches segmentation's FOV_RADIANS.
DEFAULT_FOV_RADIANS = 1.274090354

# Drone -> resolution -> horizontal FOV (radians). Moved here from sharkeye_app so the GUI,
# mass_prediction, and the headless CLI resolve the SAME per-video FOV (which the length
# math depends on) instead of the CLIs silently defaulting. Keep in sync with the GUI's
# editable drone map (seeded into QSettings); load_drone_settings prefers that map.
DEFAULT_DRONE_SETTINGS = {
    "Mavic 2 Pro": {
        "Resolution": {
            "(2688, 1512)": math.radians(73)
        }
    },
    "Air 2S": {
        "Resolution": {
            "(2688, 1512)": math.radians(63.5),
            "(5472, 3078)": math.radians(82.9)
        }
    }
}


def load_drone_settings():
    """Return the drone->resolution->FOV map: the GUI-seeded QSettings map if present,
    else the built-in defaults. PyQt is imported lazily so the headless CLI needs no Qt."""
    try:
        from PyQt6.QtCore import QSettings
        raw = QSettings("BOSL", "SharkEye_App").value("drone_settings")
        if raw:
            return json.loads(raw)
    except Exception:
        pass
    return DEFAULT_DRONE_SETTINGS


def resolve_fov_radians(drone, width, height, drone_settings=None):
    """Per-video horizontal FOV (radians) for a drone + resolution, or None if not found.

    Mirrors the GUI's lookup: drone_settings[drone]["Resolution"]["(w, h)"]. Callers set the
    tracker's fov_radians from this so length math matches the GUI; None means the caller
    should keep the default FOV (and probably warn)."""
    settings = drone_settings if drone_settings is not None else load_drone_settings()
    try:
        return float(settings[drone]["Resolution"][f"({width}, {height})"])
    except (KeyError, TypeError, ValueError):
        return None

# --- Length-calibration constants (moved verbatim from sharkeye_app) ---
DRONE_ALTITUDE_M = 40
SENSOR_WIDTH_MM = 13.2
FOCAL_LENGTH_MM = 28
MODEL_WIDTH = MODEL_HEIGHT = 640
ORIGINAL_WIDTH, ORIGINAL_HEIGHT = 2688, 1512
ASPECT_RATIO = ORIGINAL_WIDTH / ORIGINAL_HEIGHT

# --- Length / GSD helpers (moved verbatim from sharkeye_app) ---
def calculate_gsd(altitude, sensor_width, focal_length, image_width):
    """Calculate Ground Sample Distance (GSD)"""
    return (altitude * sensor_width) / (focal_length * image_width)

GSD = calculate_gsd(DRONE_ALTITUDE_M, SENSOR_WIDTH_MM, FOCAL_LENGTH_MM, MODEL_WIDTH)

def calculate_shark_length(bbox):
    """Calculate shark length in feet based on bounding box"""
    _, _, _, height = bbox
    adjusted_height = height * (MODEL_HEIGHT / MODEL_WIDTH)
    length_m = adjusted_height * GSD
    # depth_correction_factor = (1 + DRONE_ALTITUDE_M) / DRONE_ALTITUDE_M
    return length_m * 3.28084 # * depth_correction_factor  # Convert meters to feet

def calculate_bbox_area(bbox):
    """Calculate area of bbox detection"""
    _, _, width, height = bbox
    return width * height

def calculate_adjusted_shark_length(length_raw):
    """Calculate adjusted shark length in feet using correction factors"""
    asl_correction_factor = 1
    depth_correction_factor = (1 + DRONE_ALTITUDE_M)/DRONE_ALTITUDE_M
    length_adj = length_raw * asl_correction_factor * depth_correction_factor
    return length_adj


class CustomTracker:
    # Cost returned for a track whose last sighting is older than the grace period:
    # large enough to always exceed distance_threshold (so the Hungarian pairing is
    # rejected and the detection starts a new id), but finite — linear_sum_assignment
    # rejects inf/NaN.
    _UNMATCHABLE_COST = 1e9

    # The match gate (distance_threshold) grows by this many pixels per second of dropout
    # FOR AN ESTABLISHED TRACK: its velocity-extrapolated prediction already follows the
    # animal, so the gate only has to cover the residual *extrapolation error*, which grows
    # slowly with the gap. See _match_threshold.
    _GATE_GROWTH_PX_PER_S = 60

    # A cold-start track (a single observation) has velocity [0, 0], so _predict_new_position
    # returns its stale last position — the gate must then cover the animal's ENTIRE possible
    # travel during the gap, not just extrapolation error. Growing that gate at the slow
    # extrapolation-error rate above fragments a shark that dropped out right after its first
    # detection and resurfaced having swum a distance. Instead grow it at the max plausible
    # shark ground speed, converted to this video's pixel scale (so it is resolution- and
    # altitude-correct rather than a fixed pixel constant that means different things on 2.7K
    # vs 5.3K footage). See _match_threshold.
    _COLDSTART_MAX_SPEED_MPS = 3.0

    # EMA weight for the newest instantaneous velocity sample when updating a track's
    # velocity. < 1 so a single jittery YOLO box can't swing the extrapolated prediction;
    # the first real sample still seeds velocity directly (see _update_track).
    _VELOCITY_EMA_ALPHA = 0.5

    def __init__(self, distance_threshold=250, min_frames=None, confidence_threshold=None,
                 fov_radians=None, drone_altitude=None, sam_model_path=None):
        # Detection thresholds default to the GUI's QSettings when not passed (so the app
        # keeps auto-configuring from user settings), but callers without Qt — the headless
        # CLI — pass them explicitly and never touch QSettings. Lazy import keeps this
        # module PyQt-free at import time.
        if min_frames is None or confidence_threshold is None:
            try:
                from PyQt6.QtCore import QSettings
                _s = QSettings("BOSL", "SharkEye_App")
                if min_frames is None:
                    min_frames = _s.value("min_frames", "5")
                if confidence_threshold is None:
                    confidence_threshold = _s.value("confidence_threshold", "0.40")
            except Exception:
                pass

        self.tracks = {}
        self.next_id = 1
        self.distance_threshold = distance_threshold
        # Re-association grace period, in video time (ms). A shark's detection often
        # blinks out for a moment and resurfaces after moving a short distance; without a
        # grace window the tracker spawns a fresh id each time and fragments one animal
        # into several. If a detection reappears within this window of a track's last
        # sighting we re-link it to that track — matching against a velocity-extrapolated
        # prediction (see _predict_new_position); past the window the track is treated as
        # gone and a new id is started (see _calculate_cost). Measured in video time, not
        # frame count, because a dropout advances no frame counter — update() only runs on
        # frames that had a detection — so only the timestamp reflects how long the object
        # was actually missing. Sized to cover real shark dropouts (glint, a side-on turn,
        # a brief submersion), which routinely run past 2s — the keyframe sampler already
        # keeps looking densely for ~2.5s (see keyframe_sampling._DENSE_HOLD_SECONDS), so a
        # shorter grace here re-splits a shark the sampler was still tracking. Observed on
        # real footage (DJI_0032): a shark dives and resurfaces ~5s later — a 4000ms grace
        # missed it by ~4ms and fragmented one animal into sub-threshold pieces (reported as
        # 0 sharks). 6000ms covers a real dive while the velocity-extrapolated prediction
        # (see _predict_new_position) still lands on the resurfacing detection.
        self.reassociation_grace_ms = 6000
        self.min_frames = int(min_frames) if min_frames is not None else 5
        self.confidence_threshold = float(confidence_threshold) if confidence_threshold is not None else 0.4
        self.unique_sharks = 0
        self.last_reported_sharks = 0
        self.fov_radians = fov_radians if fov_radians is not None else DEFAULT_FOV_RADIANS
        self.drone_altitude = drone_altitude if drone_altitude is not None else DRONE_ALTITUDE_M
        # SAM checkpoint for length segmentation. None -> run_prediction uses its default
        # cached predictor (GUI path); the CLI passes an explicit --sam_model_path.
        self.sam_model_path = sam_model_path
        # Per-video association telemetry. update() makes the fragmentation-critical
        # decisions (re-link vs. new id, gate rejection, unassigned detection) silently;
        # these counters let the app emit an [assoc] summary so id-churn is legible from
        # the log instead of only reconstructable by diffing on-disk labels. Reset() clears
        # them; the worker constructs a fresh tracker per video so they're per-video anyway.
        self.assoc_stats = {
            'frames_with_dets': 0,   # update() calls (only fires on frames with a detection)
            'detections': 0,         # raw detections handed to the tracker
            'matched': 0,            # detections re-linked to an existing track (cost < gate)
            'new_first_frame': 0,    # ids opened by the very first detected frame
            'new_from_gate': 0,      # ids opened because the best match exceeded the gate
            'new_from_gate_coldstart': 0,  # subset of new_from_gate where the track had no velocity yet (1 obs)
            'new_unassigned': 0,     # ids opened for detections the Hungarian step left unpaired
        }

    def _pixel_size_m(self, frame_width, frame_height):
        """Meters-per-pixel on the ground for THIS video's camera geometry.

        Same derivation SAM's ``calculate_shark_length_from_pixel`` uses: project the
        drone field of view onto the ground and divide by the frame's pixel width. Uses
        the per-video ``fov_radians`` / ``drone_altitude`` / actual frame size — NOT the
        stale module-level ``GSD`` constant, which was fixed at import for a 640px-wide
        image and a default FOV and over-reported length ~2.6x. Unifying the bbox
        estimator onto this calibration makes the bbox length agree with SAM.
        """
        aspect_ratio = frame_width / frame_height
        long_side = ((2 * aspect_ratio * self.drone_altitude * math.tan(self.fov_radians / 2))
                     / math.sqrt(1 + aspect_ratio ** 2))
        return long_side / frame_width

    def _bbox_length_ft(self, bbox, frame_width, frame_height):
        """Length (feet) of a detection box using the per-video ground pixel size.

        Measures the box DIAGONAL, not just its height: for a tight box around a straight
        shark at angle theta the diagonal equals the true body length at any orientation
        (w=L*sin, h=L*cos -> sqrt(w^2+h^2)=L), whereas height-only under-read diagonal
        sharks and over-read vertical ones. SAM's mask major-axis stays the gold standard
        for significant tracks; this is the coarse per-frame / pre-segmentation estimate
        and the sub-threshold fallback.
        """
        _, _, w, h = bbox
        diag_px = math.hypot(w, h)
        return diag_px * self._pixel_size_m(frame_width, frame_height) * 3.28084

    def update(self, detections, frame, timestamp):
        active_tracks = set()
        new_unique_shark = False

        self.assoc_stats['frames_with_dets'] += 1
        self.assoc_stats['detections'] += len(detections)

        if not self.tracks:
            for detection in detections:
                self._create_new_track(detection, frame, timestamp)
                active_tracks.add(self.next_id - 1)
            self.assoc_stats['new_first_frame'] += len(detections)
            new_unique_shark = True
            self.unique_sharks = 1
        else:
            predicted_positions = {track_id: self._predict_new_position(track, timestamp)
                                   for track_id, track in self.tracks.items()}

            cost_matrix = np.array([[self._calculate_cost(track, det, predicted_positions[track_id], timestamp)
                                     for det in detections]
                                    for track_id, track in self.tracks.items()])
            
            track_indices, detection_indices = linear_sum_assignment(cost_matrix)

            # Snapshot the key order once; cost-matrix row indices map to it. (Previously
            # rebuilt list(self.tracks.keys()) for every matched pair — O(n^2) per frame.)
            track_ids = list(self.tracks.keys())
            for track_idx, detection_idx in zip(track_indices, detection_indices):
                track_id = track_ids[track_idx]
                trk = self.tracks[track_id]
                elapsed_ms = timestamp - trk['timestamps'][-1]
                # "Has velocity" must mean the motion model is actually usable — i.e. a
                # nonzero velocity was computed — NOT merely that >=2 positions exist. A
                # track can accumulate several detections at the SAME timestamp (dt=0, e.g.
                # duplicate-timestamp samples) and never compute a velocity, leaving it
                # [0,0]; treating that as "has velocity" applies the narrow established gate
                # against a stale (stationary) prediction and fragments a moving shark.
                has_velocity = bool(np.any(trk['velocity']))
                gate = self._match_threshold(elapsed_ms, has_velocity,
                                             frame.shape[1], frame.shape[0])
                if cost_matrix[track_idx, detection_idx] < gate:
                    self._update_track(track_id, detections[detection_idx], frame, timestamp)
                    active_tracks.add(track_id)
                    self.assoc_stats['matched'] += 1
                else:
                    self._create_new_track(detections[detection_idx], frame, timestamp)
                    active_tracks.add(self.next_id - 1)
                    self.assoc_stats['new_from_gate'] += 1
                    if not has_velocity:
                        self.assoc_stats['new_from_gate_coldstart'] += 1

            unassigned_detections = set(range(len(detections))) - set(detection_indices)
            for i in unassigned_detections:
                self._create_new_track(detections[i], frame, timestamp)
                active_tracks.add(self.next_id - 1)
            self.assoc_stats['new_unassigned'] += len(unassigned_detections)

        current_unique_sharks = self._count_significant_tracks()
        if current_unique_sharks > self.unique_sharks:
            new_unique_shark = True
            self.unique_sharks = current_unique_sharks

        for track_id in self.tracks:
            self.tracks[track_id]['frames_since_last_detection'] = 0 if track_id in active_tracks else self.tracks[track_id]['frames_since_last_detection'] + 1

        if self.unique_sharks != self.last_reported_sharks:
            logger.info("Shark detected — unique shark count: %d", self.unique_sharks)
            self.last_reported_sharks = self.unique_sharks

        return active_tracks

    def _create_new_track(self, detection, frame, timestamp):
        x, y, w, h, confidence = detection
        length = self._bbox_length_ft((x, y, w, h), frame.shape[1], frame.shape[0])
        self.tracks[self.next_id] = {
            'id': self.next_id,
            'unique_id': self.next_id,
            'positions': deque([(x, y, w, h)], maxlen=100),
            'confidences': deque([confidence], maxlen=100),
            # <=1080p copies (see TRACK_BUFFER_MAX_W); positions stay in source pixels,
            # so 'source_size' records what they are relative to.
            'frames': deque([downscale_to_fit(frame, TRACK_BUFFER_MAX_W, TRACK_BUFFER_MAX_H)], maxlen=100),
            'source_size': (frame.shape[1], frame.shape[0]),
            'timestamps': deque([timestamp], maxlen=100),
            'lengths': deque([length], maxlen=100),
            'best_frame': frame,
            'best_conf': confidence,
            'best_timestamp': timestamp,
            'best_length': length,
            'best_pos': (x, y, w, h),   # box at the highest-confidence frame; what SAM segments
            'segmentation_duration': 0.0,  # set when SAM runs in save_best_frames (mass_prediction CSV reads it)
            # No longest_frame: nothing reads it since SAM moved to best_frame, and it
            # pinned a second full-res frame per track for the whole session.
            'longest_conf': confidence, 
            'longest_timestamp': timestamp,
            'longest_length': length,            
            'frames_since_last_detection': 0,
            'velocity': np.array([0, 0]),
            'label': 'Shark',
            'track_frames': []
        }
        self.next_id += 1

    def _update_track(self, track_id, detection, frame, timestamp):
        x, y, w, h, confidence = detection
        length = self._bbox_length_ft((x, y, w, h), frame.shape[1], frame.shape[0])
        track = self.tracks[track_id]
        
        # Store frame with bounding box
        # frame_with_box = frame.copy()
        # cv2.rectangle(frame_with_box, 
        #              (int(x - w/2), int(y - h/2)), 
        #              (int(x + w/2), int(y + h/2)), 
        #              (0, 255, 0), 2)
        # track['track_frames'].append(frame_with_box)
        
        track['positions'].append((x, y, w, h))
        track['confidences'].append(confidence)
        track['frames'].append(downscale_to_fit(frame, TRACK_BUFFER_MAX_W, TRACK_BUFFER_MAX_H))
        track['timestamps'].append(timestamp)
        track['lengths'].append(length)

        if confidence > track['best_conf']:
            track['best_conf'] = confidence
            track['best_frame'] = frame  # fresh un-mutated buffer; no copy needed
            track['best_timestamp'] = timestamp
            track['best_length'] = length
            track['best_pos'] = (x, y, w, h)  # box SAM will segment (Priority 2)

        if confidence > .8 and length > track['longest_length']:
            track['longest_conf'] = confidence
            track['longest_timestamp'] = timestamp
            track['longest_length'] = length

        if len(track['positions']) > 1:
            prev_pos = np.array(track['positions'][-2][:2])
            curr_pos = np.array([x, y])
            # Velocity in pixels-per-ms so _predict_new_position can extrapolate over the
            # real elapsed time of a dropout (frame counts don't advance while a shark is
            # undetected). Guard duplicate / zero-dt samples: keep the prior velocity
            # rather than dividing by zero.
            dt_ms = track['timestamps'][-1] - track['timestamps'][-2]
            if dt_ms > 0:
                inst_velocity = (curr_pos - prev_pos) / dt_ms
                # The first USABLE velocity seeds the estimate directly; after that, smooth
                # with an EMA so one jittery YOLO box can't swing the extrapolated prediction
                # — which matters most across the long dropout gaps this tracker re-associates
                # over. Key the seed off "velocity still [0,0]", NOT position count: duplicate
                # dt=0 samples can push the position count past 2 before any real velocity is
                # computed, and EMA-blending the first real sample against the [0,0] seed
                # halves it, under-shooting the next prediction and fragmenting the track.
                if not np.any(track['velocity']):
                    track['velocity'] = inst_velocity
                else:
                    a = self._VELOCITY_EMA_ALPHA
                    track['velocity'] = a * inst_velocity + (1 - a) * track['velocity']

    @staticmethod
    def _format_timestamp(milliseconds):
        """Format timestamp in MM:SS format for CSV"""
        return datetime.fromtimestamp(milliseconds / 1000, timezone.utc).strftime("%M:%S")

    @staticmethod
    def _format_timestamp_filename(milliseconds):
        """Format timestamp in MMSS format for filename"""
        return datetime.fromtimestamp(milliseconds / 1000, timezone.utc).strftime("%M%S")

    def save_best_frames(self, output_dir, video_path, should_stop=None):
        """Segment and save the best frame of each significant track (synchronous; the
        CLI paths use this, the GUI calls segment_track from its post-process job).

        ``should_stop`` is an optional no-arg callable checked before each track, so
        a GUI cancel can stop between SAM segmentations instead of killing the thread.
        Returns False if it stopped early, True otherwise.
        """
        images_saved = 0
        for track_id, track in self.tracks.items():
            if should_stop is not None and should_stop():
                logger.info("save_best_frames: stop requested, skipping remaining tracks")
                return False
            if not self.is_significant_track(track):
                track.pop('best_frame', None)
                continue
            if self.segment_track(track_id, track, output_dir, video_path):
                images_saved += 1
        logger.info(f"[segmentation] saved {images_saved} track image(s)")
        return True

    def drop_insignificant_frames(self):
        """Free the full-res best_frame of every sub-threshold track (they get no
        mask and no frames/ image), so only significant tracks keep one."""
        for track in self.tracks.values():
            if not self.is_significant_track(track):
                track.pop('best_frame', None)

    def segment_track(self, track_id, track, output_dir, video_path, best_frame=None,
                      on_mask=None):
        """Run SAM on one significant track's highest-confidence frame, set its length,
        write frames/<video>_<id>.jpg and masks/<video>_<id>.jpg, then free the frame.

        ``best_frame`` overrides ``track['best_frame']`` (the GUI moves the frame into
        its post-process payload). ``on_mask(mask)``, if given, is called with the SAM
        mask (frame-sized bool array) right after segmentation, for a progress preview;
        it must not keep the array. Returns True if an image was written.
        """
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        # Priority 2: segment the HIGHEST-CONFIDENCE frame, not the longest one.
        # The longest frame was chosen by max bbox length gated at conf>0.8, which defaults
        # to the ENTRY frame when a track never crosses 0.8 (e.g. a faint shark that
        # peaks at 0.79) and otherwise picks the frame with the largest/noisiest box.
        # best_* is the clearest view of the animal -> best mask + most reliable length.
        seg_frame = best_frame if best_frame is not None else track.pop('best_frame', None)
        track.pop('best_frame', None)  # never keep the full-res frame past this call
        seg_conf = track.get('best_conf', 0.0)
        seg_ts = track.get('best_timestamp', 0)
        seg_bbox = track.get('best_pos') or track['positions'][0]
        if seg_frame is None:
            return False

        x, y, w, h = seg_bbox
        # SAM (and draw_mask) expect RGB; seg_frame is BGR from the decoder.
        # Feeding BGR gave the model channel-swapped pixels and measurably worse
        # masks (it under-captured the shark's extent — up to ~18% shorter length),
        # so convert once and use RGB for both segmentation and the overlay.
        rgb_frame = cv2.cvtColor(seg_frame, cv2.COLOR_BGR2RGB)
        box = (int(x - w/2), int(y - h/2), int(x + w/2), int(y + h/2))
        _seg_t0 = time.perf_counter()
        # sam_model_path None -> the default cached predictor (GUI); the CLI passes
        # an explicit checkpoint.
        mask = segment_box(rgb_frame, box, checkpoint_path=self.sam_model_path)
        track['segmentation_duration'] = time.perf_counter() - _seg_t0
        if on_mask is not None:
            try:
                on_mask(mask)
            except Exception as e:  # a preview must never break the pipeline
                logger.warning(f"[segmentation] progress callback failed: {e}")
        pixel_length = find_pixel_length(mask, draw_line=False, viz_name=f'{video_name}-viz')
        segmentation_length = calculate_shark_length_from_pixel(pixel_length,
                                                                 original_width=seg_frame.shape[1], original_height=seg_frame.shape[0],
                                                                 drone_altitude=self.drone_altitude,
                                                                 fov_radians=self.fov_radians)
        track['longest_length'] = segmentation_length

        # Length provenance + sanity. Both estimators now share the per-video
        # calibration (_bbox_length_ft uses the same ground pixel-size as SAM), so a
        # surviving bbox/SAM divergence means a genuinely loose/tight box, not the old
        # ~3x calibration gap. Log both, the pixel/mask evidence, and WHICH frame SAM
        # measured (now the highest-confidence frame, per Priority 2). WARN on a
        # degenerate mask (near-empty -> unreliable length) or a >=2x divergence.
        try:
            bbox_length = self._bbox_length_ft((x, y, w, h), seg_frame.shape[1], seg_frame.shape[0])
            mask_area = int(np.count_nonzero(mask))
            try:
                frame_idx = list(track['confidences']).index(seg_conf)
            except ValueError:
                frame_idx = -1
            ratio = (bbox_length / segmentation_length) if segmentation_length > 0 else float('inf')
            logger.info(
                f"[length] {Path(video_path).name}_{track_id}: sam={segmentation_length:.1f}ft "
                f"bbox={bbox_length:.1f}ft (bbox/sam={ratio:.1f}x) | pixel_len={pixel_length:.0f}px "
                f"mask_area={mask_area}px | seg_frame idx={frame_idx} conf={seg_conf:.2f} "
                f"t={CustomTracker._format_timestamp(seg_ts)} sam={track['segmentation_duration']:.2f}s")
            if segmentation_length <= 0 or mask_area < 50:
                logger.warning(f"[length] {Path(video_path).name}_{track_id}: degenerate SAM mask "
                               f"(area={mask_area}px, len={segmentation_length:.1f}ft); length unreliable")
            elif ratio >= 2.0 or ratio <= 0.5:
                logger.warning(f"[length] {Path(video_path).name}_{track_id}: bbox {bbox_length:.1f}ft vs "
                               f"SAM {segmentation_length:.1f}ft diverge {ratio:.1f}x — check box tightness / GSD")
        except Exception as e:  # logging must never break the pipeline
            logger.warning(f"[length] provenance log failed for track {track_id}: {e}")

        filename = f"{Path(video_path).name}_{track_id}.jpg"
        # Save the segmented (highest-confidence) frame — the same one SAM measured —
        # so the Review frame view, the mask overlay, and the reported length all agree.
        # The annotated "bounding_boxes/" copy is no longer written: it duplicated this
        # frame with a box reconstructable from the YOLO label + CSV, was never read back
        # by the app, and was dropped from upload.
        cv2.imwrite(os.path.join(output_dir, 'frames', filename), seg_frame)
        # The overlay is written, not kept on the track (it is a second full-res image).
        cv2.imwrite(os.path.join(output_dir, 'masks', filename), draw_mask(mask, rgb_frame))
        return True

    def reset(self):
        """Reset tracker state"""
        self.tracks = {}
        self.next_id = 1
        self.unique_sharks = 0
        for k in self.assoc_stats:
            self.assoc_stats[k] = 0

    def _predict_new_position(self, track, timestamp):
        """Predict where the track's object should be at `timestamp`.

        Velocity is stored in pixels-per-ms (see _update_track), so we extrapolate the
        last known position by the *elapsed video time* since the last detection. That is
        what lets a shark which dropped out for a moment and kept swimming re-link to its
        existing track: over a ~1s gap the prediction moves with the animal instead of
        sitting at its stale last position. Time-based (not frame count) because the
        tracker only sees frames that had a detection — a dropout advances no frame
        counter, so only the timestamp reflects how long the object was missing.
        """
        if not track['positions']:
            return np.array([0, 0])  # Default prediction if no positions available
        last_pos = np.array(track['positions'][-1][:2])
        elapsed_ms = timestamp - track['timestamps'][-1]
        return last_pos + track['velocity'] * elapsed_ms

    def _match_threshold(self, elapsed_ms, has_velocity, frame_width, frame_height):
        """Distance gate for re-linking a detection to a track, widening with the dropout.

        Near-continuous detections use the base distance_threshold; as the gap grows the gate
        expands linearly with elapsed video time. The growth RATE depends on whether the
        track has an established velocity:

        - has_velocity (a nonzero velocity has been computed): the prediction already
          extrapolates along the animal's motion, so the gate only needs to cover residual
          extrapolation error — the slow _GATE_GROWTH_PX_PER_S rate.
        - cold start (no usable velocity yet, i.e. velocity still [0, 0]): the prediction is
          stationary and the gate must cover the animal's whole plausible travel. Grow at the max shark
          ground speed converted to this video's pixel scale, which on high-res footage is
          far larger than the extrapolation-error rate — this is what lets a shark that
          dropped out right after its first detection re-link instead of fragmenting.

        Kept well below _UNMATCHABLE_COST so a past-grace track (see _calculate_cost) is
        still rejected."""
        if has_velocity:
            growth = self._GATE_GROWTH_PX_PER_S
        else:
            px_per_m = 1.0 / self._pixel_size_m(frame_width, frame_height)
            growth = max(self._GATE_GROWTH_PX_PER_S, self._COLDSTART_MAX_SPEED_MPS * px_per_m)
        return self.distance_threshold + growth * (elapsed_ms / 1000.0)

    def _calculate_cost(self, track, detection, predicted_position, timestamp):
        """Cost for the Hungarian assignment.

        Within the re-association grace period the cost is just the distance from the
        (time-extrapolated) predicted position to the detection, so a shark that briefly
        dropped out re-links to its existing id. Past the grace period the track is
        considered gone and made effectively unmatchable, so the detection starts a fresh
        id rather than resurrecting a stale track."""
        elapsed_ms = timestamp - track['timestamps'][-1]
        if elapsed_ms > self.reassociation_grace_ms:
            return self._UNMATCHABLE_COST
        return np.linalg.norm(predicted_position - np.array(detection[:2]))

    def is_significant_track(self, track):
        """Return True if a track meets the confidence and minimum-frame settings."""
        return (len(track['positions']) >= self.min_frames
                and np.mean(track['confidences']) > self.confidence_threshold)

    def get_significant_tracks(self):
        """Return only tracks that meet the confidence and minimum-frame settings."""
        return {track_id: track for track_id, track in self.tracks.items()
                if self.is_significant_track(track)}

    def _count_significant_tracks(self):
        """Count tracks that meet the criteria for being a significant detection"""
        return sum(1 for track in self.tracks.values() if self.is_significant_track(track))
