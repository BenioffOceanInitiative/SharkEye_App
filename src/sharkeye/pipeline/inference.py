"""The one detection loop: decode sampled frames, run YOLO, link detections into tracks.

``run_video`` is the body of what used to be ``VideoProcessingWorker._run_inference``,
with every Qt call replaced by a callback, so the GUI worker, the headless batch in
``sharkeye_app`` and ``headless_prediction`` all run the same code (audit Part B, step 6).
It imports no PyQt. torch is imported only to re-bind the model to the chosen device.

Callbacks (all optional, all called on the calling thread):

* ``on_status(text)``       "Running Inference", "Finalizing", "" (the GUI's status line)
* ``on_progress(percent)``  int 0..100 after every sampled frame
* ``on_preview(bgr)``       a small (<= preview size) BGR frame with the detection boxes
                            drawn; throttled to ~20/s, every detection frame is sent.
                            When None, no preview is drawn or converted at all.
* ``should_stop()``         True to cancel; checked after every decode and after the loop
* ``on_tracks_ready(result)`` called once the significant tracks are final, before the
                            timing/track log lines (the GUI starts its post-process job here)
* ``log(msg)``              a low-level trace (the GUI writes it to sharkeye_infer.log)

Returns a :class:`VideoResult`, or None when ``should_stop()`` cancelled the video.
"""
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from log_config import get_logger
from utility import select_torch_device, GPU_LOCK
from tracking import CustomTracker, GSD, resolve_fov_radians
from frame_sampling import (iter_sampled_frames, parse_detections, downscale_for_preview,
                            format_sampling_stats, format_sampling_timeline)
from sharkeye.storage.experiment import detection_results_dir

try:
    # Keyframe-scan sampling needs PyAV; keep it optional so inference still runs (on
    # grab-through) if PyAV is unavailable. try_keyframe_sampler validates each file and
    # returns None on any problem, falling back to grab-through.
    from keyframe_sampling import try_keyframe_sampler
except Exception:  # pragma: no cover - PyAV missing / import failure
    def try_keyframe_sampler(*_args, **_kwargs):
        return None

logger = get_logger("sharkeye.app")

# Live preview is a courtesy view, not the output: empty frames at most ~20/s.
PREVIEW_INTERVAL_S = 1.0 / 20.0
# Output folders made before the loop (false_positives/ is created but never filled).
OUTPUT_SUBDIRS = ('frames', 'false_positives', 'tracking_gifs', 'masks')


@dataclass
class VideoResult:
    """What one video's detection pass produced (significant tracks only)."""
    video_path: str
    tracker: CustomTracker
    tracks: dict                      # significant tracks; also tracker.tracks
    best_frames: dict                 # track id -> full-res best-confidence BGR frame
    sampling_stats: dict
    timing: dict                      # the GUI's per-video batch-summary dict
    total_frames: int = 0
    extra: dict = field(default_factory=dict)


def draw_bounding_boxes(frame, detections):
    """A copy of ``frame`` with each (x, y, w, h, conf) detection boxed and labelled."""
    frame_with_boxes = frame.copy()
    for x, y, w, h, confidence in detections:
        cv2.rectangle(frame_with_boxes,
                      (int(x - w/2), int(y - h/2)),
                      (int(x + w/2), int(y + h/2)),
                      (0, 255, 0), 2)
        label = f"Shark: {confidence:.2f}"
        cv2.putText(frame_with_boxes, label, (int(x - w/2), int(y - h/2) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 2)
    return frame_with_boxes


def extract_postproc_payload(tracks):
    """Move frame buffers out of `tracks` into a standalone payload for async
    post-processing (training-frame export + clip encoding).

    `frames` is removed from each track (post-processing consumed/deleted it anyway);
    positions/lengths/confidences are copied so the returned payload shares no
    mutable state with the tracks handed to the UI thread.
    """
    payload = {}
    for key, track in tracks.items():
        frames = track.pop('frames', None)
        if frames is None or len(frames) == 0:
            continue
        payload[key] = {
            'frames': frames,
            'positions': list(track.get('positions', [])),
            'lengths': list(track.get('lengths', [])),
            'confidences': list(track.get('confidences', [])),
            'timestamps': list(track.get('timestamps', [])),
            'longest_timestamp': track.get('longest_timestamp'),
            'source_size': track.get('source_size'),
        }
    return payload


def _noop(*_a, **_k):
    return None


def _never():
    return False


def run_video(video_path, model, *, output_dir, drone_type, altitude, drone_settings,
              detection_threshold, tracker=None, strict_fov=True,
              on_status=None, on_progress=None, on_preview=None, should_stop=None,
              on_tracks_ready=None, log=None):
    """Detect and track one video. See the module docstring for the callbacks.

    ``tracker`` defaults to ``CustomTracker()`` (its min_frames/confidence thresholds
    come from the app settings). ``strict_fov``: True (the GUI, which validates the
    resolution before it starts) raises KeyError when the drone map has no FOV for the
    video's resolution; False logs a warning and keeps the tracker's default FOV.
    """
    on_status = on_status or _noop
    on_progress = on_progress or _noop
    should_stop = should_stop or _never
    log = log or _noop

    on_status("Running Inference")
    log(f"start video={video_path}")
    # Re-bind the model on this thread. In the GUI it was loaded/warmed on ModelLoader's
    # QThread; sharing a CUDA module across threads is a common frozen-Windows abort.
    try:
        device = select_torch_device()
        model.to(device)
        if device.type == "cuda":
            import torch
            torch.cuda.synchronize()
        log(f"model on {device}")
    except Exception as e:
        log(f"model rebind failed: {e}")

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Read fps up front: it's used in the log line below and, in keyframe mode, to
    # derive per-frame timestamps. `or 30` guards the occasional container that
    # reports 0 fps. (grab-through mode reads POS_MSEC directly and ignores this.)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    custom_tracker = tracker if tracker is not None else CustomTracker()
    video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    log(f"opened {video_width}x{video_height} frames={total_frames} fps={fps}")

    fov = resolve_fov_radians(drone_type, video_width, video_height, drone_settings)
    if fov is None:
        if strict_fov:
            cap.release()
            raise KeyError(f"no FOV for drone {drone_type!r} at ({video_width}, {video_height})")
        logger.warning(f"[gsd] {Path(video_path).name}: no FOV for drone={drone_type!r} "
                       f"@ {video_width}x{video_height}; using default "
                       f"{custom_tracker.fov_radians:.4f}rad")
    else:
        custom_tracker.fov_radians = fov
        custom_tracker.drone_altitude = altitude

    # Calibration provenance: every length number derives from these inputs. Once per video.
    logger.info(f"[gsd] {Path(video_path).name}: drone={drone_type!r} "
                f"altitude={custom_tracker.drone_altitude}m fov={custom_tracker.fov_radians:.4f}rad "
                f"resolution={video_width}x{video_height} | module_GSD={GSD:.5f}m/px (bbox estimator)")

    for sub in OUTPUT_SUBDIRS:
        os.makedirs(os.path.join(output_dir, sub), exist_ok=True)
    os.makedirs(detection_results_dir(output_dir), exist_ok=True)

    frames_sampled = 0
    total_detections = 0
    infer_start = time.perf_counter()
    # Split the loop wall-time into its real phases: on 4K/5.3K H.265 footage the
    # dominant cost is video decode, not YOLO.
    decode_time = 0.0   # time inside the sampler (grab/retrieve = decode)
    model_time = 0.0    # time inside YOLO inference on sampled frames
    # Decode split by what the sampler was doing: scanning empty water vs. densely
    # stepping through a shark region (`had_detection` fed into send() is the signal).
    decode_scan_time = 0.0
    decode_dense_time = 0.0
    scan_frames = 0
    dense_frames = 0
    # Per-frame samples (ms) for p50/p95: a mean hides tail stalls.
    scan_decode_ms = []
    dense_decode_ms = []
    yolo_ms = []

    last_preview = 0.0

    # Sequential forward sampling: keyframe-scan when the file decodes cleanly (default
    # unless SHARKEYE_KEYFRAME_SAMPLING=0), else grab-through with an adaptive stride. In
    # keyframe mode cap stays open for metadata only; timestamps come from the frame
    # index since the capture is not advanced by reads.
    sampler = try_keyframe_sampler(video_path, logger)
    use_keyframe = sampler is not None
    if not use_keyframe:
        sampler = iter_sampled_frames(cap)
    had_detection = None
    sampling_stats = {}
    cancelled = False
    try:
        while True:
            _t_decode = time.perf_counter()
            frame_num, frame = sampler.send(had_detection)
            _dt = time.perf_counter() - _t_decode
            decode_time += _dt
            if had_detection:      # last frame had a shark -> this decode is a dense step
                decode_dense_time += _dt
                dense_frames += 1
                dense_decode_ms.append(_dt * 1000)
            else:                  # scanning empty water (or the very first frame)
                decode_scan_time += _dt
                scan_frames += 1
                scan_decode_ms.append(_dt * 1000)

            if should_stop():
                logger.warning("Processing interrupted")
                break

            _t_model = time.perf_counter()
            with GPU_LOCK:  # SAM for the previous video may be on the GPU
                results = model(frame, classes=[0], verbose=False)
            _mt = time.perf_counter() - _t_model
            model_time += _mt
            yolo_ms.append(_mt * 1000)
            frames_sampled += 1
            if frames_sampled == 1:
                log(f"first infer ok frame={frame_num} shape={getattr(frame, 'shape', None)}")

            detections = parse_detections(results, detection_threshold)
            had_detection = bool(detections)

            if had_detection:
                timestamp = (frame_num / fps * 1000.0) if use_keyframe else cap.get(cv2.CAP_PROP_POS_MSEC)
                total_detections += len(detections)
                custom_tracker.update(detections, frame, timestamp)

            if on_preview is not None:
                now = time.perf_counter()
                if had_detection or (now - last_preview) >= PREVIEW_INTERVAL_S:
                    # Draw boxes + downscale only when we actually emit.
                    preview = draw_bounding_boxes(frame, detections) if had_detection else frame
                    on_preview(downscale_for_preview(preview))
                    if frames_sampled == 1:
                        log("first preview emitted")
                    last_preview = now

            on_progress(int((frame_num + 1) / total_frames * 100))
    except StopIteration as stop:
        sampling_stats = stop.value or {}

    infer_time = time.perf_counter() - infer_start
    cap.release()
    log(f"infer loop done sampled={frames_sampled} dets={total_detections} t={infer_time:.2f}s")

    if should_stop():
        log("interrupted before save")
        on_status("")
        return None

    significant_tracks = custom_tracker.get_significant_tracks()
    filtered_count = len(custom_tracker.tracks) - len(significant_tracks)
    if filtered_count:
        logger.info(f"Filtered out {filtered_count} track(s) below confidence/minimum-frame thresholds")

    # SAM, the CSV, the training export and the clip encoding come after this (the GUI
    # runs them on its post-process pool, so the next video's inference starts now).
    # Only the significant tracks' highest-confidence frames go along at full
    # resolution; sub-threshold tracks are dropped from the tracker here.
    on_status("Finalizing")
    tracks_created = len(custom_tracker.tracks)
    custom_tracker.drop_insignificant_frames()
    custom_tracker.tracks = dict(significant_tracks)
    best_frames = {tid: tr.pop('best_frame') for tid, tr in significant_tracks.items()
                   if tr.get('best_frame') is not None}
    track_count = len(significant_tracks)
    fps_eff = sampling_stats.get('fps') or 30
    accel_skipped_frames = sampling_stats.get('accelerated_skipped_frames', 0)
    skipped_frames = sampling_stats.get('baseline_skipped_frames', 0) + accel_skipped_frames
    video_name = Path(video_path).name
    timing = {
        'video': video_name,
        'inference': infer_time,
        'segmentation': 0.0,
        'csv': 0.0,
        'frames_sampled': frames_sampled,
        'total_frames': total_frames,
        'detections': total_detections,
        'tracks': track_count,
        'skipped_frames': skipped_frames,
        'accelerated_skipped_seconds': accel_skipped_frames / fps_eff,
    }
    result = VideoResult(video_path=video_path, tracker=custom_tracker, tracks=significant_tracks,
                         best_frames=best_frames, sampling_stats=sampling_stats, timing=timing,
                         total_frames=total_frames)
    best_frames = None
    if on_tracks_ready is not None:
        on_tracks_ready(result)

    _log_video_summary(video_name, custom_tracker, significant_tracks, sampling_stats,
                       infer_time=infer_time, decode_time=decode_time, model_time=model_time,
                       decode_scan_time=decode_scan_time, decode_dense_time=decode_dense_time,
                       scan_frames=scan_frames, dense_frames=dense_frames,
                       frames_sampled=frames_sampled, total_detections=total_detections,
                       scan_decode_ms=scan_decode_ms, dense_decode_ms=dense_decode_ms,
                       yolo_ms=yolo_ms, tracks_created=tracks_created,
                       filtered_count=filtered_count)
    return result


def _log_video_summary(video_name, tracker, significant_tracks, sampling_stats, *, infer_time,
                       decode_time, model_time, decode_scan_time, decode_dense_time,
                       scan_frames, dense_frames, frames_sampled, total_detections,
                       scan_decode_ms, dense_decode_ms, yolo_ms, tracks_created,
                       filtered_count):
    """The per-video [timing], [timing-dist], [assoc], [track] and [stats] log lines."""
    # `infer_time` is the whole sampling-loop wall; `other` is preview/tracking/progress
    # overhead (the remainder of the loop).
    track_count = len(significant_tracks)
    other_time = max(0.0, infer_time - decode_time - model_time)
    decode_pct = (decode_time / infer_time * 100) if infer_time > 0 else 0.0
    ms_per_infer = (model_time / frames_sampled * 1000) if frames_sampled else 0.0
    scan_ms = (decode_scan_time / scan_frames * 1000) if scan_frames else 0.0
    dense_ms = (decode_dense_time / dense_frames * 1000) if dense_frames else 0.0
    logger.info(f"[timing] {video_name}: "
                f"loop={infer_time:.1f}s [decode={decode_time:.1f}s ({decode_pct:.0f}%): "
                f"scan={decode_scan_time:.1f}s ({scan_frames}f {scan_ms:.0f}ms/f), "
                f"dense={decode_dense_time:.1f}s ({dense_frames}f {dense_ms:.0f}ms/f) | "
                f"yolo={model_time:.1f}s ({frames_sampled} frames, {ms_per_infer:.0f}ms/f), "
                f"other={other_time:.1f}s] {total_detections} dets | "
                f"tracks={track_count} (segmentation+csv+export+clip deferred to background)")

    # Per-frame timing distribution: a p95 >> p50 exposes tail stalls a mean hides
    # (e.g. the decoder flush after each keyframe seek).
    def _p(samples):
        if not samples:
            return (0.0, 0.0)
        return (float(np.percentile(samples, 50)), float(np.percentile(samples, 95)))
    scan_p50, scan_p95 = _p(scan_decode_ms)
    dense_p50, dense_p95 = _p(dense_decode_ms)
    yolo_p50, yolo_p95 = _p(yolo_ms)
    logger.info(f"[timing-dist] {video_name} ms/frame p50/p95: "
                f"scan-decode={scan_p50:.0f}/{scan_p95:.0f} "
                f"dense-decode={dense_p50:.0f}/{dense_p95:.0f} "
                f"yolo={yolo_p50:.0f}/{yolo_p95:.0f}")

    # Association census: how the tracker spent its detections and why new ids were
    # opened (unassigned by the Hungarian step vs. rejected by the re-association gate).
    a = tracker.assoc_stats
    logger.info(f"[assoc] {video_name}: "
                f"frames_with_dets={a['frames_with_dets']} detections={a['detections']} "
                f"matched={a['matched']} | new_ids: first_frame={a['new_first_frame']} "
                f"unassigned={a['new_unassigned']} gate_rejected={a['new_from_gate']} | "
                f"tracks_created={tracks_created} significant={track_count} "
                f"filtered={filtered_count}")

    # One row per significant track: when, how confident, how long, and the spatial
    # signature that tells two co-swimming sharks from one fragmented track. Positions/
    # timestamps are the retained tail (deque maxlen=100).
    for tid, tr in significant_tracks.items():
        confs = tr.get('confidences') or [0.0]
        positions = list(tr.get('positions') or [])
        timestamps = list(tr.get('timestamps') or [])
        spatial = ""
        if positions and timestamps:
            xs = [p[0] for p in positions]
            ys = [p[1] for p in positions]
            t0, t1 = timestamps[0], timestamps[-1]
            spatial = (
                f" | t={CustomTracker._format_timestamp(t0)}"
                f"-{CustomTracker._format_timestamp(t1)} ({(t1 - t0) / 1000:.1f}s) "
                f"center=({xs[0]:.0f},{ys[0]:.0f})->({xs[-1]:.0f},{ys[-1]:.0f}) "
                f"x_span={max(xs) - min(xs):.0f}px y_span={max(ys) - min(ys):.0f}px")
        logger.info(f"[track {tid}] t={CustomTracker._format_timestamp(tr.get('best_timestamp', 0))} "
                    f"peak_conf={max(confs):.2f} avg_conf={np.mean(confs):.2f} "
                    f"dets={len(confs)} length={tr.get('longest_length', 0):.1f}ft{spatial}")

    # Adaptive frame-sampling analytics.
    logger.info(format_sampling_stats(video_name, infer_time, sampling_stats))
    timeline = format_sampling_timeline(video_name, sampling_stats)
    if timeline:
        logger.info(timeline)
