"""Headless batch prediction over a folder of videos (no GUI, no PyQt needed).

Runs the GUI's pipeline (``sharkeye.pipeline``): the same detection loop, thresholds
and min-frames from the app settings, SAM on the significant tracks, and the same
per-video ``detection_results/<video>.csv`` (schema 2, review columns included).
``output.csv`` holds every video's rows with those columns.

    python src/headless_prediction.py --input_dir <dir_of_mp4s> --output_dir ./headless_predictions
"""
import argparse
from pathlib import Path

from log_config import get_logger, install_crash_handlers
from sharkeye.pipeline.batch import (HeadlessVideoProcessor, find_videos, write_output_csv,  # noqa: F401
                                     mass_prediction as _mass_prediction)
import weights_manager

logger = get_logger("sharkeye.headless")

# The detector the batch loads (resolved again after a download).
MODEL_PATH = weights_manager.detector_path()


def mass_prediction(video_paths, current_output_dir, sam_model_path=None, drone_type="Air 2S",
                    altitude=40.0, flight_location=""):
    """Every video through the GUI pipeline; returns all CSV rows (see sharkeye.pipeline.batch)."""
    return _mass_prediction(video_paths, current_output_dir, sam_model_path=sam_model_path,
                            drone_type=drone_type, altitude=altitude,
                            flight_location=flight_location)


def parse_args():
    parser = argparse.ArgumentParser(description="Run headless object tracking on videos.")
    parser.add_argument('--sam_model_path', type=str, default=None,
                        help="SAM checkpoint (default: the app's, as the GUI uses)")
    parser.add_argument('--input_dir', type=str, required=True, help='Directory containing videos to process (.mp4/.mov, case-insensitive)')
    parser.add_argument('--output_dir', type=str, default='./headless_predictions', help='Directory to store output predictions and CSV')
    parser.add_argument('--drone', type=str, default='Air 2S', help='Drone model, for per-video FOV / length calibration')
    parser.add_argument('--altitude', type=float, default=40.0, help='Flight altitude in meters, for length calibration')
    parser.add_argument('--location', type=str, default='', help='Flight location written to the CSV')
    return parser.parse_args()


def main():
    install_crash_handlers()
    args = parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    # Every video under input_dir, recursively (case-insensitive extension, de-duplicated
    # and sorted for a stable order).
    video_paths = find_videos(input_dir)
    logger.info(f"Found {len(video_paths)} video(s) under {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    results = mass_prediction(video_paths=video_paths, current_output_dir=output_dir,
                              sam_model_path=args.sam_model_path, drone_type=args.drone,
                              altitude=args.altitude, flight_location=args.location)

    if results:
        csv_path = output_dir / "output.csv"
        write_output_csv(results, csv_path)
        logger.info(f"Results saved to {csv_path}")
    else:
        logger.warning("No valid tracks were found.")


if __name__ == '__main__':
    main()
