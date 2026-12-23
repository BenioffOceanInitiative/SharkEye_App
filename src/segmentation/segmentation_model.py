import numpy as np
import torch
import cv2
import time
import math
import threading
from segment_anything import sam_model_registry, SamPredictor
import os
from utility import resource_path, select_torch_device, GPU_LOCK
from log_config import get_logger

logger = get_logger("sharkeye.segment")
from pathlib import Path

try:
    from segmentation.segmentation_utility import show_mask, show_box
except Exception as e:
    from segmentation_utility import show_mask, show_box

from scipy.spatial.distance import euclidean
from scipy.spatial import ConvexHull

ORIGINAL_WIDTH, ORIGINAL_HEIGHT = 2688, 1512
ASPECT_RATIO = ORIGINAL_WIDTH / ORIGINAL_HEIGHT
DRONE_ALTITUDE_M = 40
FOV_RADIANS = 1.274090354  # From estimate of 73 degrees

# The app ships an fp16 copy of the SAM weights (half the size; see
# model_weights/make_fp16_sam.py). load_state_dict casts them back into the fp32
# model, so inference is unchanged. Fall back to the fp32 file where only that one
# exists (a dev checkout that has not re-run the download script). Resolved on every
# call (weights_manager), because the app may download them after this module loads,
# into the per-user folder rather than the bundle.
import weights_manager


def default_sam_checkpoint() -> Path:
    return Path(weights_manager.sam_checkpoint_path())


DEFAULT_SAM_CHECKPOINT = None  # kept for callers that pass it explicitly: means "default"

_MODEL_TYPES = {
    "sam_vit_h_4b8939.pth": "vit_h",
    "sam_vit_l_0b3195.pth": "vit_l",
    "sam_vit_b_01ec64.pth": "vit_b",
    "sam_vit_b_01ec64_fp16.pth": "vit_b",
}


def _get_device() -> torch.device:
    return select_torch_device()



def _empty_torch_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _load_sam_predictor(checkpoint_path: Path) -> SamPredictor:
    """Load SAM weights from disk and return a ready-to-use predictor."""
    sam_checkpoint = resource_path(checkpoint_path)
    model_type = _MODEL_TYPES[checkpoint_path.name]
    device = _get_device()

    sam = sam_model_registry[model_type](checkpoint=None)

    # PyTorch 2.6 compatibility: explicitly allow pickle ONLY for trusted weights.
    ckpt = torch.load(sam_checkpoint, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]

    missing, unexpected = sam.load_state_dict(ckpt, strict=False)
    if missing:
        logger.info(f"[SAM] Missing keys: {len(missing)} (often OK for buffers)")
    if unexpected:
        logger.info(f"[SAM] Unexpected keys: {len(unexpected)} (ignored)")

    sam.to(device=device)
    return SamPredictor(sam)


class SamPredictorCache:
    """Reuse a single SamPredictor instance for repeated segmentation calls."""

    _predictor: SamPredictor | None = None
    _checkpoint_key: str | None = None
    # Guards the load path so a background warmup thread and the processing thread
    # can't double-load the ~375MB checkpoint if they call in concurrently.
    _lock = threading.Lock()

    @classmethod
    def get_predictor(cls, checkpoint_path: Path = None) -> SamPredictor:
        checkpoint_path = Path(checkpoint_path) if checkpoint_path else default_sam_checkpoint()
        sam_checkpoint = resource_path(checkpoint_path)
        if cls._predictor is not None and cls._checkpoint_key == sam_checkpoint:
            return cls._predictor

        with cls._lock:
            # Re-check inside the lock: another thread may have loaded it while we waited.
            if cls._predictor is not None and cls._checkpoint_key == sam_checkpoint:
                return cls._predictor
            cls.release()
            logger.info(f"[SAM] Loading model from {checkpoint_path.name}")
            cls._predictor = _load_sam_predictor(checkpoint_path)
            cls._checkpoint_key = sam_checkpoint
            return cls._predictor

    @classmethod
    def release(cls) -> None:
        if cls._predictor is not None:
            del cls._predictor
            cls._predictor = None
            cls._checkpoint_key = None
            _empty_torch_cache()


def get_sam_predictor(checkpoint_path: Path = None) -> SamPredictor:
    """Return a cached SamPredictor, loading weights on first use."""
    return SamPredictorCache.get_predictor(checkpoint_path)


def release_sam_model() -> None:
    """Release the cached SAM model and clear accelerator memory."""
    SamPredictorCache.release()


def load_sam_model(checkpoint_path: Path = None) -> SamPredictor:
    """Backward-compatible alias for get_sam_predictor."""
    return get_sam_predictor(checkpoint_path)


def convert_yolo(bbox_path):
    """ Return list of bounding boxes coordinates """
    with open(bbox_path, "r") as f:
        bboxes = []
        for line in f:
            bbox, x, y, w, h = [float(item) for item in line.split()]
            # Scale bbox
            x *= ORIGINAL_WIDTH
            y *= ORIGINAL_HEIGHT
            w *= ORIGINAL_WIDTH
            h *= ORIGINAL_HEIGHT

            x1, y1 = (int(x - w/2), int(y - h/2))
            x2, y2 = (int(x + w/2), int(y + h/2))

            bboxes.append([x1, y1, x2, y2])
        return bboxes


def load_image(image_path):
    """ Load image using CV2 """
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def crop_image(image, area):
    x1, y1, x2, y2 = area
    return image[y1:y2, x1:x2]


def run_prediction(
    image,
    bbox,
    checkpoint_path: Path = None,
    draw_mask=False,
    cropped=False,
    show_time=False,
):
    start_time = time.time()

    predictor = get_sam_predictor(checkpoint_path)
    with GPU_LOCK:  # see utility.GPU_LOCK: never share the GPU with YOLO mid-call
        return _run_prediction_locked(predictor, image, bbox, draw_mask, cropped,
                                      show_time, start_time)


def _run_prediction_locked(predictor, image, bbox, draw_mask, cropped, show_time, start_time):
    predictor.set_image(image)

    if cropped:
        h, w, _ = image.shape
        point_h = int(h / 2)
        point_w = int(w / 2)

        input_point = np.array([[point_h, point_w]])
        input_label = np.array([1])

        masks, _, _ = predictor.predict(
            point_coords=input_point,
            point_labels=input_label,
            multimask_output=False,
        )
        input_box = None
    else:
        input_box = np.array(bbox)
        masks, _, _ = predictor.predict(
            point_coords=None,
            point_labels=None,
            box=input_box[None, :],
            multimask_output=False,
        )

    if draw_mask:
        import matplotlib.pyplot as plt  # lazy: debug-only, slow to import at startup
        plt.figure(figsize=(10, 10))
        plt.imshow(image)
        show_mask(masks[0], plt.gca())
        if input_box is not None:
            show_box(input_box, plt.gca())
        plt.axis('off')
        plt.show()

    end_time = time.time()
    if show_time:
        logger.debug("Time taken to compute prediction: %.3fs", end_time - start_time)
    return masks


# SAM's encoder sees a 1024 px (longest side) image. Fed the whole 2.7K/5.3K frame,
# a ~260 px shark shrinks to ~50-100 px and the mask is upsampled back to the full
# frame. Cropping a window around the box first lets SAM see the shark at (near)
# native resolution and keeps the mask at window size.
#
# OFF by default (SHARKEYE_SAM_CROP=1 turns it on). Measured on the sample clip
# (2.7K and a 5.3K upscale, 57 detected frames each, Apple Silicon MPS): it saves
# only ~10% of SAM time (the encoder dominates, ~1.2 s/call either way), but it
# changes the mask: IoU vs the full-frame mask median 0.83-0.88, per-frame length
# difference median <1% yet p95 2-3% and max 11%. The crop masks are finer, which
# may well be more accurate, but that needs checking against measured sharks before
# it changes the lengths users get.
SAM_CROP_MIN_SIDE = 1024   # window side in source pixels (at least)
SAM_CROP_BOX_SCALE = 2.0   # ... and at least this many times the box's longer side


def sam_crop_requested():
    return os.environ.get("SHARKEYE_SAM_CROP", "0") == "1"


def sam_crop_window(box, frame_w, frame_h):
    """Square window (x0, y0, x1, y1) around ``box`` in frame pixels, shifted (not
    shrunk) to stay inside the frame, and clipped only when the frame is smaller."""
    x1, y1, x2, y2 = box
    side = int(max(SAM_CROP_MIN_SIDE, SAM_CROP_BOX_SCALE * max(x2 - x1, y2 - y1)))
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    wx, wy = min(side, frame_w), min(side, frame_h)
    x0 = int(round(min(max(cx - wx / 2.0, 0), frame_w - wx)))
    y0 = int(round(min(max(cy - wy / 2.0, 0), frame_h - wy)))
    return x0, y0, x0 + wx, y0 + wy


def segment_box(image, box, checkpoint_path=None, crop=None):
    """Segment the object in ``box`` (x1, y1, x2, y2) of the RGB ``image``; return a
    full-frame boolean mask (H, W). Crops around the box first (see SAM_CROP_*)."""
    if crop is None:
        crop = sam_crop_requested()
    h, w = image.shape[:2]
    if not crop:
        return np.squeeze(run_prediction(image, box, checkpoint_path=checkpoint_path), axis=0)
    x0, y0, x1, y1 = sam_crop_window(box, w, h)
    sub = np.ascontiguousarray(image[y0:y1, x0:x1])
    bx1, by1, bx2, by2 = box
    sub_box = (bx1 - x0, by1 - y0, bx2 - x0, by2 - y0)
    sub_mask = np.squeeze(run_prediction(sub, sub_box, checkpoint_path=checkpoint_path), axis=0)
    mask = np.zeros((h, w), dtype=bool)
    mask[y0:y1, x0:x1] = sub_mask
    return mask


def draw_mask(mask, image):
    """Blend a (30,144,255) colour over ``mask`` on the RGB ``image``; return BGR.

    The whole frame is blended 50/50 with the colour layer (so unmasked pixels come out
    at half brightness), exactly as before; the colour layer is built in one vectorised
    step instead of a per-channel Python loop over the full frame."""
    mask = np.squeeze(mask).astype(np.uint8)
    color = np.array([30, 144, 255], dtype=np.uint8)
    color_mask = mask[:, :, None] * color[None, None, :]
    overlayed = cv2.addWeighted(image, 0.5, color_mask, 0.5, 0)
    return cv2.cvtColor(overlayed, cv2.COLOR_RGB2BGR)


def largest_region(mask):
    """Return the largest 8-connected region of a boolean mask.

    Same result as the former skimage.measure.label version (checked on 20,000 random
    masks), without bundling scikit-image. cv2 numbers components in a different order,
    so ties are broken the way skimage numbered them: by each region's first pixel in
    raster order.
    """
    n, labeled = cv2.connectedComponents(np.asarray(mask, dtype=bool).astype(np.uint8), connectivity=8)
    flat = labeled.ravel()
    counts = np.bincount(flat, minlength=n)
    counts[0] = 0  # background
    candidates = np.flatnonzero(counts == counts.max())
    if len(candidates) == 1:
        largest = candidates[0]
    else:
        # Tie (rare): the region whose first pixel comes first in raster order. Only
        # the tied labels are searched, instead of sorting the whole frame (np.unique).
        largest = min(candidates, key=lambda c: int(np.argmax(flat == c)))
    return labeled == largest


def find_pixel_length(mask, draw_line=False, viz_name=None):
    """ Takes in a segmentation mask in the form of a boolean numpy array and returns the length of
    the longest line within the mask. If draw_line is True, will display the mask and the calculated line"""
    mask = np.squeeze(mask)  # Adjust dimensions
    cleaned_mask = largest_region(mask)
    points = np.argwhere(cleaned_mask)

    hull = ConvexHull(points)
    hull_points = points[hull.vertices]

    max_dist = 0
    best_pair = None

    for i in range(len(hull_points)):
        for j in range(i + 1, len(hull_points)):
            d = euclidean(hull_points[i], hull_points[j])
            if d > max_dist:
                max_dist = d
                best_pair = (hull_points[i], hull_points[j])

    longest_line = best_pair
    max_length = max_dist
    # Visualization
    if draw_line:
        import matplotlib.pyplot as plt  # lazy: debug-only, slow to import at startup
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(mask, cmap='gray')  # Show the mask
        if longest_line is not None:
            (y1, x1), (y2, x2) = longest_line
            ax.plot([x1, x2], [y1, y2], 'r-', linewidth=1, label='Longest Line')
            ax.scatter([x1, x2], [y1, y2], c='blue', s=3)  # Endpoints
            ax.legend()

        ax.set_title('Longest Line on Mask')
        ax.axis('off')
        plt.savefig(f'./{viz_name}.jpg')
        # plt.show()

    return max_length


def calculate_shark_length_from_pixel(
    shark_pixel_length,
    original_width=ORIGINAL_WIDTH,
    original_height=ORIGINAL_HEIGHT,
    drone_altitude=DRONE_ALTITUDE_M,
    fov_radians=FOV_RADIANS,
):
    """Calculate shark length in feet based on pixel_length"""
    aspect_ratio = original_width / original_height
    long_side = (2 * aspect_ratio * drone_altitude * math.tan(fov_radians / 2)) / np.sqrt(1 + aspect_ratio ** 2)
    pixel_size_m = long_side / original_width

    length_m = shark_pixel_length * pixel_size_m
    return length_m * 3.28084  # Convert meters to feet


if __name__ == "__main__":

    if True:
        # Select image
        image = load_image('./src/segmentation/data/DJI_0091_Trim_1_images_frame113.jpg')
        bboxes = convert_yolo('./src/segmentation/data/DJI_0091_Trim_1_annotations_frame113.txt')[0]

        logger.debug("Running prediction on cropped image")
        cropped = crop_image(image, bboxes)
        prediction = run_prediction(image, cropped, cropped=True)
        logger.debug(calculate_shark_length_from_pixel(find_pixel_length(prediction, draw_line=True)))

        logger.debug(" Running prediction on image with bounding boxes")
        prediction = run_prediction(image, bboxes)
        logger.debug(calculate_shark_length_from_pixel(find_pixel_length(prediction, draw_line=True)))

        np.save('./mask.npy', prediction)
        release_sam_model()

    else:
        image = load_image('./src/segmentation/data/DJI_0091_Trim_1_images_frame113.jpg')
        logger.debug(image)
        mask = np.load('./src/segmentation/mask.npy')

        draw_mask(mask, image)
        logger.debug(calculate_shark_length_from_pixel(find_pixel_length(mask, draw_line=True)))
