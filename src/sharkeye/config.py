"""App-wide constants that are not user preferences (those live in sharkeye.settings)."""

# Google Cloud Functions host for the update check, help-docs sync and uploads.
CLOUD_FUNCTIONS_HOST = "https://us-central1-sharkeye-329715.cloudfunctions.net"
# Version checks + build downloads (`?request=check_version`, `?request=check_docs`).
UPDATE_ENDPOINT = f"{CLOUD_FUNCTIONS_HOST}/sign-up"
# Experiment uploads.
UPLOAD_API_URL = f"{CLOUD_FUNCTIONS_HOST}/sharkeye-app-upload"

# Review-clip playback rates, as multiples of the clips' native 10 fps. Detection clips
# are built from sparsely sampled frames, so even 1x replays far faster than real time;
# 0.5x is the default because reviewers need time to judge each detection.
PLAYBACK_SPEEDS = (0.5, 1.0)
DEFAULT_PLAYBACK_SPEED = 0.5

# Bounding-box annotation colour (neon orange, RGB) when none is saved.
DEFAULT_ANNOTATION_COLOR = (255, 96, 31)
