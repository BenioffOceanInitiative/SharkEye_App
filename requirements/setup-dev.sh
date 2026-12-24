#!/usr/bin/env bash
# One-command local setup (macOS / Linux): creates ./ocean with Python 3.11 and installs
# exactly the package versions this platform's release build uses.
#   requirements/setup-dev.sh          # create or update ./ocean
#   VENV=other requirements/setup-dev.sh
# Needs uv (https://docs.astral.sh/uv/); uv downloads Python 3.11 if it is not installed,
# so the system Python version does not matter. Windows: see "Setup" in README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
VENV=${VENV:-ocean}
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64)  lock=requirements/lock-macos-arm64.txt ;;
  Darwin-x86_64) lock=requirements/lock-macos-x86_64.txt ;;
  *) echo "No lock for $(uname -s)-$(uname -m); use: uv pip install -r requirements.txt -r requirements/tools.txt" >&2
     exit 1 ;;
esac
command -v uv >/dev/null || { echo "uv not found: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
[ -x "$VENV/bin/python" ] || uv venv --python 3.11 "$VENV"
uv pip sync --python "$VENV/bin/python" "$lock"
"$VENV/bin/python" -c "import torch, cv2, PyQt6.QtCore as q; print('ready:', 'torch', torch.__version__, '| cv2', cv2.__version__, '| Qt', q.QT_VERSION_STR)"
echo "Activate with: source $VENV/bin/activate"
