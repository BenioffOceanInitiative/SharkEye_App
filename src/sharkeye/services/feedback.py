"""Report-a-problem feedback: build the payload and POST it (no Qt, no widgets).

Moved from report_problem.py, which keeps the dialog and re-exports these names. The
dialog runs ``send_feedback`` on a background thread so the 30 s POST (and the
``git rev-parse`` fallback in ``get_commit_hash``) never block the GUI.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

from utility import read_local_doc_version, resource_path

FEEDBACK_ENDPOINT = (
    "https://us-central1-sharkeye-329715.cloudfunctions.net/sign-up"
    "?request=report_feedback"
)

FEEDBACK_MAX_CHARS = 750
FEEDBACK_TIMEOUT_S = 30


def get_commit_hash() -> str:
    """Best-effort commit SHA: bundled version.json, then env, then git HEAD."""
    try:
        with open(resource_path("version.json"), encoding="utf-8") as f:
            data = json.load(f)
        commit = data.get("commit") if isinstance(data, dict) else None
        if commit:
            return str(commit)
    except (FileNotFoundError, OSError, json.JSONDecodeError, TypeError, ValueError):
        pass

    env_sha = os.environ.get("GITHUB_SHA", "").strip()
    if env_sha:
        return env_sha

    try:
        kwargs = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")),
            capture_output=True,
            text=True,
            check=True,
            **kwargs,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def build_feedback_payload(feedback: str) -> dict:
    return {
        "name": "",
        "email": "",
        "feedback": feedback,
        "commit_hash": get_commit_hash(),
        "help_docs_version": read_local_doc_version(),
    }


def submit_feedback_payload(payload: dict, http=None, endpoint=None) -> None:
    """POST the feedback JSON to the Cloud Function. Raises on any network/HTTP error."""
    endpoint = FEEDBACK_ENDPOINT if endpoint is None else endpoint
    if not endpoint:
        print(json.dumps(payload, indent=2))
        return

    if http is None:
        import requests as http

    response = http.post(endpoint, json=payload, timeout=FEEDBACK_TIMEOUT_S)
    response.raise_for_status()


def send_feedback(feedback: str, http=None, endpoint=None) -> dict:
    """Build the payload and POST it; returns the payload sent. Raises on failure."""
    payload = build_feedback_payload(feedback)
    submit_feedback_payload(payload, http=http, endpoint=endpoint)
    return payload
