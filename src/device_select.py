"""Pick the torch device (CUDA, Apple GPU / MPS, or CPU) once per process.

Why this exists: on some Macs the Apple GPU backend (MPS) crashes the whole process
natively (Metal/MPSGraph abort or segfault, no Python exception), e.g. a colleague's
macOS 14.4.1 machine where the app died right after the welcome screen and ran fine
with the device forced to CPU. A native crash cannot be caught, so before the first
real MPS use (model loading) we run a tiny MPS workload in a short-lived child
process (``mps_probe.py``). If the child crashes, hangs, errors or computes wrong
numbers, the app uses the CPU instead. The result is cached in the user settings,
keyed by app version + macOS version + torch version, so the check runs once per
upgrade, not every launch.

Order of precedence (first match wins):
1. ``SHARKEYE_DEVICE=cpu|mps|cuda`` environment variable (``auto`` or unset: ignored).
2. CUDA, when available and the Settings choice is not CPU.
3. ``CI=true``: CPU (GitHub's macOS runners advertise MPS but cannot allocate on it).
4. Settings "Processing device": CPU, or Apple GPU (MPS, used without the check).
5. Automatic: MPS if it passes the startup check, otherwise CPU.

``decide()`` is pure (no torch, no Qt) so it is unit-tested; ``utility.select_torch_device``
wires it to torch, QSettings and the child process.
"""

import json
import logging
import os
import platform
import signal
import subprocess
import sys

from sharkeye.settings import Key

log = logging.getLogger("sharkeye.device")

ENV_DEVICE = "SHARKEYE_DEVICE"
# Test hook for the startup check: crash | hang | error | wrong (read by mps_probe.py).
ENV_PROBE_SIMULATE = "SHARKEYE_MPS_PROBE_SIMULATE"
SETTING_DEVICE = Key.PROCESSING_DEVICE    # auto | mps | cpu
SETTING_PROBE = Key.MPS_PROBE_RESULT      # JSON {"key", "ok", "detail"}
DEVICE_CHOICES = ("auto", "mps", "cpu")
PROBE_FLAG = "--probe-mps"
# Generous: a cold frozen-app start imports torch from disk and compiles Metal shaders.
PROBE_TIMEOUT_S = 120


class DeviceChoice:
    """The device in use and the human-readable reason for it."""

    def __init__(self, device, reason):
        self.device = device  # "cuda" | "mps" | "cpu"
        self.reason = reason

    @property
    def label(self):
        return {"cuda": "NVIDIA GPU (CUDA)", "mps": "Apple GPU (MPS)"}.get(self.device, "CPU")

    def __repr__(self):
        return f"DeviceChoice({self.device!r}, {self.reason!r})"


def _truthy(value):
    return str(value or "").strip().lower() in ("1", "true", "yes")


def normalize_setting(value):
    value = str(value or "auto").strip().lower()
    return value if value in DEVICE_CHOICES else "auto"


def mps_unsupported_reason(torch_version, mac_version):
    """Why this torch cannot use the Apple GPU on this macOS, or None if it may.

    torch 2.15 requires macOS 15 for MPS (release notes: "The MPS backend now requires
    macOS 15 (Sequoia) or newer"), but 2.15.0 still reports MPS as available on macOS
    14 and then aborts natively on the first matmul (pytorch/pytorch#204594, fixed on
    main by #207537 after 2.15.0). Known up front, so no child process is needed.
    """
    try:
        t_major, t_minor = (int(p) for p in str(torch_version).split("+")[0].split(".")[:2])
        mac_major = int(str(mac_version).split(".")[0])
    except (TypeError, ValueError):
        return None
    if (t_major, t_minor) >= (2, 15) and mac_major < 15:
        return f"torch {torch_version} supports the Apple GPU only on macOS 15 or newer"
    return None


def decide(env, setting, cuda_available, mps_available, probe, mps_unsupported=None):
    """Return a DeviceChoice. ``probe()`` -> (ok, detail) is called only when needed.
    ``mps_unsupported`` (a reason string) makes Automatic use the CPU without a probe;
    an explicit SHARKEYE_DEVICE=mps or Settings choice still wins."""
    forced = str(env.get(ENV_DEVICE, "") or "").strip().lower()
    if forced and forced != "auto":
        if forced == "cpu":
            return DeviceChoice("cpu", f"{ENV_DEVICE}=cpu")
        if forced == "cuda":
            if cuda_available:
                return DeviceChoice("cuda", f"{ENV_DEVICE}=cuda")
            return DeviceChoice("cpu", f"{ENV_DEVICE}=cuda but no CUDA GPU is available")
        if forced == "mps":
            if mps_available:
                return DeviceChoice("mps", f"{ENV_DEVICE}=mps (startup check skipped)")
            return DeviceChoice("cpu", f"{ENV_DEVICE}=mps but the Apple GPU is not available")
        log.warning("Ignoring %s=%r (expected cpu, mps, cuda or auto)", ENV_DEVICE, forced)

    setting = normalize_setting(setting)
    if cuda_available and setting != "cpu":
        return DeviceChoice("cuda", "NVIDIA GPU available")
    if _truthy(env.get("CI")):
        return DeviceChoice("cpu", "CI=true (CI runners cannot use the Apple GPU)")
    if setting == "cpu":
        return DeviceChoice("cpu", "chosen in Settings")
    if not mps_available:
        return DeviceChoice("cpu", "no GPU available")
    if setting == "mps":
        return DeviceChoice("mps", "chosen in Settings (startup check skipped)")
    if mps_unsupported:
        return DeviceChoice("cpu", f"Apple GPU not supported here: {mps_unsupported}")
    ok, detail = probe()
    if ok:
        cached = " (result saved from an earlier launch)" if "cached" in str(detail) else ""
        return DeviceChoice("mps", f"Apple GPU passed the startup check{cached}")
    return DeviceChoice("cpu", f"Apple GPU failed a startup check ({detail})")


def cached_probe(store, key, run_probe):
    """Return (ok, detail) for ``key`` from ``store`` (get/set of a JSON string), running
    and saving ``run_probe()`` when nothing is cached for this key."""
    try:
        cached = json.loads(store.get() or "{}")
    except (TypeError, ValueError):
        cached = {}
    if isinstance(cached, dict) and cached.get("key") == key and "ok" in cached:
        return bool(cached["ok"]), f"{cached.get('detail', '')}, cached".lstrip(", ")
    ok, detail = run_probe()
    try:
        store.set(json.dumps({"key": key, "ok": bool(ok), "detail": detail}))
    except Exception as e:  # noqa: BLE001 - a cache failure only costs a re-check
        log.warning("Could not cache the Apple GPU check: %s", e)
    return ok, detail


def probe_cache_key(app_version, torch_version):
    mac = platform.mac_ver()[0] or platform.release()
    return f"app {app_version} | macOS {mac} | torch {torch_version}"


def probe_command():
    """Command that runs the MPS check in a fresh process, frozen or from source."""
    if getattr(sys, "frozen", False):
        # sharkeye_app.py handles the flag before it imports Qt (see the top of that file).
        return [sys.executable, PROBE_FLAG]
    here = os.path.dirname(os.path.abspath(__file__))
    return [sys.executable, os.path.join(here, "mps_probe.py")]


def _describe_exit(code):
    if code < 0:
        try:
            name = signal.Signals(-code).name
        except ValueError:
            name = f"signal {-code}"
        return f"check process crashed ({name})"
    return f"check process exited with code {code}"


def run_mps_probe(timeout=PROBE_TIMEOUT_S):
    """Run the MPS check in a child process. Returns (ok, short detail)."""
    cmd = probe_command()
    log.info("Checking the Apple GPU (MPS) in a separate process: %s", " ".join(cmd))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              stdin=subprocess.DEVNULL, env=os.environ.copy())
    except subprocess.TimeoutExpired:
        log.warning("Apple GPU check timed out after %ss", timeout)
        return False, f"no answer within {timeout} s"
    except OSError as e:
        log.warning("Could not start the Apple GPU check: %s", e)
        return False, f"could not start the check: {e}"
    output = ((proc.stdout or "") + (proc.stderr or "")).strip()
    tail = output[-3000:]
    if proc.returncode == 0:
        log.info("Apple GPU check passed: %s", tail.splitlines()[-1] if tail else "")
        return True, "passed"
    detail = _describe_exit(proc.returncode)
    lines = [ln for ln in tail.splitlines() if ln.startswith("MPS_PROBE_FAIL")]
    if lines:
        detail = lines[-1].split(":", 1)[-1].strip()[:200]
    log.warning("Apple GPU check failed (%s). Output:\n%s", detail, tail)
    return False, detail
