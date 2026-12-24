"""Running service calls off the GUI thread, and stopping QThreads without hanging.

``BackgroundTask`` runs a plain (Qt-free) function on a daemon Python thread and
delivers its result or error to the GUI thread through explicitly queued signals.
A daemon thread, not a QThread, so quitting while a network call is in flight cannot
abort the process ("QThread: Destroyed while thread is still running").

``retire_thread`` replaces the unbounded ``QThread.quit(); wait()``: it waits at most
``timeout_ms`` and, if the thread is still running, keeps it (and the objects passed
with it) referenced until it finishes, so it is never destroyed while running.
"""
import threading

from PyQt6.QtCore import QObject, Qt, pyqtSignal

from log_config import get_logger

logger = get_logger("sharkeye.app")

QUEUED = Qt.ConnectionType.QueuedConnection

# How long the GUI waits for a QThread to end. Every caller's thread has already
# finished its work, so this normally returns at once; the bound only matters if one hangs.
THREAD_STOP_TIMEOUT_MS = 10_000

# Running BackgroundTasks, and threads that did not stop in time: referenced here so
# Python never collects them while their thread runs.
_ACTIVE_TASKS = set()
_RETIRED_THREADS = set()


class BackgroundTask(QObject):
    """``fn()`` on a daemon thread; ``succeeded(result)`` or ``failed(message)`` on the
    GUI thread. Create and start it on the GUI thread."""
    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, fn, name="sharkeye-task"):
        super().__init__()
        self._fn = fn
        self._name = name

    def start(self, on_success=None, on_failure=None):
        if on_success is not None:
            self.succeeded.connect(on_success, QUEUED)
        if on_failure is not None:
            self.failed.connect(on_failure, QUEUED)
        # Released once the result has been delivered on the GUI thread.
        self.succeeded.connect(self._release, QUEUED)
        self.failed.connect(self._release, QUEUED)
        _ACTIVE_TASKS.add(self)
        threading.Thread(target=self._run, name=self._name, daemon=True).start()
        return self

    def _release(self, *_):
        _ACTIVE_TASKS.discard(self)

    def _run(self):
        try:
            result = self._fn()
        except Exception as e:  # noqa: BLE001 - reported to the GUI, never raised
            self.failed.emit(str(e))
            return
        self.succeeded.emit(result)


def retire_thread(thread, *keep, timeout_ms=THREAD_STOP_TIMEOUT_MS, delete=True):
    """``thread.quit()`` and wait at most ``timeout_ms``. True if it stopped.

    ``delete``: deleteLater() the thread once stopped. If it is still running after
    the timeout, it and ``keep`` (e.g. its worker) stay referenced until its
    ``finished`` signal, and a warning is logged; the caller moves on."""
    try:
        thread.quit()
        stopped = thread.wait(timeout_ms)
    except RuntimeError:
        return True  # the C++ thread object is already deleted
    if stopped:
        if delete:
            thread.deleteLater()
        return True
    logger.warning(f"A background thread did not stop within {timeout_ms} ms; "
                   "it is kept until it finishes")
    entry = (thread,) + tuple(keep)
    _RETIRED_THREADS.add(entry)

    def _finished():
        _RETIRED_THREADS.discard(entry)
        if delete:
            thread.deleteLater()
    thread.finished.connect(_finished, QUEUED)
    return False
