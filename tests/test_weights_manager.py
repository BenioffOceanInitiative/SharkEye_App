"""weights_manager: where weights are found, and that a bad download is never used.

No network: the HTTP layer is a fake. Needs `requests` (in requirements.txt).
"""
import base64
import errno
import hashlib
import os
import sys
import tempfile
import threading
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import weights_manager as wm  # noqa: E402


class _Resp:
    def __init__(self, body, headers=None, status=200):
        self.body = body
        self.headers = headers or {}
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(response=self)

    def iter_content(self, chunk_size=1):
        for i in range(0, len(self.body), 4):
            yield self.body[i:i + 4]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Session:
    def __init__(self, resp):
        self.resp = resp

    def get(self, *a, **k):
        return self.resp


def _md5(b):
    return base64.b64encode(hashlib.md5(b).digest()).decode()


class DownloadOneTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.dest = os.path.join(self.dir, "w.pt")

    def _run(self, resp, cancel=None):
        wm._download_one("u", self.dest, lambda n: None, cancel, _Session(resp))

    def test_good_download_is_renamed_into_place(self):
        body = b"0123456789abcdef"
        self._run(_Resp(body, {"x-goog-stored-content-length": str(len(body)),
                               "x-goog-hash": f"crc32c=AAAA==, md5={_md5(body)}"}))
        with open(self.dest, "rb") as f:
            self.assertEqual(f.read(), body)
        self.assertFalse(os.path.exists(self.dest + ".part"))

    def test_short_download_is_discarded(self):
        with self.assertRaises(wm.WeightsDownloadError) as cm:
            self._run(_Resp(b"0123", {"x-goog-stored-content-length": "100"}))
        self.assertEqual(cm.exception.reason, "corrupt")
        self.assertFalse(os.path.exists(self.dest))
        self.assertFalse(os.path.exists(self.dest + ".part"))

    def test_checksum_mismatch_is_discarded(self):
        body = b"0123456789"
        with self.assertRaises(wm.WeightsDownloadError) as cm:
            self._run(_Resp(body, {"x-goog-hash": f"md5={_md5(b'other')}"}))
        self.assertEqual(cm.exception.reason, "corrupt")
        self.assertFalse(os.path.exists(self.dest))

    def test_existing_file_survives_a_failed_download(self):
        with open(self.dest, "wb") as f:
            f.write(b"good")
        with self.assertRaises(wm.WeightsDownloadError):
            self._run(_Resp(b"01", {"x-goog-stored-content-length": "9"}))
        with open(self.dest, "rb") as f:
            self.assertEqual(f.read(), b"good")

    def test_http_403_is_refused(self):
        with self.assertRaises(wm.WeightsDownloadError) as cm:
            self._run(_Resp(b"", status=403))
        self.assertEqual(cm.exception.reason, "refused")
        self.assertIn("403", str(cm.exception))

    def test_disk_full_is_reported(self):
        real_open = open

        def full_open(path, mode="r", *a, **k):
            if str(path).endswith(".part"):
                raise OSError(errno.ENOSPC, "No space left on device")
            return real_open(path, mode, *a, **k)

        with mock.patch("builtins.open", full_open):
            with self.assertRaises(wm.WeightsDownloadError) as cm:
                self._run(_Resp(b"0123"))
        self.assertEqual(cm.exception.reason, "disk")

    def test_cancel_stops_and_cleans_up(self):
        ev = threading.Event()
        ev.set()
        with self.assertRaises(wm.WeightsDownloadError) as cm:
            self._run(_Resp(b"0123456789"), cancel=ev)
        self.assertEqual(cm.exception.reason, "cancelled")
        self.assertFalse(os.path.exists(self.dest + ".part"))


class LocationTests(unittest.TestCase):
    def setUp(self):
        self.bundle = tempfile.mkdtemp()
        self.user = tempfile.mkdtemp()
        p1 = mock.patch.object(wm, "bundled_dir", lambda: self.bundle)
        p2 = mock.patch.object(wm, "user_weights_dir", lambda: self.user)
        p1.start(); p2.start()
        self.addCleanup(p1.stop); self.addCleanup(p2.stop)

    def _touch(self, d, name):
        with open(os.path.join(d, name), "wb") as f:
            f.write(b"x")

    def test_all_missing(self):
        self.assertEqual(wm.missing_weights(), [wm.DETECTOR, wm.SAM_FP32])

    def test_found_in_user_dir(self):
        self._touch(self.user, wm.DETECTOR)
        self._touch(self.user, wm.SAM_FP16)
        self.assertEqual(wm.missing_weights(), [])
        self.assertEqual(wm.detector_path(), os.path.join(self.user, wm.DETECTOR))
        self.assertEqual(wm.sam_checkpoint_path(), os.path.join(self.user, wm.SAM_FP16))

    def test_bundle_wins_and_fp16_preferred(self):
        for n in (wm.DETECTOR, wm.SAM_FP32, wm.SAM_FP16):
            self._touch(self.bundle, n)
        self._touch(self.user, wm.DETECTOR)
        self.assertEqual(wm.detector_path(), os.path.join(self.bundle, wm.DETECTOR))
        self.assertEqual(wm.sam_checkpoint_path(), os.path.join(self.bundle, wm.SAM_FP16))

    def test_frozen_app_downloads_to_user_dir(self):
        with mock.patch.object(sys, "frozen", True, create=True):
            self.assertEqual(wm.download_dir(), self.user)
            self.assertEqual(wm.detector_path(), os.path.join(self.user, wm.DETECTOR))

    def test_nothing_downloaded_when_present(self):
        self._touch(self.bundle, wm.DETECTOR)
        self._touch(self.bundle, wm.SAM_FP32)
        with mock.patch.object(wm, "fetch_signed_urls", side_effect=AssertionError("network")):
            self.assertEqual(wm.download_weights(), [])


if __name__ == "__main__":
    unittest.main()
