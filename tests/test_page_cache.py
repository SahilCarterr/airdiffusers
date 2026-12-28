import io
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from airdiffusers import page_cache


class PageCacheTests(unittest.TestCase):
    def test_skip_small_hosts_and_files_that_fit(self):
        for gib, expected in [(2, 0), (6, 6), (11, 3), (16, 0)]:
            with patch.object(
                Path, "read_text", return_value=f"MemAvailable: {gib << 20} kB"
            ):
                self.assertEqual(page_cache._stride(13 << 30), expected)

    def test_q8_budget_on_colab(self):
        with patch.object(
            Path, "read_text", return_value=f"MemAvailable: {11 << 20} kB"
        ):
            self.assertEqual(page_cache._stride(22_026_760_928), 5)

    def test_disabled(self):
        with patch.object(threading, "Thread") as thread:
            with page_cache.reuse_pages("absent", "absent", False):
                pass
            thread.assert_not_called()

    def test_stops_on_error(self):
        with (
            patch.object(sys, "platform", "linux"),
            patch.object(page_cache, "_worker") as worker,
        ):
            with (
                self.assertRaises(RuntimeError),
                page_cache.reuse_pages("weights", "log", True),
            ):
                raise RuntimeError("engine failed")
            self.assertTrue(worker.call_args.args[-1].is_set())

    @unittest.skipUnless(sys.platform == "linux", "Linux page cache")
    def test_cached_blocks_are_reused_without_writing_weights(self):
        data = b"x" * (page_cache._BLOCK * 3)
        with tempfile.NamedTemporaryFile() as weights:
            weights.write(data)
            weights.flush()
            with (
                patch.object(page_cache, "_stride", return_value=3),
                patch.object(os, "sendfile", wraps=os.sendfile) as transfer,
            ):
                page_cache._refresh(
                    weights.name, io.BytesIO(b"sample completed in"), threading.Event()
                )
                self.assertEqual(
                    [c.args[2] for c in transfer.call_args_list], [0, page_cache._BLOCK]
                )
            weights.seek(0)
            self.assertEqual(weights.read(), data)
