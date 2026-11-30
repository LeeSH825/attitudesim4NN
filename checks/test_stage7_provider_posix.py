"""Check the opened provider descriptor against real POSIX names and inodes."""

import errno
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from checks.stage0_runtime import safe_state
from stage2_web.cluster import provider
from stage2_web.cluster.errors import ClusterError


@unittest.skipUnless(os.name == "posix", "POSIX O_NOFOLLOW 및 inode를 쓰는 실제 파일 시험")
class ProviderPinTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=safe_state(os.environ["TEMP"]))
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.folder = self.root / "source"
        self.folder.mkdir()
        self.path = self.folder / "asset"
        self.path.write_bytes(b"verified content")

    def assert_changed(self):
        with self.assertRaises(ClusterError) as caught, provider._pinned(self.path):
            self.fail("provider accepted a changed file")
        self.assertEqual((caught.exception.reason, caught.exception.status), ("asset_changed", 409))

    def test_regular_file_bytes_and_closed_descriptor(self):
        with provider._pinned(self.path) as stream:
            fd = stream.fileno()
            self.assertEqual(stream.read(), b"verified content")
        self.assert_closed(fd)

    def assert_closed(self, fd):
        with self.assertRaises(OSError) as caught:
            os.fstat(fd)
        self.assertEqual(caught.exception.errno, errno.EBADF)

    def test_last_component_symlink_open_uses_nofollow(self):
        original = self.folder / "original"
        self.path.rename(original)
        self.path.symlink_to(original)
        with patch.object(os, "open", wraps=os.open) as opening:
            self.assert_changed()
        flags = opening.call_args.args[1]
        self.assertEqual(flags & (os.O_NOFOLLOW | os.O_CLOEXEC), os.O_NOFOLLOW | os.O_CLOEXEC)

    def test_inode_replaced_just_before_open(self):
        replacement = self.root / "replacement"
        replacement.write_bytes(b"different")
        open_file = os.open
        opened = []

        def replace_and_open(path, flags):
            replacement.replace(path)
            fd = open_file(path, flags)
            opened.append(fd)
            return fd

        with patch.object(os, "open", side_effect=replace_and_open):
            self.assert_changed()
        self.assert_closed(opened[0])

    def test_inode_replaced_before_final_lstat(self):
        replacement = self.root / "replacement"
        replacement.write_bytes(b"different")
        lstat = os.lstat
        calls = []

        def replace_on_second(path):
            calls.append(path)
            if len(calls) == 2:
                replacement.replace(path)
            return lstat(path)

        with patch.object(os, "lstat", side_effect=replace_on_second):
            self.assert_changed()
        self.assertEqual(calls, [self.path, self.path])

    @unittest.skipUnless(sys.platform == "linux", "Linux /proc/self/fd 최종 경로 확인")
    def test_parent_replaced_by_symlink_with_same_final_inode(self):
        renamed = self.root / "renamed"
        open_file = os.open
        opened = []

        def redirect_parent(path, flags):
            self.folder.rename(renamed)
            self.folder.symlink_to(renamed, target_is_directory=True)
            fd = open_file(path, flags)
            opened.append(fd)
            return fd

        with patch.object(os, "open", side_effect=redirect_parent):
            self.assert_changed()
        self.assert_closed(opened[0])
