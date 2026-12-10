"""Windows에서 임시 결과 폴더와 ZIP을 최종 경로로 옮길 때의 재시도를 확인한다."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from stage2_web.configuration import build_config
from stage2_web.jobs import _publish_output, run_job


def windows_error(code):
    error = PermissionError("rename denied")
    error.winerror = code
    return error


class PublishOutputTest(unittest.TestCase):
    def test_retry_moves_the_original_output(self):
        real_rename = Path.rename
        for name, code in (("data", 5), ("results.zip", 32), ("data", 33)):
            with self.subTest(name=name, code=code), TemporaryDirectory() as temp:
                destination = Path(temp) / name
                source = Path(temp) / ".creating" / name
                source.parent.mkdir()
                if name == "data":
                    source.mkdir()
                    (source / "manifest.json").write_bytes(b"{}")
                else:
                    source.write_bytes(b"archive")

                def rename_after_lock(path, target):
                    if rename.call_count == 1:
                        raise windows_error(code)
                    return real_rename(path, target)

                with patch("stage2_web.jobs.sleep") as wait:
                    with patch.object(Path, "rename", autospec=True, side_effect=rename_after_lock) as rename:
                        _publish_output(source, destination)
                self.assertEqual(rename.call_count, 2)
                wait.assert_called_once()
                self.assertFalse(source.exists())
                output = destination / "manifest.json" if name == "data" else destination
                self.assertEqual(output.read_bytes(), b"{}" if name == "data" else b"archive")

    def test_persistent_lock_and_unrelated_error(self):
        with TemporaryDirectory() as temp:
            source = Path(temp) / "staging"
            source.mkdir()
            destination = Path(temp) / "data"
            for code in (5, 1314):
                error = windows_error(code)
                with self.subTest(code=code), patch.object(Path, "rename", side_effect=[error] * 32) as rename:
                    with patch("stage2_web.jobs.sleep") as wait, self.assertRaises(PermissionError) as raised:
                        _publish_output(source, destination)
                    self.assertIs(raised.exception, error)
                    if code == 5:
                        self.assertGreater(rename.call_count, 1)
                    else:
                        self.assertEqual(rename.call_count, 1)
                    self.assertEqual(wait.call_count, rename.call_count - 1)
                self.assertTrue(source.is_dir())
                self.assertFalse(destination.exists())

    def test_existing_output_is_preserved(self):
        with TemporaryDirectory() as temp:
            source = Path(temp) / "staged.zip"
            destination = Path(temp) / "results.zip"
            source.write_bytes(b"new")
            destination.write_bytes(b"original")
            with patch("stage2_web.jobs.sleep") as wait, self.assertRaises(FileExistsError):
                _publish_output(source, destination)
            wait.assert_not_called()
            self.assertEqual(destination.read_bytes(), b"original")
            self.assertEqual(source.read_bytes(), b"new")

    def test_failed_data_move_rolls_back_archive(self):
        cfg = build_config({"truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1}, "duration_s": 2, "orbit_source": "elements", "stage3": {"enabled": False}})
        real_rename = Path.rename
        with TemporaryDirectory() as temp:
            directory = Path(temp)

            def block_data_move(source, target):
                if target == directory / "data":
                    self.assertTrue((directory / "results.zip").is_file())
                    raise windows_error(5)
                return real_rename(source, target)

            with patch.object(Path, "rename", block_data_move), patch("stage2_web.jobs.sleep"):
                with self.assertRaises(PermissionError) as raised:
                    run_job(directory, cfg, None, lambda stage, percent: None)
            self.assertEqual(raised.exception.winerror, 5)
            self.assertFalse((directory / "results.zip").exists())
            self.assertFalse((directory / "data").exists())
            self.assertFalse(any(directory.glob(".creating-*")))
