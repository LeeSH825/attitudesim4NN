"""3단계 데이터의 생성기 출처와 분할 기준 시각이 누락되는 회귀를 검사한다."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from srcs.datasets import write_dataset
from srcs.datasets.metadata import sensor_source_hashes


class DatasetProvenanceTest(unittest.TestCase):
    def test_generator_includes_names_and_contents_in_filename_order(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            # 파일명 정렬 순서와 반대로 만들고, simulation 이외의 파일도 결과를 바꾸는지 확인한다.
            (root / "simulation.py").write_bytes(b"stream")
            response = root / "response.py"
            response.write_bytes(b"equation")
            digest, files = sensor_source_hashes(root)
            self.assertEqual(list(files), ["srcs/sensors/response.py", "srcs/sensors/simulation.py"])
            lines = (f"{sha256(b'equation').hexdigest()}  srcs/sensors/response.py\n"
                     f"{sha256(b'stream').hexdigest()}  srcs/sensors/simulation.py\n")
            self.assertEqual(digest, sha256(lines.encode("utf-8")).hexdigest())
            response.write_bytes(b"new equation")
            updated = sensor_source_hashes(root)[0]
            self.assertNotEqual(updated, digest)
            response.rename(root / "model.py")
            self.assertNotEqual(sensor_source_hashes(root)[0], updated)

    def test_direct_write_requires_epoch_with_offset(self):
        with TemporaryDirectory() as temp:
            dest = Path(temp) / "dataset"
            with self.assertRaisesRegex(TypeError, "epoch_utc"):
                write_dataset(dest, {}, 600, receipt_s=[])
            for epoch in (None, "2026-10-09T02:03:38"):
                with self.subTest(epoch=epoch), self.assertRaises(ValueError):
                    write_dataset(dest, {}, 600, receipt_s=[], epoch_utc=epoch)
            self.assertFalse(dest.exists())
