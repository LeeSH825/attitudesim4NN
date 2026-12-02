"""기존 브라우저 시험 런타임으로 보정 옵션 폼의 요청을 확인한다."""

import os
from pathlib import Path
import shutil
import subprocess
import unittest

from checks.browser_env import browser_environment, browser_python
from checks.stage6_test_paths import check_paths


class TrainingFormsBrowser(unittest.TestCase):
    def test_requests_and_remote_confirmation(self):
        check_paths()
        script = Path(__file__).with_name("training_form_cases.js")
        try:
            python = browser_python()
        except RuntimeError:
            env = os.environ.copy()
            node = shutil.which("node") or shutil.which("nodejs")
            if not node:
                self.skipTest("브라우저 시험에는 Playwright와 Chromium이 필요합니다.")
            package = "playwright"
        else:
            env = browser_environment()
            locate = "import pathlib, playwright; print(pathlib.Path(playwright.__file__).parent / 'driver')"
            driver = Path(subprocess.check_output([python, "-B", "-c", locate], env=env, text=True).strip())
            node = driver / ("node.exe" if os.name == "nt" else "node")
            package = str(driver / "package")
        subprocess.run([node, "-", package], input=script.read_bytes(), cwd=script.parent,
                       env=env, timeout=100, check=True)


if __name__ == "__main__":
    unittest.main()
