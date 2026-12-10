"""학습 폼의 제출 바이트, 노드 선택, 평가 진행과 결과 문구를 확인한다."""
import os
from pathlib import Path
import subprocess
import unittest

from checks.browser_env import browser_environment, browser_python
from checks.stage0_runtime import BASE_COPIES
from checks.stage6_test_paths import check_paths


@unittest.skipUnless(os.environ.get("ORBIT_STUDIO_BROWSER_PYTHON"), "브라우저 시험용 Python이 필요합니다.")
class EvaluationForms(unittest.TestCase):
    def run_forms(self, *base):
        check_paths()
        script = Path(__file__).with_name("training_form_cases.js")
        env = browser_environment()
        locate = "import pathlib,playwright;print(pathlib.Path(playwright.__file__).parent/'driver')"
        driver = Path(subprocess.check_output([browser_python(), "-B", "-c", locate], env=env, text=True).strip())
        node = driver / ("node.exe" if os.name == "nt" else "node")
        subprocess.run([node, "-", str(driver / "package"), "evaluation", *base], input=script.read_bytes(),
                       cwd=script.parent, env=env, timeout=120, check=True)

    def test_evaluation_and_placement(self):
        self.run_forms()

    def test_original_request_bytes(self):
        base = BASE_COPIES / "base-584ecf2/stage2_web/static"
        if not (base / "stage9-training.js").is_file():
            self.skipTest("584ecf2 학습 양식 기준 사본이 필요합니다.")
        self.run_forms(str(base))
