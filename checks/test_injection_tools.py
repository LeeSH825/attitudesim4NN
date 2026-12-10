"""전달 방식별 실행의 학습·평가·재개와 보고 기준을 검증한다."""

from argparse import Namespace
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from checks import compare_options_eval as evaluation
from checks.compare_options_eval import _method
from checks.compare_options_fixture import PROFILE, _dataset, make_runtime
from checks.compare_options_report import make_report
from checks.compare_options_smoke import _verify_models, smoke, write_report
from checks.stage0_runtime import BASE_COPIES
from srcs.datasets.metadata import write_json
from srcs.training.options import INJECTIONS
from stage2_web.stage9_checkpoints import inspect_checkpoint
from stage2_web.stage9_jobs import _settings


PROJECT = Path(__file__).resolve().parents[1]


class InjectionToolsTest(unittest.TestCase):
    def setUp(self):
        tmp = PROJECT / ".tmp"
        tmp.mkdir(exist_ok=True)
        scratch = TemporaryDirectory(dir=tmp, prefix="injection-tools-")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def test_default_request_matches_base(self):
        base = BASE_COPIES / "base-ee8906c"
        if not (base / "stage2_web" / "stage9_jobs.py").is_file():
            self.skipTest("기준 코드 사본이 필요합니다.")
        source = dict(kind="dataset", id="sample", label="합성 자료", profiles=[PROFILE],
                      train_windows=8, validation_windows=4, window_s=100, test_windows=1)
        request = dict(mode="frozen", features=True, profile=PROFILE, batch=4, threads=1,
                       cache_mib=128, pretrain_updates=3, passes=1, rounds=6, validate_every=3)
        script = """import json, sys
from stage2_web.stage9_jobs import _settings
request, source = json.load(sys.stdin)
sys.stdout.buffer.write(json.dumps(_settings(request, source)).encode("ascii"))
"""
        expected = subprocess.check_output([sys.executable, "-B", "-c", script], cwd=base,
                                           env=dict(os.environ, PYTHONPATH=""),
                                           input=json.dumps([request, source]).encode("ascii"))
        for explicit in ({}, {"injection": "film"}):
            self.assertEqual(json.dumps(_settings(dict(request, **explicit), source)).encode("ascii"), expected)

    def test_report_reference(self):
        root = self.root
        expected = {}
        for n, injection in enumerate((None, *INJECTIONS)):
            config = dict(sensor_nn=True, joint=False, features=injection is not None)
            options = dict(seed=11)
            if injection and injection != "film":
                config["injection"] = options["injection"] = injection
            label = "feature_sources=hidden" if injection else "특징 없음"
            if "injection" in options:
                label += ", injection=" + injection
            expected[label] = n
            folder = root / str(n)
            folder.mkdir()
            write_json(folder / "result.json", dict(state="complete", profile=PROFILE, method=_method(config),
                       options=options, fingerprint="x", manifest_sha256="m", split_sha256="s",
                       selection_sha256="v", checkpoint_sha256=str(n), output_sha256={},
                       window_ids=[1], missing_contact_metadata=[]))

        def epoch_data(folder, record):
            return {("split_err_deg", "initial"): {"epoch": float(folder.name)}}, [], 0, "bounds"

        with patch("checks.compare_options_report._epochs", side_effect=epoch_data):
            for reference, offset in (("features=false", 0), ("injection=film", 1), ("injection=attention", 4)):
                report = make_report(root, reference)
                self.assertFalse(report["omitted"])
                group, = report["groups"]
                self.assertEqual(group["method"], "frozen")
                table = group["tables"]["split_err_deg"]
                self.assertEqual({name: cells["initial"]["delta"] for name, cells in table.items()},
                                 {name: value - offset for name, value in expected.items()})

    def assert_evaluator_restoration(self, folder, args):
        restored = {}

        def capture(loader):
            def load(payload, **kwargs):
                self.assertIsInstance(payload, BytesIO)
                model = loader(payload, **kwargs)
                restored[loader.__name__] = model
                return model
            return load

        with patch.object(evaluation, "load_gain", capture(evaluation.load_gain)), \
                patch.object(evaluation, "load_sensor", capture(evaluation.load_sensor)):
            evaluation._evaluate(args, folder)
        # 워커가 파일·웹 로더를 비교한 같은 입력에 평가 로더의 모델을 넣는다.
        with patch("srcs.filters.split_gain.load_gain", return_value=restored["load_gain"]) as use_gain, \
                patch("srcs.sensors.calibration.load_sensor", return_value=restored["load_sensor"]) as use_sensor:
            _verify_models(folder, 1)
            use_gain.assert_called_once()
            use_sensor.assert_called_once()

    def test_workers_reload_evaluate_and_skip(self):
        out = Path(os.environ.get("INJECTION_SMOKE_OUT", self.root / "injection")).resolve()
        self.assertTrue(out.is_relative_to(PROJECT / ".tmp"))
        runtime = out.parent / "injection-runtime"
        manifest = next((runtime / "collections").glob("*/manifest.json"), None)
        if manifest:
            collection = json.loads(manifest.read_bytes())["id"]
        else:
            def windows(path, duration, splits, rotating, first):
                count = 4 if first else 8
                return _dataset(path, duration, [splits[0]] * count, rotating, 30 if first else 0)

            with patch("checks.compare_options_fixture._dataset", side_effect=windows):
                collection = make_runtime(runtime, duration=100)
        args = (runtime, collection, PROFILE, out)
        report = smoke(*args, suite="injection")
        self.assertEqual(report["valid_windows"], 4)
        sensor, *runs = report["results"]
        for row in report["results"]:
            for task in row["tasks"].values():
                self.assertEqual(task["state"], "complete", (row["case"], task))
        self.assertEqual(set(sensor["tasks"]), {"sensor", "eval_sensor"})
        sensor_dir = out / sensor["case"] / "sensor"
        sensor_request = json.loads((sensor_dir / "worker.json").read_bytes())["request"]
        self.assertEqual(sensor_request["pretrain_updates"], 3)
        self.assertEqual(len(runs), 2 * len(INJECTIONS))
        self.assertEqual({(r["injection"], tuple(r["feature_sources"])) for r in runs},
                         {(mode, (source,)) for mode in INJECTIONS for source in ("hidden", "oracle_vector")})
        for row in runs:
            case = out / row["case"]
            self.assertIn(row["injection"], row["case"])
            request = json.loads((case / "split" / "worker.json").read_bytes())["request"]
            self.assertEqual(request["pretrained_sha256"], sensor["tasks"]["sensor"]["checkpoint_sha256"])
            self.assertEqual(Path(request["pretrained"]), sensor_dir / "model" / "pretrain_selected.pt")
            self.assertEqual((request["batch"], request["rounds"], request["validate_every"], request["threads"]),
                             (4, 6, 3, 2))
            self.assertTrue(request["features"])
            self.assertEqual((request["mode"], request["warmup"]), ("frozen", 0))
            saved = json.loads(next((case / "eval_split").glob("model-*/result.json")).read_bytes())
            self.assertEqual(saved["options"]["injection"], row["injection"])
            if row["feature_sources"] == ["hidden"]:
                model = inspect_checkpoint(case / "split" / "model", identifier="model", web=False)
                label = {"film": "FiLM", "shift": "이동만", "gain_scale": "이득 배율", "attention": "어텐션",
                         "gain_sigmoid": "이득 0–1"}
                self.assertEqual(model.label, f"Split · 센서 고정 · {label[row['injection']]} (model)")
                eval_args = Namespace(runtime=runtime, out=case / "eval_split", collection=collection,
                                      dataset=None, max_windows=4)
                self.assert_evaluator_restoration(model.path.parent, eval_args)
            self.assertEqual(len(saved["agreement_window_ids"]), 2)
            self.assertLessEqual(saved["agreement_by_method_rad"]["split"], 1e-9)
        with patch("checks.compare_options_smoke._execute", side_effect=AssertionError("완료한 작업을 재실행함")), \
                redirect_stdout(StringIO()):
            again = smoke(*args, suite="injection")
        self.assertTrue(all(t["skipped"] for row in again["results"] for t in row["tasks"].values()))
        write_report(out, dict(report, resume_skipped=True))
        self.assertEqual(dict(report, resume_skipped=True), json.loads((out / "smoke.json").read_bytes()))
        self.assertEqual(len((out / "smoke.tsv").read_text(encoding="utf-8").splitlines()), 3 + 2 * len(runs))


if __name__ == "__main__":
    unittest.main()
