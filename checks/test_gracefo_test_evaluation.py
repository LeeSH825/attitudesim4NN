"""시험 전용 고정 분할로 TEST 평가의 개봉 기록과 일반 경로 잠금을 확인한다."""

from contextlib import closing, contextmanager
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
from shutil import copyfile
import sys
import unittest
from unittest.mock import patch

from checks.batch_fixtures import isolated_layout, serve
from checks.test_gracefo_import import PROFILE, TEST_FILTER_NOISE, fixed_extract
from srcs.datasets.gracefo_import import _source_records, _write_bundle
from srcs.datasets.metadata import sha256_file, write_json
from srcs.training.data import TrainingData
from srcs.training.runner import train
from stage2_web.gracefo_jobs import register_measured
from stage2_web.runs import RunStore


ENDPOINT = "/api/stage9/test-evaluations"
MODEL = "a" * 32


def fixture(layout):
    import torch
    torch.set_num_threads(1)
    source = layout.state / "기능_시험_원본"
    fixed_extract(source)
    folder = source / "GF1"
    for i, split, origin in ((3, "VAL", 2), (4, "TEST", 1)):
        path = folder / f"{origin:04d}.npz"
        copyfile(path, folder / f"{i:04d}.npz")
        row = json.loads(path.with_suffix(".json").read_bytes())
        delta = (i - origin) * (row["end_s"] - row["start_s"])
        stamp = datetime.fromisoformat(row["t0_utc"]) + timedelta(seconds=delta)
        row.update(id=i, split=split, window_name=f"시험-{i}", satellite_window_name=f"C-시험-{i}",
                   t0_gps=row["t0_gps"] + delta, t0_utc=stamp.isoformat(),
                   start_s=row["start_s"] + delta, end_s=row["end_s"] + delta)
        write_json(folder / f"{i:04d}.json", row)
    report_file = source / "extraction.json"
    report = json.loads(report_file.read_bytes())
    write_json(report_file, dict(report, windows={"GF1": {"TRAIN": 1, "VAL": 2, "TEST": 1}}))
    bundle = layout.state / "기능_시험_실측"
    _write_bundle(_source_records(source, "GF1"), bundle, "GF1", TEST_FILTER_NOISE)
    return register_measured(bundle, layout)


def trained(layout, dataset):
    root = layout.jobs / dataset / "data/stage3"
    output = layout.runs / "web_stage9" / MODEL
    options = dict(start="nominal", gyro_cnn_scale_deg_s=[.0002] * 3, attitude_scale_deg=.2,
                   initial_state=dict(attitude_std_deg=[.065, .027, .01], bias_rad_s=[0., 0., 0.],
                                      bias_std_rad_s=1e-6, qb_rad2_s3=0.))
    train(TrainingData(root, PROFILE, cache_mib=0), output, sensor_nn=False, rounds=1, batch=1, threads=1,
          warmup=0, validate_every=1, options=options)
    write_json(output / "web_result.json", {"state": "done", "name": "TEST 개봉 시험 모델"})
    return dict(run_id="web_stage9/" + MODEL, checkpoint_sha256=sha256_file(output / "best.pt"))


@contextmanager
def watch_opens(folder):
    opened = []
    active = True
    prefix = str(folder.resolve()).casefold() + os.sep
    def audit(event, args):
        if active and event == "open" and isinstance(args[0], str) and args[0].casefold().startswith(prefix):
            opened.append(args[0])
    sys.addaudithook(audit)
    try:
        yield opened
    finally:
        active = False


class GracefoTestEvaluation(unittest.TestCase):
    def test_synthetic_bundle_keeps_its_own_opening_record(self):
        from checks.batch_fixtures import job
        from srcs.datasets.gracefo_synth import synthesize_gracefo
        from srcs.sensors.profiles import GRACEFO_SATELLITES
        with isolated_layout() as layout:
            measured = fixture(layout)
            run = trained(layout, measured)
            source = layout.jobs / measured / "data/stage3"
            replay = job(layout, "b" * 32)
            root = layout.jobs / replay / "data/stage3"
            profile = next(name for name, satellite in GRACEFO_SATELLITES.items() if satellite == "GF1")
            synthesize_gracefo(source, root, profile=profile, seed=11, realization=1, no_temperature_terms=False)
            with closing(RunStore(layout.runtime, start=False, layout=layout)) as store, serve(store) as service:
                with watch_opens(root / "windows/0004") as opens:
                    request = dict(**run, dataset_id=replay, manifest_sha256=sha256_file(root / "manifest.json"))
                    self.assertFalse(opens)
                    code, result = service.request("POST", ENDPOINT, request)
                    self.assertEqual(code, 200, result)
                    self.assertTrue(opens)
                self.assertEqual(result["profile"], profile)
                for key, count in ((measured, 0), (replay, 1)):
                    code, entry = service.request("GET", ENDPOINT + "?dataset_id=" + key)
                    self.assertEqual(code, 200)
                    self.assertEqual(len(entry["openings"]), count)

    def test_explicit_opening_and_isolation(self):
        from stage2_web.filter_data import prepare_window
        from stage2_web.stage9_sources import observation_count
        from stage2_web.valid_evaluation import _measure
        from srcs.filters.split_gain import load_gain
        with isolated_layout() as layout:
            dataset = fixture(layout)
            root = layout.jobs / dataset / "data/stage3"
            manifest = json.loads((root / "manifest.json").read_bytes())
            test_folder = root / "windows/0004"
            with watch_opens(test_folder) as opened:
                run = trained(layout, dataset)
                ds = TrainingData(root, PROFILE, cache_mib=0)
                for read in (ds.window, ds.measurements, lambda i: observation_count(root, manifest, [i]),
                             lambda i: prepare_window(root, manifest, PROFILE, i)):
                    with self.assertRaises(PermissionError):
                        read(4)
                dest = layout.state / "독립_VALID"
                dest.mkdir()
                gain = load_gain(layout.runs / "web_stage9" / MODEL / "best.pt")
                rows = {r["id"]: dict(dataset_id=dataset, epoch_utc=r["t0_utc"]) for r in manifest["records"]}
                _measure(ds, ds.ids("VALID"), rows, gain=gain, sensor=None, norm=None, folder=dest, start="direct")
                self.assertEqual(opened, [])
                with closing(RunStore(layout.runtime, start=False, layout=layout)) as store, serve(store) as service:
                    status, before = service.request("GET", ENDPOINT + "?dataset_id=" + dataset)
                    self.assertEqual(status, 200, before)
                    self.assertEqual(before["openings"], [])
                    request = dict(**run, dataset_id=dataset, manifest_sha256=before["manifest_sha256"])
                    for value in ({"confirm_test": False}, {"confirm_test": True}):
                        code, error = service.request("POST", ENDPOINT, {**request, **value})
                        self.assertEqual(code, 400)
                        self.assertIn("개봉 확인", error["error"])
                    for path in ("/api/stage9/evaluations", "/api/stage9/jobs", "/api/filter/run"):
                        code, error = service.request("POST", path, dict(confirm_test=True))
                        self.assertEqual(code, 400)
                        self.assertIn("개봉 확인", error["error"])
                    self.assertFalse(opened)
                    for key in ("checkpoint_sha256", "manifest_sha256"):
                        code, _ = service.request("POST", ENDPOINT, {**request, key: "e" * 64})
                        self.assertEqual(code, 400)
                    self.assertFalse(opened)
                    journal = layout.runtime / "test-evaluations/openings.jsonl"
                    self.assertFalse(journal.exists())
                    code, result = service.request("POST", ENDPOINT, request)
                    self.assertEqual(code, 200, result)
                    self.assertTrue(opened)
                    self.assertEqual(result["split"], "TEST")
                    self.assertEqual(service.request("GET", ENDPOINT + "/" + result["id"]), (200, result))
                    self.assertEqual(result["window_ids"], [4])
                    # 화면 응답에는 이 PC의 절대 경로(result_path)를 싣지 않는다. 저장 파일에는 남는다.
                    self.assertNotIn("result_path", result)
                    result_path = layout.runtime / "test-evaluations" / result["id"] / "result.json"
                    saved = json.loads(result_path.read_bytes())
                    self.assertEqual(Path(saved.pop("result_path")), result_path)
                    self.assertEqual(saved, result)
                    self.assertEqual(sha256_file(result_path.parent / "attitude.npz"), result["output_sha256"]["attitude.npz"])
                    self.assertFalse((layout.runs / "web_stage9" / MODEL / "evaluation").exists())
                    opened_after_evaluation = opened.copy()
                    for read in (ds.window, lambda i: prepare_window(root, manifest, PROFILE, i)):
                        with self.assertRaises(PermissionError):
                            read(4)
                    self.assertEqual(opened, opened_after_evaluation)
                    first = journal.read_bytes()
                    self.assertEqual(json.loads(first)["checkpoint_sha256"], request["checkpoint_sha256"])
                    with patch("stage2_web.valid_evaluation._measure", side_effect=ValueError("시험용 중단")):
                        status, _ = service.request("POST", ENDPOINT, request)
                        self.assertEqual(status, 400)
                    self.assertTrue(journal.read_bytes().startswith(first))
                    status, details = service.request("GET", "/api/filter/datasets/" + dataset)
                    self.assertEqual(status, 200, details)
                    history = details["gracefo"]["test_openings"]
                    self.assertEqual(len(history), 2)
                    self.assertNotEqual(history[0]["id"], history[1]["id"])
                    self.assertNotIn("result_path", history[-1])
                    failed = layout.runtime / "test-evaluations" / history[-1]["id"] / "result.json"
                    self.assertEqual(json.loads(failed.read_bytes())["state"], "failed")
