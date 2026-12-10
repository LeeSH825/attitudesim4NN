"""임시 생성 저장소에서 실측 등록, 합성 실현과 작업 수명주기를 확인한다."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, nullcontext
from time import monotonic, sleep
import unittest
from unittest.mock import patch

from checks.batch_fixtures import isolated_layout
from checks.test_gracefo_import import TEST_FILTER_NOISE, fixed_extract
from srcs.datasets.gracefo_import import _source_records, _write_bundle
from srcs.datasets.metadata import sha256_file, write_json
from srcs.sensors.profiles import GRACEFO_SATELLITES
from stage2_web.gracefo_jobs import register_measured, run_replay
from stage2_web.runs import RunStore, read_json


PROFILE = next(name for name, satellite in GRACEFO_SATELLITES.items() if satellite == "GF1")


def measured_fixture(layout, splits=("TRAIN", "VAL")):
    root = layout.state.parent / "extracted"
    fixed_extract(root, splits=splits)
    dest = layout.state.parent / "실측"
    _write_bundle(_source_records(root, "GF1"), dest, "GF1", TEST_FILTER_NOISE)
    return dest


def inputs(key):
    return dict(source_id=key, profile=PROFILE, seed=17, realizations=2, no_temperature_terms=False, disturbances="none")


def wait_batch(store, key):
    deadline = monotonic() + 90
    while monotonic() < deadline:
        result = store.batches.get(key)
        if result["status"] in ("done", "failed"):
            return result
        sleep(.05)
    raise AssertionError("시험 시간 안에 생성 작업이 끝나지 않았습니다.")


class GracefoJobs(unittest.TestCase):
    def test_fixed_test_role_is_locked_before_reading_window_files(self):
        from stage2_web import experiment_view
        from stage2_web.collections import CollectionConflictError
        with isolated_layout() as layout:
            root = layout.state.parent / "창 없는 목록"
            root.mkdir()
            manifest = {"schema": "bee-profile-data-v2", "records": [{"id": 3, "split": "TEST"}]}
            write_json(root / "manifest.json", manifest)
            member = dict(id="측정", split="TEST", windows=[{"id": 3}], manifest_sha256=sha256_file(root / "manifest.json"))
            spec = dict(collection_id="묶음", split="TEST", gyro_profile=PROFILE, mag_profile=PROFILE)
            with (patch.object(experiment_view, "get_collection", return_value={"members": [member]}),
                  patch.object(experiment_view, "open_dataset", return_value=nullcontext((root, manifest, {}))),
                  patch.object(experiment_view, "verified_input_file", side_effect=AssertionError("TEST 파일 접근"))):
                for read in (experiment_view.window_truth, experiment_view.window_gyro_reference, experiment_view.window_mag_reference):
                    with self.assertRaisesRegex(CollectionConflictError, "확정한 TEST"):
                        read(None, spec, "측정", 3)

    def test_register_checks_each_window_before_publication(self):
        with isolated_layout() as layout:
            source = measured_fixture(layout)
            key = register_measured(source, layout)
            dest = layout.jobs / key / "data/stage3"
            for p in source.rglob("*"):
                if p.is_file():
                    self.assertEqual(sha256_file(p), sha256_file(dest / p.relative_to(source)))
            (source / "windows/0002/truth.npz").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                register_measured(source, layout)
            self.assertEqual(list(layout.jobs.iterdir()), [dest.parents[1]])

    def test_job_validation_retry_identity_and_cancel(self):
        with isolated_layout() as layout:
            key = register_measured(measured_fixture(layout), layout)
            with closing(RunStore(layout.runtime, start=False, layout=layout)) as store:
                args = inputs(key)
                for update in ({"seed": None}, {"realizations": 0}, {"profile": "BNO086_RAW_REFERENCE"},
                               {"profile": next(n for n, s in GRACEFO_SATELLITES.items() if s == "GF2")}):
                    with self.assertRaises(ValueError):
                        store.batches.create({**args, **update}, replay=True)
                args["request_id"] = "a" * 32
                with ThreadPoolExecutor(max_workers=2) as workers:
                    copies = list(workers.map(lambda _: store.batches.create(args, replay=True), range(2)))
                record = copies[0]
                self.assertEqual(copies[1]["id"], record["id"])
                self.assertEqual(len(store.batches.records), 1)
                with self.assertRaisesRegex(ValueError, "다른 생성 설정"):
                    store.batches.create({**args, "seed": 19}, replay=True)
                store.batches._advance(record["id"])
                result = store.batches.transition(record["id"], "cancel")
                self.assertEqual(store.get(result["jobs"][0]["id"])["status"], "failed")
                self.assertEqual((result["status"], result["jobs"][1]["id"]), ("cancelled", None))

    def test_running_cancel_does_not_publish_partial_files(self):
        from srcs.datasets import gracefo_synth
        with isolated_layout() as layout:
            key = register_measured(measured_fixture(layout), layout)
            with closing(RunStore(layout.runtime, start=False, layout=layout)) as store:
                batch = store.batches.create(inputs(key), replay=True)["id"]
                store.batches._advance(batch)
                member = store.batches.get(batch)["jobs"][0]["id"]
                folder = layout.jobs / member
                with ExitStack() as resources:
                    store._begin(member, resources)
                    original_write = gracefo_synth._write_window

                    def cancel_after_window(*args):
                        result = original_write(*args)
                        store.batches.transition(batch, "cancel")
                        return result

                    with patch.object(gracefo_synth, "_write_window", side_effect=cancel_after_window) as step:
                        with self.assertRaisesRegex(ValueError, "취소"):
                            run_replay(folder, read_json(folder / "request.json"), lambda *progress: None)
                        self.assertEqual(step.call_count, 1)
                self.assertFalse((folder / "data").exists())
                self.assertFalse((folder / "results.zip").exists())

    def test_damaged_preparation_input_only_reports_test_window_and_item(self):
        import traceback
        import numpy as np
        from checks.test_gracefo_test_evaluation import fixture

        marker = "비공개-고정자료-오류값"
        with isolated_layout() as layout:
            key = fixture(layout)
            source = layout.jobs / key / "data/stage3"
            manifest = read_json(source / "manifest.json")
            row = next(r for r in manifest["records"] if r["split"] == "TEST")
            receipt = (source / row["truth"]).with_name("receipt.json")
            original = receipt.read_bytes()
            receipt.write_bytes(marker.encode("utf-8"))
            try:
                register_measured(source, layout)
            except ValueError as exc:
                self.assertEqual(str(exc), f"TEST 창 {row['id']}의 receipt.json 항목을 확인하세요.")
                self.assertNotIn(marker, "".join(traceback.format_exception(exc)))
            else:
                self.fail("잘못된 TEST 영수증이 등록됐습니다.")
            receipt.write_bytes(original)
            # TRAIN 사본에서 합성에 필요한 TEST 입력 하나만 손상시킨다.
            train = next(r for r in manifest["records"] if r["split"] == "TRAIN")
            with np.load(source / train["truth"], allow_pickle=False) as truth:
                arrays = dict(truth)
            arrays["gyro_true_rad_s"] = np.full(arrays["gyro_true_rad_s"].shape, marker)
            np.savez_compressed(source / row["truth"], **arrays)
            row["truth_sha256"] = sha256_file(source / row["truth"])
            write_json(receipt, row)
            write_json(source / "manifest.json", manifest)
            with closing(RunStore(layout.runtime, layout=layout)) as store:
                batch = store.batches.create(dict(inputs(key), realizations=1), replay=True)["id"]
                result = wait_batch(store, batch)
                self.assertEqual(result["status"], "failed")
                message = f"TEST 창 {row['id']}의 gyro_true_rad_s 항목을 확인하세요."
                self.assertIn(message, result["error"])
                self.assertNotIn(marker, result["error"])
                directory = layout.jobs / result["jobs"][0]["id"]
                log = (directory / "worker.log").read_bytes()
                self.assertNotIn(marker.encode("utf-8"), log)
                self.assertFalse((directory / "data").exists())

    def test_two_realizations_in_generation_queue(self):
        with isolated_layout() as layout:
            source = measured_fixture(layout, splits=("TRAIN", "VAL", "TEST"))
            key = register_measured(source, layout)
            with closing(RunStore(layout.runtime, layout=layout)) as store:
                original = layout.jobs / key / "data/stage3/windows/0002/field_reference.npz"
                saved = original.read_bytes()
                original.write_bytes(b"")
                batch = store.batches.create(inputs(key), replay=True)["id"]
                failure = wait_batch(store, batch)
                self.assertEqual(failure["status"], "failed")
                self.assertIn("SHA-256", failure["error"])
                self.assertFalse((layout.jobs / failure["jobs"][0]["id"] / "data").exists())
                original.write_bytes(saved)
                store.batches.transition(batch, "retry")
                result = wait_batch(store, batch)
                self.assertEqual(result["status"], "done", result.get("error"))
                self.assertIsNone(result["collection_id"])
                samples = []
                for number, job in enumerate(result["jobs"], 1):
                    self.assertEqual(job["sensor_seed"], 17)
                    root = layout.jobs / job["id"] / "data/stage3"
                    doc = read_json(root / "manifest.json")
                    self.assertEqual((doc["realization"], doc["seed"], doc["data_kind"]), (number, 17, "합성"))
                    self.assertEqual((root / "split_lock.json").read_bytes(), (source / "split_lock.json").read_bytes())
                    samples.append(doc["records"][0]["profiles"][PROFILE]["sha256"])
                self.assertNotEqual(*samples)
                from stage2_web.collections import create_collection, verify_member
                from stage2_web.gracefo_pairs import pair_choices
                name = "같은 VALID 창"
                version = create_collection(store, dict(name=name, dataset_ids=[key, result["jobs"][0]["id"]],
                                            ratios=dict(TRAIN=0, VALID=100, TEST=0)))
                self.assertEqual(version["counts"]["VALID"]["windows"], 2)
                self.assertTrue(all([w["id"] for w in m["windows"]] == [2] for m in version["members"]))
                version_train = create_collection(store, dict(name="같은 TRAIN 창", dataset_ids=[key],
                                                  ratios=dict(TRAIN=100, VALID=0, TEST=0)))
                self.assertEqual([w["id"] for w in version_train["members"][0]["windows"]], [1])
                original = next(m for m in version["members"] if m["id"] == key)
                folder = layout.jobs / key / "data/stage3"
                doc = read_json(folder / "manifest.json")
                bad = dict(original, windows=[{"id": 1}])
                with self.assertRaisesRegex(ValueError, "고정 분할"):
                    verify_member({"members": [bad]}, key, doc, folder, split="VALID")
                test = create_collection(store, dict(name="같은 TEST 창", dataset_ids=[key, result["jobs"][0]["id"]],
                                                     ratios=dict(TRAIN=0, VALID=0, TEST=100)))
                spec = {"id": "test", "name": name, "collection_id": test["id"], "split": "TEST",
                        "conditions": [dict(id="raw", label="원시 MEKF", config=dict(initial="direct", baseline="mekf"))]}
                with (patch.object(store.experiments, "list", return_value=[spec]),
                      patch.object(store.experiments, "get", return_value=spec)):
                    self.assertEqual({choice["kind"] for choice in pair_choices(store)["choices"]}, {"실측", "합성"})
