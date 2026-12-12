"""원본 PC와 노드 평가의 배열, 등록, 대체 계산을 실제 작은 체크포인트로 대조한다."""

from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

from checks.batch_fixtures import isolated_layout
from checks.remote_test_equivalence import NODE, REPO
from checks.test_gracefo_test_evaluation import MODEL, fixture, trained
from srcs.datasets.collection_split import fingerprint
from srcs.datasets.metadata import sha256_file
from stage2_web import heldout_evaluation as heldout
from stage2_web.cluster import artifacts, imports
from stage2_web.runs import RunStore, read_json, write_json


class RemoteTestOriginCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = cls.enterClassContext(isolated_layout())
        cls.dataset = fixture(cls.layout)
        cls.selected = trained(cls.layout, cls.dataset)
        cls.model = cls.layout.runs / "web_stage9" / MODEL
        dataset = cls.layout.jobs / cls.dataset / "data/stage3"
        output = cls.layout.state / "comparison"
        command = [sys.executable, "-B", "-m", "checks.remote_test_equivalence",
                   str(dataset), str(cls.model), str(output)]
        report = subprocess.check_output(command, cwd=REPO)
        cls.report = json.loads(report)
        cls.remote = Path(cls.report["node_result"]).parent
        cls.store = RunStore(cls.layout.runtime, start=False, layout=cls.layout)
        cls.addClassCleanup(cls.store.close)

    def test_bitwise_arrays_and_report(self):
        report = self.report
        self.assertGreater(report["arrays"], 0)
        self.assertEqual(report["windows"], 1)
        self.assertIn("attitude.npz", report["files"])
        self.assertEqual(report["max_difference"], 0)
        result = read_json(self.remote / "result.json")
        author = result["evaluated_by"]
        self.assertEqual(set(author), {"node_id", "app_version", "numpy", "torch", "threads", "seconds"})
        self.assertEqual(author["node_id"], NODE)
        self.assertEqual(author["threads"], read_json(Path(report["local_result"]))["threads"])
        self.assertGreater(author["seconds"], 0)
        print(f"TEST 계산 출력(result.json과 npz) {report['result_bytes']} bytes, 배열 {report['arrays']}개, 최대 차이 0")

    def test_local_result_matches_8266fca(self):
        baseline = REPO / ".tmp/base-8266fca"
        dataset = self.layout.jobs / self.dataset / "data/stage3"
        command = [sys.executable, "-B", "-m", "checks.remote_test_equivalence", str(dataset), str(self.model),
                   str(self.layout.state / "baseline-test")]
        reference = json.loads(subprocess.check_output(command, cwd=baseline, env=dict(os.environ, PYTHONPATH="")))
        current_path = Path(self.report["local_result"])
        old_path = Path(reference["local_result"])
        current, previous = read_json(current_path), read_json(old_path)
        for field in ("members", "rms_deg", "split_rms_deg", "mekf_rms_deg", "window_ids",
                      "member_manifests", "windows", "profile", "noise_by_dataset"):
            self.assertEqual(current.get(field), previous.get(field), field)
        files = self.report["files"]
        self.assertEqual(files, reference["files"])
        self.assertIn("attitude.npz", files)
        for name in files:
            self.assertEqual((current_path.parent / name).read_bytes(), (old_path.parent / name).read_bytes(), name)

    def _runtime(self, case, state=None):
        model = sha256(case.encode()).hexdigest()
        local = imports.local_run_id(model)
        folder = self.layout.runs / local
        shutil.copytree(self.model, folder)
        self.assertFalse((folder / "test-evaluation.json").exists())
        cfg = read_json(folder / "config.json")
        write_json(folder / "config.json", dict(cfg, run_settings={}))
        info = dict(source="cluster_cache", origin=dict(node_id=NODE, run_id="web_stage9/" + MODEL))
        alias = dict(kind="training", origin_node_id=NODE, local_id=MODEL, scope="training",
                     summary={"test_evaluation": state} if state else {})
        def action(name, body):
            return {"jobs": []} if name == "list_jobs" else {"assets": [{"aliases": [alias]}]}

        rt = SimpleNamespace(training=self.store.training, action=action,
                             cache=SimpleNamespace(lease=lambda *_: nullcontext((folder, info, {}))))
        return rt, model, local, folder

    def test_failure_cancel_and_absent_asset_fall_back(self):
        for state, reason in (("failed", "node_failed"), ("skipped", "node_cancelled"), (None, "no_result")):
            with self.subTest(state=state):
                rt, model, local, folder = self._runtime(reason, state)
                with patch.object(imports, "_latest_evaluation", return_value=None):
                    imports._receive_test(rt, dict(asset_id=model, kind="training_result"), dict(local_id=local))
                marker = read_json(folder / "test-evaluation.json")
                self.assertEqual((marker["state"], marker["fallback"]["reason"]), ("complete", reason))
                self.assertEqual(read_json(Path(marker["result_path"]))["fallback"], marker["fallback"])

    def test_failure_without_original_records_reason(self):
        for state, reason in (("failed", "node_failed"), ("skipped", "node_cancelled"), (None, "no_result")):
            with self.subTest(reason=reason):
                rt, model, local, folder = self._runtime("missing-original-" + reason, state)
                with (patch.object(heldout, "dataset_candidates", return_value=[]),
                      patch.object(heldout, "_calculate", side_effect=AssertionError("예기치 않은 대체 계산")),
                      patch.object(imports, "_latest_evaluation", return_value=None)):
                    imports._receive_test(rt, dict(asset_id=model, kind="training_result"), dict(local_id=local))
                marker = read_json(folder / "test-evaluation.json")
                self.assertEqual((marker["state"], marker["fallback"]["reason"]), ("failed", reason))
                self.assertTrue(marker["fallback"]["detail"])
                self.assertEqual(marker["error"], "이 PC에 원본 데이터가 없어 TEST를 계산할 수 없습니다.")
                self.assertEqual(marker["checkpoint_sha256"], self.selected["checkpoint_sha256"])
                with (patch.object(heldout, "dataset_candidates", return_value=[]),
                      self.assertRaisesRegex(ValueError, "이 PC에 원본 데이터가 없어")):
                    heldout.evaluate_run(rt.training, local, marker["checkpoint_sha256"])
                self.assertEqual(read_json(folder / "test-evaluation.json"), marker)

    def test_invalid_summary_transfer_without_original(self):
        for failed in (dict(state="failed"), dict(state="transferring", transfer_state="failed")):
            with self.subTest(state=failed["state"]):
                rt, model, local, folder = self._runtime("failed-wire-" + failed["state"])
                with (patch.object(heldout, "dataset_candidates", return_value=[]),
                      patch.object(heldout, "_calculate", side_effect=AssertionError("예기치 않은 대체 계산")),
                      patch.object(imports, "_latest_evaluation", return_value="d" * 64),
                      patch.object(imports, "_bring", return_value=dict(failed, reason="hash_mismatch")),
                      patch.object(imports, "_accept_test", side_effect=AssertionError("거부된 요약 등록"))):
                    status = imports._receive_test(rt, dict(asset_id=model, kind="training_result"), dict(local_id=local))
                self.assertIsNone(status)
                marker = read_json(folder / "test-evaluation.json")
                self.assertEqual((marker["state"], marker["fallback"]["reason"]), ("failed", "rejected"))
                self.assertIn("SHA-256", marker["fallback"]["detail"])
                self.assertEqual(marker["error"], "이 PC에 원본 데이터가 없어 TEST를 계산할 수 없습니다.")

    def test_confirmed_original_job_without_test_is_evaluated_normally(self):
        from urllib.parse import parse_qs

        for case in ("single", "group", "requested", "unknown"):
            with self.subTest(case=case):
                rt, model, local, folder = self._runtime("original-job-" + case)
                inputs = dict(source="a" * 64)
                if case == "requested":
                    inputs["test_windows"] = "b" * 64
                run = dict(result_asset_id=model if case != "unknown" else "c" * 64)
                if case == "group":
                    job = dict(kind="train_group", result=dict(node_id=NODE, local_id="d" * 32,
                               children=[dict(run, local_id=MODEL)], assets=inputs))
                else:
                    job = dict(kind="train_single", result=dict(node_id=NODE, local_id=MODEL, run=run, assets=inputs))
                other = dict(kind="train_single", result=dict(node_id=NODE, local_id="e" * 32,
                             run=dict(result_asset_id=model), assets=dict(source="a" * 64)))
                catalog = rt.action

                def action(name, body):
                    if name == "catalog":
                        return catalog(name, body)
                    self.assertEqual(name, "list_jobs")
                    query = parse_qs(body["query"])
                    self.assertEqual(query["target"], [NODE])
                    return (dict(jobs=[job], next_cursor=None) if "cursor" in query
                            else dict(jobs=[other], next_cursor="8"))

                rt.action = action
                other_result = "f" * 64 if case in ("single", "group") else None
                with patch.object(imports, "_latest_evaluation", return_value=other_result) as lookup, patch.object(
                        heldout, "returned_model", wraps=heldout.returned_model) as returned:
                    imports._receive_test(rt, dict(asset_id=model, kind="training_result"), dict(local_id=local))
                marker = read_json(folder / "test-evaluation.json")
                result = read_json(Path(marker["result_path"]))
                self.assertEqual(marker["state"], "complete")
                if case in ("single", "group"):
                    lookup.assert_not_called()
                    returned.assert_called_once_with(rt, local, fallback=None)
                    self.assertNotIn("fallback", marker)
                    self.assertNotIn("fallback", result)
                else:
                    lookup.assert_called_once_with(rt, model, "test_evaluation_result")
                    self.assertEqual(marker["fallback"]["reason"], "no_result")
                    self.assertEqual(result["fallback"], marker["fallback"])

    def test_cached_model_without_catalog_read_permission(self):
        from stage2_web.cluster.errors import ClusterError

        rt, model, local, folder = self._runtime("catalog-denied")
        rt.agent = SimpleNamespace(store=SimpleNamespace(read=lambda: dict(permissions=[])))
        imported = dict(state="imported", local_id=local, kind="training_result")
        with patch.object(rt, "action", side_effect=ClusterError("permission_denied", 403)), patch.object(
                imports, "_bring", return_value=imported) as bring:
            self.assertEqual(imports.bring(rt, dict(asset_id=model, kind="training_result")), imported)
        bring.assert_called_once()
        marker = read_json(folder / "test-evaluation.json")
        self.assertEqual((marker["state"], marker["fallback"]["reason"]), ("complete", "no_result"))

    def _asset(self, root, model):
        files = [dict(path=p.relative_to(root).as_posix(), bytes=p.stat().st_size, sha256=sha256_file(p))
                 for p in root.rglob("*") if p.is_file()]
        return artifacts.asset_manifest("test_evaluation_result", artifacts.TEST_RESULT,
                                        files, {"training_result": model})

    def _summary_copy(self, name):
        root = self.layout.state / name
        root.mkdir()
        shutil.copyfile(self.remote / "result.json", root / "result.json")
        shutil.copytree(self.remote / "identity", root / "identity")
        return root

    def _collection_summary(self, root, doc, source):
        identity = root / "identity"
        manifest = read_json(identity / "manifest.json")
        windows = [dict(id=r["id"], start_s=r["start_s"], end_s=r["end_s"])
                   for r in manifest["records"] if r["split"] == "TEST"]
        collection = dict(id="d" * 32, preview_token="a" * 64, schema="scenario-collection-v1",
                          name="시험 묶음", members=[])
        members = []
        for index, key in enumerate(("first", "second")):
            folder = identity / "members" / key
            folder.mkdir(parents=True)
            for name in ("manifest.json", "split_lock.json"):
                shutil.copyfile(identity / name, folder / name)
            protocol = self.layout.jobs / self.dataset / "data/stage3/protocol.json"
            if protocol.is_file():
                shutil.copyfile(protocol, folder / "protocol.json")
            collection["members"].append(dict(id=key, split="TEST", epoch_utc=None, windows=windows,
                                               manifest_sha256=source["manifest_sha256"],
                                               split_sha256=source["split_sha256"],
                                               protocol_sha256=sha256_file(protocol) if protocol.is_file() else None))
            members.append(dict(doc["members"][0], directory=f"member-{index}", dataset_id=key))
        for name in ("manifest.json", "split_lock.json"):
            (identity / name).unlink()
        write_json(identity / "collection.json", collection)
        doc.update(dataset_id=collection["id"], members=members, windows=2 * len(windows),
                   manifest_sha256=sha256_file(identity / "collection.json"), window_ids=doc["window_ids"] * 2,
                   member_manifests={m["dataset_id"]: source["manifest_sha256"] for m in members},
                   noise_by_dataset={m["dataset_id"]: doc["profile_sigmas"] for m in members}, source_kind="collection")
        for name in ("output_sha256", "directory", "split_sha256", "profile_sigmas"):
            doc.pop(name, None)
        source.update(kind="collection", origin_local_id=collection["id"], manifest_sha256=None, split_sha256=None,
                      fingerprint=fingerprint([collection["id"], collection["preview_token"]]))

    def _frozen_fixture(self, name, kind):
        root = self._summary_copy(name)
        doc = read_json(root / "result.json")
        doc["id"] = uuid4().hex
        source = dict(kind=kind, origin_local_id=doc["dataset_id"], manifest_sha256=doc["manifest_sha256"],
                      split_sha256=doc["split_sha256"])
        source["fingerprint"] = fingerprint([source["manifest_sha256"], source["split_sha256"]])
        if kind == "collection":
            self._collection_summary(root, doc, source)
        return root, doc, source

    def _pin_windows(self, root, kind):
        identity = root / "identity"
        filename = "test_windows.asset.json"
        dataset_files = artifacts.read_asset_manifest((self.remote / "identity" / filename).read_bytes())["files"]
        rows, schema = dataset_files, artifacts.TEST_DATASET
        if kind == "collection":
            rows, schema = [dict(path="collection.json")], artifacts.TEST_COLLECTION
            for member in read_json(identity / "collection.json")["members"]:
                if member["split"] == "TEST":
                    rows.extend(dict(row, path=f"members/{member['id']}/{row['path']}") for row in dataset_files)
        # 배열·영수증은 실제 시험 워커 입력의 선언을 쓰고 신원 항목은 이 작업에서 고정한 바이트를 쓴다.
        for row in rows:
            path = identity / row["path"]
            if path.is_file():
                row.update(bytes=path.stat().st_size, sha256=sha256_file(path))
        wire = artifacts.asset_manifest("test_windows", schema, rows)
        (identity / filename).write_bytes(wire)
        return sha256(wire).hexdigest()

    def _receive_frozen(self, case, root, doc, source, test_windows, *, profile=None, missing_job=False):
        rt, model, local, folder = self._runtime(case)
        write_json(root / "result.json", doc)
        aid = self._result_cache(rt, model, root, self._asset(root, model))
        single = source["kind"] == "dataset"
        params = dict(source=source, training={})
        (params["training"] if single else params)["profile"] = profile or doc["profile"]
        spec = dict(kind="train_single" if single else "train_group", params=params,
                    inputs=dict(test_windows=test_windows, source="b" * 64), target_node_id=NODE)
        run = dict(local_id=MODEL, result_asset_id=model)
        result = dict(node_id=NODE, local_id=MODEL, assets=spec["inputs"])
        result["run" if single else "children"] = run if single else [run]
        job = dict(job_id="5" * 32, kind=spec["kind"], result=result)

        def action(name, body):
            if name == "list_jobs":
                return dict(jobs=[] if missing_job else [job])
            self.assertEqual(name, "jobs/" + job["job_id"])
            return dict(spec=spec)

        rt.action = action
        with (patch.object(heldout, "dataset_candidates", return_value=[]),
              patch.object(heldout, "_check_paths", side_effect=AssertionError("원본 창 경로 조회")),
              patch.object(heldout, "_calculate", side_effect=AssertionError("원본에서 다시 계산")),
              patch.object(imports, "_latest_evaluation", return_value=aid),
              patch.object(imports, "_bring", return_value=dict(state="imported"))):
            imports._receive_test(rt, dict(asset_id=model, kind="training_result"), dict(local_id=local))
        return read_json(folder / "test-evaluation.json")

    def test_frozen_identity_without_original(self):
        for kind in ("dataset", "collection"):
            reasons = dict(accepted=None, missing_job="조정자", checkpoint="체크포인트", manifest="manifest",
                           split="분할", windows="창 목록", noise="잡음", profile="프로파일", job_profile="프로파일")
            if kind == "collection":
                reasons.update(member_manifest="원본 센서 데이터", order="창 목록", fingerprint="지문",
                               protocol="프로토콜")
            for case, reason in reasons.items():
                with self.subTest(kind=kind, case=case):
                    key = "frozen-" + kind + "-" + case
                    root, doc, source = self._frozen_fixture(key, kind)
                    profile = doc["profile"]
                    if case == "checkpoint":
                        doc["checkpoint_sha256"] = "9" * 64
                    elif case == "manifest":
                        doc["manifest_sha256"] = "8" * 64
                    elif case == "split":
                        name = "split_lock.json" if kind == "dataset" else "members/first/split_lock.json"
                        with (root / "identity" / name).open("ab") as stream:
                            stream.write(b" ")
                    elif case == "member_manifest":
                        with (root / "identity/members/second/manifest.json").open("ab") as stream:
                            stream.write(b" ")
                    elif case == "protocol":
                        (root / "identity/members/second/protocol.json").write_bytes(b"{}")
                    elif case == "windows":
                        doc["window_ids"][0] += 1
                    elif case == "order":
                        doc["members"].reverse()
                        for n, part in enumerate(doc["members"]):
                            part["directory"] = f"member-{n}"
                    elif case == "noise":
                        doc["noise_by_dataset"] = {}
                    elif case == "profile":
                        doc["profile"] += "-other"
                    elif case == "job_profile":
                        profile += "-other"
                    elif case == "fingerprint":
                        source["fingerprint"] = "f" * 64
                    marker = self._receive_frozen(key, root, doc, source, self._pin_windows(root, kind),
                                                  profile=profile, missing_job=case == "missing_job")
                    if case == "accepted":
                        self.assertEqual((marker["state"], marker["id"]), ("complete", doc["id"]))
                        self.assertEqual(marker["arrays"], dict(state="remote", node_id=NODE))
                    else:
                        self.assertEqual((marker["state"], marker["fallback"]["reason"]), ("failed", "rejected"))
                        self.assertIn(reason, marker["fallback"]["detail"])
                        self.assertEqual(marker["error"], "이 PC에 원본 데이터가 없어 TEST를 계산할 수 없습니다.")

    def test_identity_files_bound_to_frozen_test_windows(self):
        cases = (
            ("dataset", "tampered", "TEST 창 자산 manifest"),
            ("dataset", "changed_metadata", "신원 파일의 해시"),
            ("dataset", "missing_proof", "TEST 창 자산 manifest가 없습니다"),
            ("dataset", "noncanonical", "자산 manifest의 형식"),
            ("dataset", "other_kind", "자산 manifest의 종류 또는 스키마"),
            ("dataset", "other_schema", "자산 manifest의 종류 또는 스키마"),
            ("collection", "changed_metadata", "신원 파일의 해시"),
            ("collection", "substituted", "TEST 창 자산 manifest"),
            ("collection", "extra", "고정한 TEST 창 자산에 없는 신원 파일"),
            ("collection", "missing_member", "TEST 멤버 manifest"),
        )
        for kind, case, detail in cases:
            with self.subTest(kind=kind, case=case):
                key = f"pinned-{kind}-{case}"
                root, doc, source = self._frozen_fixture(key, kind)
                identity = root / "identity"
                proof = identity / "test_windows.asset.json"
                pinned = self._pin_windows(root, kind)
                if case == "tampered":
                    wire = artifacts.read_asset_manifest(proof.read_bytes())
                    array = next(row for row in wire["files"] if row["path"].endswith(".npz"))
                    array["sha256"] = "0" * 64
                    proof.write_bytes(artifacts.asset_manifest(wire["kind"], wire["schema"], wire["files"]))
                    self.assertNotEqual(sha256_file(proof), pinned)
                elif case == "missing_proof":
                    proof.unlink()
                elif case == "noncanonical":
                    proof.write_bytes(proof.read_bytes() + b" ")
                    pinned = sha256_file(proof)
                elif case in ("other_kind", "other_schema"):
                    rows = artifacts.read_asset_manifest(proof.read_bytes())["files"]
                    asset_kind, schema = (("dataset", "bee-profile-data-v2") if case == "other_kind"
                                          else ("test_windows", artifacts.TEST_COLLECTION))
                    proof.write_bytes(artifacts.asset_manifest(asset_kind, schema, rows))
                    pinned = sha256_file(proof)
                    artifacts.read_asset_manifest(proof.read_bytes(), expected_asset_id=pinned)
                elif case == "changed_metadata":
                    name = "collection.json" if kind == "collection" else "manifest.json"
                    path = identity / name
                    write_json(path, dict(read_json(path), name="바뀐 자료"))
                    doc["manifest_sha256"] = sha256_file(path)
                elif case == "substituted":
                    other, _, _ = self._frozen_fixture(key + "-other", kind)
                    path = other / "identity/collection.json"
                    write_json(path, dict(read_json(path), name="다른 묶음"))
                    alternate = self._pin_windows(other, kind)
                    self.assertNotEqual(alternate, pinned)
                    shutil.copyfile(other / "identity/test_windows.asset.json", proof)
                    artifacts.read_asset_manifest(proof.read_bytes(), expected_asset_id=alternate)
                elif case == "extra":
                    path = identity / "members/unlisted/manifest.json"
                    path.parent.mkdir()
                    write_json(path, {})
                elif case == "missing_member":
                    (identity / "members/second/manifest.json").unlink()
                marker = self._receive_frozen(key, root, doc, source, pinned)
                self.assertEqual((marker["state"], marker["fallback"]["reason"]), ("failed", "rejected"))
                self.assertIn(detail, marker["fallback"]["detail"])

    def test_large_collection_fingerprint_uses_frozen_selection(self):
        from srcs.datasets.split import archived_validation_indices, collection_validation_indices
        from stage2_web.stage9_sources import collection_identity

        root, doc, source = self._frozen_fixture("large-valid", "collection")
        identity = root / "identity"
        collection = read_json(identity / "collection.json")
        sizes = [(False, 20), (True, 20)]
        for name, (_, size) in zip(("v1", "v2"), sizes):
            collection["members"].append(dict(id=name, split="VALID", windows=list(range(size))))
        write_json(identity / "collection.json", collection)
        doc["manifest_sha256"] = sha256_file(identity / "collection.json")
        pinned = self._pin_windows(root, "collection")
        current = fingerprint(collection_identity(collection, collection_validation_indices(sizes)))
        archived = fingerprint(collection_identity(collection, archived_validation_indices(sizes)))
        self.assertNotEqual(current, archived)
        self.assertFalse((identity / "members/v1/manifest.json").exists())
        for case, digest in (("current", current), ("archived", archived)):
            with self.subTest(selection=case):
                doc["id"] = uuid4().hex
                source["fingerprint"] = digest
                marker = self._receive_frozen("large-valid-" + case, root, doc, source, pinned)
                self.assertEqual((marker["state"], marker["id"]), ("complete", doc["id"]))
                self.assertEqual(marker["arrays"], dict(state="remote", node_id=NODE))

    def _result_cache(self, rt, model, root, wire):
        model_lease = rt.cache.lease
        aid = sha256(wire).hexdigest()

        def lease(key, kind):
            if key == aid and kind == "test_evaluation_result":
                return nullcontext((root, {"source": "cluster_cache"}, {"training_result": model}))
            self.assertEqual((key, kind), (model, "training_result"))
            return model_lease(key, kind)

        rt.cache = SimpleNamespace(lease=lease, root_for=lambda _: root, _read_manifest=lambda *_: wire)
        return aid

    def test_rejected_result_triggers_origin_calculation(self):
        for case in ("identity", "window_ids", "checkpoint_sha256", "noise_by_dataset", "member_windows"):
            with self.subTest(case=case):
                rt, model, local, folder = self._runtime(case)
                root = self._summary_copy("returned-" + case)
                doc = read_json(root / "result.json")
                if case == "window_ids":
                    doc["window_ids"].pop()
                elif case == "checkpoint_sha256":
                    doc["checkpoint_sha256"] = "f" * 64
                elif case == "noise_by_dataset":
                    doc["noise_by_dataset"][doc["dataset_id"]]["mag_uT"] += 1
                elif case == "member_windows":
                    doc["members"][0]["window_ids"].pop()
                write_json(root / "result.json", doc)
                wire = self._asset(root, model)
                if case == "identity":
                    with (root / "identity/manifest.json").open("ab") as stream:
                        stream.write(b"!")
                aid = self._result_cache(rt, model, root, wire)
                with patch.object(imports, "_latest_evaluation", return_value=aid), patch.object(
                        imports, "_bring", return_value={"state": "imported"}), patch.object(
                        heldout, "_calculate", wraps=heldout._calculate) as calculate:
                    imports._receive_test(rt, dict(asset_id=model, kind="training_result"), dict(local_id=local))
                calculate.assert_called_once()
                marker = read_json(folder / "test-evaluation.json")
                self.assertEqual((marker["state"], marker["fallback"]["reason"]), ("complete", "rejected"))
                self.assertNotEqual(marker["id"], doc["id"])
                self.assertEqual(read_json(Path(marker["result_path"]))["fallback"], marker["fallback"])

    def test_receive_once_with_different_origin_local_id(self):
        from stage2_web.cluster.errors import ClusterError

        rt, model, local, folder = self._runtime("accepted")
        root = self._summary_copy("received-summary")
        doc = read_json(root / "result.json")
        self.assertNotEqual(doc["dataset_id"], self.dataset)
        (root / "identity/test_windows.asset.json").write_bytes(b"{}")
        wire = self._asset(root, model)
        manifest = artifacts.read_asset_manifest(wire)
        aid = self._result_cache(rt, model, root, wire)
        journal = self.layout.runtime / "test-evaluations/openings.jsonl"
        with patch.object(heldout, "_calculate", side_effect=AssertionError("원본에서 다시 계산함")):
            with (patch.object(rt, "action", side_effect=ClusterError("coordinator_reconnecting", 503)),
                  patch.object(imports, "_latest_evaluation", return_value=aid),
                  patch.object(imports, "_bring", return_value={"state": "imported"})):
                imports._receive_test(rt, dict(asset_id=model, kind="training_result"), dict(local_id=local))
            summary = read_json(folder / "test-evaluation.json")
            before = journal.read_bytes()
            stamp = (folder / "test-evaluation.json").stat().st_mtime_ns
            self.assertEqual(heldout.accept_node_result(rt.training, local, root, manifest, summary_asset_id=aid), summary)
        self.assertEqual(before, journal.read_bytes())
        self.assertEqual(stamp, (folder / "test-evaluation.json").stat().st_mtime_ns)
        self.assertEqual(read_json(folder / "test-evaluation.json"), summary)
        received = read_json(Path(summary["result_path"]))
        arrays = dict(state="remote", node_id=NODE)
        self.assertEqual(summary["state"], "complete")
        self.assertEqual(summary["arrays"], arrays)
        self.assertEqual(received, dict(doc, result_path=summary["result_path"], received_at=received["received_at"],
                                       summary_asset_id=aid, local_run_id=local, arrays=arrays))
        self.assertEqual([p.name for p in Path(summary["result_path"]).parent.iterdir()], ["result.json"])
        history = heldout.opened_history(self.store, None, doc["manifest_sha256"])
        entry, = (r for r in history if r["id"] == doc["id"])
        self.assertEqual(entry["evaluated_by"], doc["evaluated_by"])
        self.assertEqual(entry["opened_at"], doc["opened_at"])
        self.assertEqual(entry["received_at"], received["received_at"])
        self.assertEqual(entry["arrays"], arrays)
        marker = folder / "test-evaluation.json"
        write_json(marker, dict(summary, arrays={"state": "rejected"}))
        self.assertEqual(heldout.latest(rt.training, local), summary)
        self.assertEqual(read_json(marker), summary)
        changed = self.layout.state / "damaged-second-receipt"
        shutil.copytree(root, changed)
        with (changed / "identity/manifest.json").open("ab") as stream:
            stream.write(b"!")
        with self.assertRaises(heldout.NodeResultMismatch):
            heldout.accept_node_result(rt.training, local, changed, manifest, summary_asset_id=aid)
        self.assertEqual(before, journal.read_bytes())
