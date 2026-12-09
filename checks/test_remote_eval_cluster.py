"""평가 결과의 공유와 서로 다른 버전의 노드 호환성을 검사한다."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from checks.stage0_runtime import safe_state


PROJECT = Path(__file__).resolve().parents[1]
OLD_HEARTBEAT = """
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from stage2_web.cluster import agent, db, ledger, operations, pki
from stage2_web.cluster.coordinator import COORDINATOR_MIGRATIONS

for module in (agent, db, ledger, operations, pki):
    assert Path(module.__file__).resolve().is_relative_to(Path.cwd())
state_dir = Path(os.environ["ORBIT_STUDIO_STATE_DIR"]).resolve()
assert Path(os.environ["TEMP"]).resolve() in state_dir.parents
config = json.loads(sys.stdin.readline())
net, node_id, pin = config["network_id"], config["node_id"], config["pin"]
caps = dict(protocol_version=1, app_version="fixture", job_kinds=["generate"],
            slots={"generate": {"total": 1, "used": 0}, "train": {"total": 1, "used": 0}},
            evaluation={"used": 0, "reserved": 0}, cpu_count=2, cpu_percent=0.0,
            memory_available=100000, disk_free=100000, reference_data={"state": "ready", "reason": ""})
node = agent.Agent(state_dir / "cluster", state_dir / "keys", lambda: caps)
lease = (pin, "d" * 64, "dataset", "sample")
node.store.update(state="active", network_id=net, generation=1, node_id=node_id,
                  ca_certificate=config["ca_certificate"], operations_version=1, admin_drain=True)
with db.transaction(node.store.path) as conn:
    conn.execute("INSERT INTO job_inputs VALUES(?,?,?,?)", lease)

reply = {}
def exchange(state, path, body, *, use_next):
    assert path == "/v1/heartbeat" and not use_next
    assert body["operations"] == dict(local_drain=False, pins=[pin], active_attempts=0, active_transfers=0)
    print(json.dumps(body), flush=True)
    reply.update(json.loads(sys.stdin.readline()))
    assert reply["evaluation_version"] == 1 and reply["release_inputs"] == [pin]
    return reply

with patch.object(node, "_request", side_effect=exchange):
    assert node.tick() == []
persisted = agent.AgentStore(node.store.path).read()
assert persisted["state"] == "active" and persisted["admin_drain"] is reply["admin_drain"] is False
assert persisted["witness"] == reply["witness"] and persisted["input_check_cursor"] == pin
assert persisted["operations_version"] == 1 and persisted["permissions"] == reply["permissions"]
assert persisted["tls_expires_at"] == reply["tls_expires_at"]
assert persisted["coordinator_schema"] == reply["coordinator_schema"] == len(COORDINATOR_MIGRATIONS)
assert node.confirmed_execution == (net, 1, node_id, 0)
with db.transaction(node.store.path, write=False) as conn:
    assert not conn.execute("SELECT * FROM job_inputs").fetchall()
    assert tuple(conn.execute("SELECT * FROM released_inputs").fetchone()) == lease
"""


class HeartbeatCompatibility(unittest.TestCase):
    def check_version(self, revision):
        from threading import Timer
        from checks.test_stage4_ledger import JobLedgerCases

        base = PROJECT / ".tmp" / ("base-" + revision)
        if not (base / "stage2_web/cluster/agent.py").is_file():
            self.skipTest(f"{revision} 기준 사본이 없습니다.")
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        case = JobLedgerCases()
        case.setUp()
        self.addCleanup(case.doCleanups)
        pin = case.submit()
        cancelled = case.post("jobs/" + pin + "/cancel", {"protocol_version": 1})
        self.assertEqual(cancelled["status"], "cancelled")
        network = case.co.network()
        config = dict(node_id=case.issuer, network_id=network["network_id"], pin=pin,
                      ca_certificate=network["ca_certificate"])
        with tempfile.TemporaryDirectory(dir=os.environ["TEMP"]) as folder:
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", ORBIT_STUDIO_STATE_DIR=str(safe_state(folder)))
            with subprocess.Popen([sys.executable, "-B", "-c", OLD_HEARTBEAT], cwd=base, env=env,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  encoding="utf-8") as child:
                # Pipe only the request and response. Both protocol endpoints and both ledgers are real.
                guard = Timer(90, child.kill)
                guard.start()
                try:
                    child.stdin.write(json.dumps(config) + "\n")
                    child.stdin.flush()
                    request = child.stdout.readline()
                    if not request:
                        self.fail("구형 에이전트에서 하트비트 요청을 받지 못했습니다.")
                    response = case.post("heartbeat", json.loads(request), case.issuer)
                    self.assertEqual(response["evaluation_version"], 1)
                    self.assertEqual(response["release_inputs"], [pin])
                    _, error = child.communicate(json.dumps(response) + "\n")
                    self.assertEqual(child.returncode, 0, error)
                finally:
                    guard.cancel()

    def test_release_agent_heartbeat(self):
        self.check_version("ca685e6")

    def test_base_agent_heartbeat(self):
        self.check_version("584ecf2")


class EvaluationAssets(unittest.TestCase):
    def setUp(self):
        from uuid import uuid4
        from unittest.mock import patch

        import numpy as np

        from checks.stage2_artifact_cases import digest, json_file
        from checks.stage2_inventory_cases import InventoryCases
        from stage2_web.cluster.agent import Agent

        case = self.case = InventoryCases()
        case.setUp()
        self.addCleanup(case.doCleanups)
        inv = self.inv = case.inv
        self.key = key = uuid4().hex
        self.model_dir = model_dir = inv.layout.runs / "web_stage9" / key
        self.evaluation = model_dir / "evaluation"
        self.evaluation.mkdir(parents=True)
        job = self.job = dict(id=key, name="평가 시험", status="done", request=dict(evaluate_valid=True),
                              evaluation={"state": "complete"})
        json_file(inv.training.folder / key / "job.json", job)
        inv.training.group_folder.mkdir(exist_ok=True)
        inv.training.list = lambda: [job]
        inv.training.get = lambda k: dict(job) if k == key else None
        inv.training.output = model_dir.parent
        json_file(model_dir / "web_result.json", {})
        source = dict(fingerprint="1" * 64, manifest_sha256="2" * 64, split_sha256="3" * 64)
        json_file(model_dir / "config.json", {"sensor_nn": True, "training_source": {"fingerprint": source["fingerprint"]},
                                             "dataset": {k: source[k] for k in ("manifest_sha256", "split_sha256")}})
        (model_dir / "best.pt").write_bytes(b"fixture checkpoint")
        checked = dict(filename="best.pt", checkpoint_sha256=digest(model_dir / "best.pt"), kind="split")
        model = patch.object(inv, "validate_model", return_value=checked)
        model.start()
        self.addCleanup(model.stop)
        from stage2_web.valid_evaluation import selection_digest
        identity = dict(window_ids=[5], dataset_ids=["1" * 32], epochs=["2026-10-09T02:03:38Z"])
        rows = {5: dict(dataset_id=identity["dataset_ids"][0], epoch_utc=identity["epochs"][0])}
        np.savez_compressed(self.evaluation / "attitude.npz", **identity, split_err_deg=np.array([[0.1]]))
        self.doc = dict(**source, **identity, state="complete", checkpoint_sha256=checked["checkpoint_sha256"],
                        source_kind="collection", evaluated_by=dict(node_id=None, seconds=1.0), windows=1,
                        selection_sha256=selection_digest([5], rows, dict(kind="collection", **source)),
                        output_sha256={"attitude.npz": digest(self.evaluation / "attitude.npz")},
                        split_rms_deg=0.1, rms_deg=0.1)
        json_file(self.evaluation / "result.json", self.doc)
        state = case.net
        ca = case.co.network()["ca_certificate"]
        self.agent = Agent(inv.path.parent, case.folder / "keys", lambda: {"app_version": "fixture"})
        self.agent.store.update(state="active", node_id=state["node_id"],
                                network_id=case.co.network()["network_id"], generation=1, ca_certificate=ca)
        self.agent.inventory = inv
        inv.agent = self.agent
        case.select("training", key)
        # The fixture exercises the same JSON route, verification and state update as a live heartbeat.
        self.reply = case.beat()
        self.assertEqual(self.reply["evaluation_version"], 1)
        self.agent._request = lambda *args, **kw: self.reply

    def test_support_changes_rescan_and_keep_inventory_moving(self):
        from unittest.mock import patch
        from checks.stage2_artifact_cases import json_file
        from stage2_web.cluster import catalog, db
        from stage2_web.cluster.errors import ClusterError

        inv = self.inv
        self.reply.pop("evaluation_version")
        self.agent.tick()
        cursor = self.case.sync(None)
        self.assertIsNotNone(inv.lookup_asset("training", self.key))
        self.assertIsNone(inv.lookup_asset("evaluation", self.key))
        history = inv.lookup_item("training", self.key)["history"]
        self.assertEqual(set(history), catalog.HISTORY_KEYS - {
            "stage3_published", "include_in_zip", "start", "gyro_nn", "gyro_dt_input", "initial_state"})
        without = self.case.catalog()["assets"]
        self.assertFalse(any(a["kind"] == "evaluation_result" for a in without))
        for version in (1, None, 1):
            previous = inv.full
            if version is None:
                self.reply.pop("evaluation_version")
            else:
                self.reply["evaluation_version"] = version
            self.agent.tick()
            self.assertGreater(inv.full, previous)
            if version is None:
                self.assertIsNone(inv.lookup_asset("evaluation", self.key))
                stale = {"mode": "delta", "events": [{"op": "delete", "kind": "evaluation",
                                                        "local_id": self.key, "seq": 1}]}
                with patch.object(self.agent, "_request") as transport, self.assertRaises(ClusterError) as caught:
                    inv._send_body(stale)
                self.assertEqual(caught.exception.reason, "inventory_resync")
                transport.assert_not_called()
            pages = []
            def post(body):
                pages.append(body)
                return self.case.post(body)
            cursor = self.case.sync(cursor, post)
            self.assertIsNotNone(cursor)
            self.assertTrue(pages)
            kinds = [x["kind"] for body in pages for x in body.get("items", [])]
            self.assertEqual("evaluation" in kinds, version == 1)
            self.assertIn("training", kinds)
            self.assertEqual(inv.evaluation_supported(), version == 1)
        asset = inv.lookup_item("evaluation", self.key)["asset"]
        model = inv.lookup_item("training", self.key)["asset"]
        self.assertEqual(asset["dependencies"], {"training_result": model["asset_id"]})
        self.assertEqual(inv.lookup_item("training", self.key)["history"], history)
        with db.transaction(self.case.path, write=False) as conn:
            self.assertEqual([a["kind"] for a in catalog.transfer_assets(conn, asset["asset_id"])],
                             ["training_result", "evaluation_result"])
        page = self.case.co.dispatch("GET", "/v1/catalog?kind=evaluation_result&training_result=" +
                                     model["asset_id"], {}, self.case.der)
        self.assertEqual([a["asset_id"] for a in page["assets"]], [asset["asset_id"]])
        json_file(self.evaluation / "result.json", {**self.doc, "output_sha256": {"attitude.npz": "0" * 64}})
        inv.scan({("training", self.key)})
        self.assertIsNone(inv.lookup_asset("evaluation", self.key))
        self.assertEqual(inv.lookup_item("training", self.key)["asset"], model)

    def test_stale_marker_cannot_publish_after_skipping_or_failure(self):
        self.agent.tick()
        self.case.sync(None)
        model = self.inv.lookup_asset("training", self.key)
        self.assertIsNotNone(model)
        self.assertIsNotNone(self.inv.lookup_asset("evaluation", self.key))
        for state in ("skipped", "failed"):
            with self.subTest(state=state):
                self.job["evaluation"]["state"] = state
                self.inv.scan({("training", self.key)})
                self.assertIsNone(self.inv.lookup_asset("evaluation", self.key))
                self.assertEqual(self.inv.lookup_asset("training", self.key), model)

    def test_scanner_requires_original_input_hashes(self):
        import json
        self.agent.tick()
        self.case.sync(None)
        from unittest.mock import patch
        from stage2_web.cluster import db, evaluate_model
        evaluation = self.inv.lookup_asset("evaluation", self.key)
        self.assertIsNotNone(evaluation)
        evidence = {k: self.doc[k] for k in ("fingerprint", "manifest_sha256", "split_sha256")}
        old_source = "9" * 64
        with patch.object(evaluate_model, "_pages", return_value=()):
            source_id, pinned = evaluate_model._source(None, dict(evidence, kind="collection"), old_source)
        self.assertEqual(source_id, old_source)
        spec = dict(inputs={"source": source_id, "model": self.inv.lookup_asset("training", self.key)},
                    params=dict(source=pinned, model_sha256=self.doc["checkpoint_sha256"]))
        from uuid import uuid4
        with db.transaction(self.case.path, write=False) as conn:
            for target, threads in ((self.case.net["node_id"], 1), (str(uuid4()), 2)):
                placed = dict(spec, target_node_id=target, params=dict(spec["params"], threads=threads))
                self.assertEqual(evaluate_model.matching_asset(conn, placed), evaluation)
        for field in ("fingerprint", "manifest_sha256", "split_sha256"):
            with self.subTest(field=field):
                (self.evaluation / "result.json").write_bytes(json.dumps({**self.doc, field: "7" * 64}).encode())
                self.inv.scan({("training", self.key)})
                self.assertIsNone(self.inv.lookup_asset("evaluation", self.key))

    def test_origin_already_has_evaluation(self):
        from types import SimpleNamespace
        from stage2_web.cluster import imports
        from stage2_web.cluster.cache import VerifiedCache

        self.agent.tick()
        self.case.sync(None)
        self.inv.store.layout = self.inv.layout
        runtime = SimpleNamespace(agent=self.agent, store=self.inv.store, transfers=object(),
                                  action=lambda name, body: self.case.co.catalog(body["query"]),
                                  cache=VerifiedCache(self.inv.store, self.agent, self.inv, self.case.folder / "keys"))
        for kind, alias in (("training_result", "training"), ("evaluation_result", "evaluation")):
            aid = self.inv.lookup_asset(alias, self.key)
            result = imports.bring(runtime, {"asset_id": aid, "kind": kind})
            self.assertEqual(result["state"], "local")
        self.assertFalse((self.inv.layout.runs / "cluster").exists())
        self.assertEqual(imports.listing(runtime)["imports"], [])

    def _new_version(self, cache, evaluation, origin):
        import hashlib
        import json
        from stage2_web.cluster import artifacts
        marker = dict(self.doc, evaluated_by=dict(self.doc["evaluated_by"], seconds=1.25))
        marker_bytes = json.dumps(marker).encode()
        source = self.inv.exports / "manifests" / (evaluation["asset_id"] + ".json")
        rows = [dict(entry, bytes=len(marker_bytes), sha256=hashlib.sha256(marker_bytes).hexdigest())
                if entry["path"] == "result.json" else entry for entry in json.loads(source.read_bytes())["files"]]
        wire = artifacts.asset_manifest("evaluation_result", "orbit-studio-evaluation/1", rows, evaluation["dependencies"])
        newer = hashlib.sha256(wire).hexdigest()
        for ix, row in enumerate(json.loads(wire)["files"]):
            content = marker_bytes if row["path"] == "result.json" else (self.evaluation / row["path"]).read_bytes()
            cache.file_path(newer, ix, "evaluation_result").write_bytes(content)
        cache.publish(newer, wire, origin)
        return newer, marker_bytes

    def test_import_preserves_original_auto_evaluation_asset(self):
        from threading import RLock
        from types import SimpleNamespace
        from stage2_web.cluster import imports
        from stage2_web.cluster.cache import VerifiedCache

        self.agent.tick()
        self.case.sync(None)
        inv = self.inv
        manager = inv.training
        manager.lock, manager.records, manager.store = RLock(), {self.key: self.job}, inv.store
        manager.find_cluster = lambda _: dict(self.job)
        manager.get = lambda _: dict(self.job, evaluation={"state": "running"})
        inv.store.layout = inv.layout
        cache = VerifiedCache(inv.store, self.agent, inv, self.case.folder / "keys")
        cache.start()
        runtime = SimpleNamespace(agent=self.agent, store=inv.store, transfers=object(), cache=cache, training=manager)
        evaluation = inv.lookup_item("evaluation", self.key)["asset"]
        previous = (self.evaluation / "result.json").read_bytes()
        origin = dict(node_id=self.case.net["node_id"], run_id="web_stage9/" + self.key)
        newer, marker = self._new_version(cache, evaluation, origin)
        imports.bring(runtime, {"kind": "evaluation_result", "asset_id": newer})
        self.assertEqual((self.evaluation / "result.json").read_bytes(), marker)
        inv.scan({("training", self.key)})
        self.assertEqual(inv.lookup_asset("evaluation", self.key), evaluation["asset_id"])
        with cache.lease(evaluation["asset_id"], "evaluation_result") as (root, _, _):
            self.assertEqual(root, manager.folder / self.key / "evaluation")
            self.assertEqual((root / "result.json").read_bytes(), previous)

    def test_imports_and_integrity(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import patch

        from srcs.configs.paths import StorageLayout
        from stage2_web import stage9_checkpoints
        from stage2_web.cluster import imports
        from stage2_web.cluster.agent import AgentStore
        from stage2_web.cluster.cache import VerifiedCache
        from stage2_web.cluster.cache_validation import CacheValidationError
        from stage2_web.cluster.errors import ClusterError

        inv = self.inv
        self.agent.tick()
        self.case.sync(None)
        model = inv.lookup_item("training", self.key)["asset"]
        evaluation = inv.lookup_item("evaluation", self.key)["asset"]
        for mode in ("model", "evaluation", "corrupt-marker", "corrupt-array"):
            with self.subTest(mode=mode):
                state = self.case.folder / mode
                layout = StorageLayout(state / "runtime", state)
                store = SimpleNamespace(layout=layout, folder=layout.runtime)
                runtime = SimpleNamespace(store=store, agent=SimpleNamespace(
                    store=AgentStore(layout.runtime / "agent.sqlite3")), transfers=object())
                cache = runtime.cache = VerifiedCache(store, runtime.agent, None, state / "keys")
                cache.start()
                runtime.agent.store.update(evaluation_version=1)
                runtime.action = lambda name, body: self.case.co.catalog(body["query"])
                for record, directory in ((model, self.model_dir), (evaluation, self.evaluation)):
                    aid = record["asset_id"]
                    wire = (inv.exports / "manifests" / (aid + ".json")).read_bytes()
                    origin = dict(node_id=self.case.net["node_id"], run_id="web_stage9/" + self.key)
                    for ix, entry in enumerate(json.loads(wire)["files"]):
                        data = (directory / entry["path"]).read_bytes()
                        if ((mode == "corrupt-marker" and entry["path"] == "result.json")
                                or (mode == "corrupt-array" and entry["path"] == "attitude.npz")):
                            data += b"!"
                        cache.file_path(aid, ix, record["kind"]).write_bytes(data)
                    if mode.startswith("corrupt") and record == evaluation:
                        with self.assertRaises(CacheValidationError) as caught:
                            cache.publish(aid, wire, origin)
                        self.assertEqual(caught.exception.reason, "hash_mismatch")
                    else:
                        cache.publish(aid, wire, origin)
                if mode.startswith("corrupt"):
                    continue
                selected = model if mode == "model" else evaluation
                with patch.object(stage9_checkpoints, "RUNS", layout.runs), \
                        patch.object(stage9_checkpoints, "inspect_checkpoint"), \
                        patch.object(stage9_checkpoints, "get_stage9_run"):
                    body = {k: selected[k] for k in ("asset_id", "kind")}
                    local = imports.local_run_id(model["asset_id"])
                    if mode == "model":
                        with patch.object(runtime, "action", side_effect=ClusterError("coordinator_unreachable", 503)):
                            self.assertEqual(imports.bring(runtime, body),
                                             dict(state="imported", kind="training_result", local_id=local))
                        self.assertFalse((layout.runs / local / "evaluation").exists())
                    result = imports.bring(runtime, body)
                    self.assertEqual(result, dict(state="imported", kind=selected["kind"], local_id=local))
                    target = layout.runs / local
                    for name in ("best.pt", "config.json", "evaluation/result.json", "evaluation/attitude.npz"):
                        self.assertEqual((target / name).read_bytes(), (self.model_dir / name).read_bytes())
                    if mode == "evaluation":
                        newer, marker_bytes = self._new_version(cache, evaluation, origin)
                        imports.bring(runtime, {"kind": "evaluation_result", "asset_id": newer})
                        self.assertEqual((target / "evaluation/result.json").read_bytes(), marker_bytes)
                    (target / "evaluation/attitude.npz").write_bytes(b"changed")
                    with self.assertRaises(ClusterError):
                        imports.bring(runtime, body)


class EvaluationSize(unittest.TestCase):
    def test_full_window_size(self):
        self.assertLessEqual(self._window_size(300, 600), 20 << 20)

    def test_hour_window_storage(self):
        self._window_size(135, 3600, copy_to_model=True)

    def _window_size(self, count, width, *, copy_to_model=False):
        import json
        import zipfile
        from types import SimpleNamespace
        from unittest.mock import patch

        import numpy as np
        import torch
        from srcs.datasets.metadata import write_json
        from stage2_web import valid_evaluation as evaluation
        from stage2_web.cluster import artifacts
        from stage2_web.cluster.cache_validation import check_limits, check_npz, file_digest

        safe_state(os.environ["ORBIT_STUDIO_STATE_DIR"])
        with tempfile.TemporaryDirectory(dir=os.environ["TEMP"]) as temp:
            root = safe_state(temp)
            output = root / "evaluation"
            rng = np.random.default_rng(134)
            ids = list(range(count))
            members = [rng.bytes(16).hex() for _ in range(10)]
            epochs = dict.fromkeys(members, "2026-10-09T02:03:38Z")
            records = [dict(id=i, split="VAL", source_dataset=members[i % len(members)],
                            start_s=i // len(members) * width) for i in ids]
            write_json(root / "manifest.json", {"records": records, "window_s": width})
            write_json(root / "split_lock.json", {"valid": ids, "window_s": width})
            from srcs.sensors.timing import window_timing
            mag = np.zeros((width, 3))
            truth = np.tile([1., 0., 0., 0.], (width + 1, 1))
            window = dict(mag_raw_uT=mag, q_true_wxyz=truth, gyro_t_s=np.arange(1, 10 * width + 1) / 10,
                          mag_t_s=np.arange(1, width + 1, dtype=float))
            timing = window_timing(window)
            window.update(_timing=timing, gyro_nominal_hz=10, gyro_start_s=timing.start, gyro_t_s=timing.end,
                          gyro_arrival_s=timing.arrival, mag_t_s=timing.mag)
            ds = SimpleNamespace(manifest_sha256=file_digest(root / "manifest.json"), gyro_nominal_hz=10,
                                 split_sha256=file_digest(root / "split_lock.json"), ids=lambda split: ids,
                                 acquisition=lambda _: None,
                                 window=lambda _: window)
            fp = "3" * 64
            source = dict(kind="collection", fingerprint=fp)
            profile = "nominal"
            cfg = dict(dataset=dict(manifest_sha256=ds.manifest_sha256, split_sha256=ds.split_sha256, profile=profile),
                       training_source=source, code_sha256=evaluation.code_sha256(), sensor_nn=True, joint=True,
                       features=True, feature_control="batch_roll")
            write_json(root / "config.json", cfg)
            model = root / "best.pt"
            torch.save(dict(norm={}, options=dict(feature_control="batch_roll")), model)
            node = "5370a965-b726-48dd-9352-552561c6d880"
            write_json(root / "evaluation.json", dict(dataset=str(root), run=str(root), output=str(output),
                       model=str(model), threads=1, node_id=node, member_roots={}, member_epochs=epochs, source=source))

            angles = rng.uniform(0., np.pi / 2, size=(len(ids), width))
            poses = np.zeros((*angles.shape, 4))
            poses[:, :, 0], poses[:, :, 1] = np.cos(angles), np.sin(angles)
            fields = {"gyro_integral_1s_deg", "gyro_integral_10s_deg", "gyro_integral_60s_deg", "mag_angle_deg", "mag_size_uT"}

            def windows(tasks, *_):
                for i, *_ in tasks:
                    metrics = {k: rng.normal(size=width) for k in sorted(fields)}
                    metrics.update(gyro_error_deg_s=rng.normal(size=(width, 3)), gyro_truth_deg_s=rng.normal(size=(width, 3)),
                                   cap_fraction=rng.integers(0, 31, size=width) / 30.)
                    yield i, {"mekf_err_deg": rng.uniform(0., 180., width)}, metrics, None

            # The node evaluator packages the synthetic inference outputs and writes the completion marker.
            gain = SimpleNamespace(split=SimpleNamespace(feature_control="batch_roll", feature_sources=()))
            self.addCleanup(torch.set_num_threads, torch.get_num_threads())
            with (patch.object(evaluation, "TrainingData", return_value=ds), patch.object(evaluation, "load_gain", return_value=gain),
                  patch.object(evaluation, "load_sensor", return_value=object()),
                  patch.object(evaluation, "_split_lane", side_effect=lambda _, lane, *_args: poses[lane]),
                  patch.object(evaluation, "_correct_lane", side_effect=lambda _, lane, *_args: ([None] * len(lane),) * 2),
                  patch.object(evaluation, "_measure_windows", side_effect=windows),
                  patch.object(evaluation, "monotonic", side_effect=(0., 1.25))):
                result = evaluation.evaluate_job(root)

            self.assertEqual(json.loads((output / "result.json").read_bytes()), result)
            self.assertEqual((result["state"], result["windows"], result["evaluated_by"]["node_id"]), ("complete", count, node))
            self.assertEqual(result["rms_deg"], result["split_rms_deg"])
            self.assertGreater(result["mekf_rms_deg"], 0.)
            identity = {"window_ids", "epochs", "dataset_ids"}
            expected = {"attitude.npz": identity | {"split_err_deg", "mekf_err_deg", "method", "agreement_max_rad",
                                                   "agreement_skip_reason", "partner_window_ids"},
                        "sensor.npz": identity | fields | {"gyro_error_deg_s", "cap_fraction"}}
            for name, keys in expected.items():
                path = output / name
                self.assertEqual(result["output_sha256"][name], file_digest(path))
                with np.load(path, allow_pickle=False) as stored:
                    self.assertEqual(set(stored.files), keys)
                    for field in keys & (fields | {"split_err_deg", "mekf_err_deg", "cap_fraction", "gyro_error_deg_s"}):
                        self.assertEqual(stored[field].shape, (count, width, 3) if field == "gyro_error_deg_s" else (count, width))
                with zipfile.ZipFile(path) as archive:
                    self.assertTrue(all(item.compress_type == zipfile.ZIP_DEFLATED for item in archive.infolist()))
                check_npz(path)
            files = [dict(path=p.name, sha256=file_digest(p), bytes=p.stat().st_size) for p in output.iterdir()]
            wire = artifacts.asset_manifest("evaluation_result", "orbit-studio-evaluation/1", files,
                                            {"training_result": "f" * 64})
            check_limits(json.loads(wire))
            total = sum(row["bytes"] for row in files)
            print(f"합성 평가 {count}창 × {width}초 {total:,} 바이트 ({total / 2**20:.2f} MiB)")
            if copy_to_model:
                from stage2_web.model_evaluation import copy_result
                model_copy = root / "model-evaluation"
                copy_result(output, model_copy, result)
                second = {p.name: (p.stat().st_size, file_digest(p)) for p in model_copy.iterdir()}
                self.assertEqual(second, {r["path"]: (r["bytes"], r["sha256"]) for r in files})
                print(f"두 사본 {total + sum(size for size, _ in second.values()):,} 바이트")
            return total


class SimultaneousEvaluations(unittest.TestCase):
    def test_default_request_follows_matching_job_across_issuers(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        from types import SimpleNamespace
        from unittest.mock import patch
        from uuid import uuid4
        from checks.test_stage4_ledger import JobLedgerCases
        from stage2_web.cluster import jobs, submitter
        from stage2_web.cluster.agent import AgentStore

        case = JobLedgerCases()
        self.addCleanup(case.doCleanups)
        case.setUp()
        for node in (case.issuer, case.target):
            case.beat(node=node, kinds=["train_single", "evaluate_valid", "evaluate_model"])
        source = dict(kind="collection", fingerprint="1"*64, manifest_sha256=None, split_sha256=None)
        params = dict(source=source, model_sha256="2"*64, threads=1)
        body = dict(case.body, kind="evaluate_model", inputs={"model": "3"*64, "source": "4"*64}, params=params)
        peers = (case.issuer, case.target)
        start = Barrier(2)

        def submit(node):
            start.wait()
            return case.post("jobs", dict(body, request_id=uuid4().hex), node)

        with ThreadPoolExecutor(max_workers=2) as pool:
            replies = list(pool.map(submit, peers))
        self.assertEqual(sum(reply["created"] for reply in replies), 1)
        first = next(reply for reply in replies if reply["created"])
        followed = next(reply for reply in replies if not reply["created"])
        self.assertEqual((followed["state"], followed["job_id"]), ("evaluating", first["job_id"]))
        self.assertEqual(followed["target_node_id"], case.target)
        self.assertEqual(len(case.get("jobs")["jobs"]), 1)
        independent = {first["job_id"]}
        for target, threads in ((case.issuer, 1), (case.target, 2)):
            with self.subTest(target=target, threads=threads):
                changed = dict(body, target_node_id=target, params=dict(params, threads=threads))
                reply = case.post("jobs", dict(changed, request_id=uuid4().hex))
                self.assertTrue(reply["created"])
                self.assertNotIn(reply["job_id"], independent)
                independent.add(reply["job_id"])
                detail = case.get("jobs/" + reply["job_id"])
                self.assertEqual((detail["target_node_id"], detail["spec"]["params"]["threads"]), (target, threads))
                same = case.post("jobs", dict(changed, request_id=uuid4().hex), case.target)
                self.assertEqual((same["job_id"], same["created"]), (reply["job_id"], False))

        agent = SimpleNamespace(store=AgentStore(case.path.parent / "evaluation-agent.sqlite3"),
                                relay=lambda route, request: case.post("jobs", request))
        runtime = SimpleNamespace(agent=agent)
        key = uuid4().hex
        request = dict(kind="evaluate_model", target_node_id=case.target, request_id=key,
                       params=dict(model_asset_id=body["inputs"]["model"], threads=1))
        spec = {k: body[k] for k in ("kind", "inputs", "params", "target_node_id")}
        with patch.object(submitter, "_snapshot", return_value=dict(format=jobs.FORMAT, **spec)):
            reference = submitter.submit(runtime, request)
        self.assertEqual(reference["job_id"], first["job_id"])
        with patch.object(agent, "relay", side_effect=AssertionError("duplicate submission")):
            self.assertEqual(submitter.resend(runtime, key)["job_id"], first["job_id"])
        from stage2_web.cluster import recovery
        recovery_items = []
        agent._request = lambda state, route, payload, **kwargs: recovery_items.extend(payload.get("items", []))
        recovery.send_report(agent, {"node_id": case.issuer})
        self.assertFalse(any(item["category"] == "submission" for item in recovery_items))
        completed = "5" * 64
        with patch("stage2_web.cluster.evaluate_model.matching_asset", return_value=completed) as lookup:
            for target, threads in ((case.target, 1), (case.issuer, 2)):
                reply = case.post("jobs", dict(body, request_id=uuid4().hex, target_node_id=target,
                                               params=dict(params, threads=threads)))
                self.assertEqual((reply["state"], reply["evaluation_asset_id"]), ("complete", completed))
                self.assertNotIn("job_id", reply)
            forced = case.post("jobs", dict(body, request_id=uuid4().hex, params=dict(params, force=True)))
            self.assertEqual(lookup.call_count, 2)
        self.assertTrue(forced["created"])
        self.assertNotEqual(forced["job_id"], first["job_id"])
