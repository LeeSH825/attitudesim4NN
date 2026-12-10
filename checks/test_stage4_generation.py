"""Remote generation snapshots, durable receipts and trajectory publication boundaries."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

from checks.stage0_runtime import safe_state
from stage2_web.cluster import artifacts, cache_validation, db, executors, jobs, submitter
from stage2_web.cluster.errors import ClusterError


def write_synced_copy(live, drop_last=1):
    """A synced BEE1012 history that differs from the release file: the last records are missing."""
    from srcs.scenario.tle_catalog import TLEHistory
    from srcs.configs.orbit import BEE1012_TLE_PATH

    shipped = TLEHistory("BEE1012", "BEE-1012", BEE1012_TLE_PATH, 100960)
    pairs = shipped.read_pairs()[:-drop_last]
    sidecar = json.loads(shipped.path.with_suffix(".json").read_text(encoding="utf-8-sig"))
    kept = {tuple(p) for p in pairs}
    records = [r for r in sidecar["records"] if tuple(r["tle"]) in kept]
    snap = Path(live) / "snapshot-test"
    snap.mkdir(parents=True)
    (snap / "0-100960.tle").write_text("".join(f"{a}\n{b}\n" for a, b in pairs), encoding="ascii", newline="\n")
    (snap / "0-100960.json").write_text(json.dumps({**sidecar, "records": records, "count": len(records),
                                                    "sync_source_url": "http://tle.invalid/api/orbit?satellite=bee1012"}),
                                        encoding="utf-8")
    (Path(live) / "current.json").write_text(json.dumps({"paths": {"BEE1012": "snapshot-test/0-100960.tle"}}),
                                             encoding="utf-8")
    return len(pairs)


class GenerationCases(unittest.TestCase):
    def setUp(self):
        for var in ("ORBIT_STUDIO_STATE_DIR", "ORBIT_STUDIO_CLUSTER_KEY_DIR", "ORBIT_STUDIO_CLUSTER_CACHE_DIR"):
            if var == "ORBIT_STUDIO_STATE_DIR" or os.environ.get(var):
                safe_state(os.environ.get(var))
        scratch = TemporaryDirectory(dir=os.environ["TEMP"])
        self.addCleanup(scratch.cleanup)
        self.root = safe_state(scratch.name)
        self.target = str(uuid4())
        self.source = self.runtime("one", 27.5)
        self.runner = self.runtime("two", 88.5)
        self.body = dict(request_id=uuid4().hex, target_node_id=self.target, kind="generate",
                         params=dict(name="생성", document=dict(orbit_source="elements", duration_s=120,
                             truth=dict(gyro_rate_hz=10, mag_rate_hz=1),
                             spacecraft_profile="studio-sat", ground_station_profile="studio-gs",
                             attitude={"model": "scheduled_pointing"})))

    def runtime(self, label, mass):
        from srcs.configs.paths import PROJECT_ROOT
        from stage2_web.cluster.agent import AgentStore
        from stage2_web.cluster.inventory import Inventory
        from stage2_web.runs import RunStore

        store = RunStore(self.root / label, start=False)
        self.addCleanup(store.close)
        rt = SimpleNamespace(store=store, agent=SimpleNamespace(store=AgentStore(store.folder / "cluster/agent.sqlite3")))
        rt.inventory = Inventory(rt.agent, store, store.training, state_root=self.root / label)
        for filename, attr, table, chosen in (("spacecraft.json", "catalog_path", "spacecraft", "model_tag"),
                                             ("ground_stations.json", "ground_station_catalog_path", "ground_stations", "station_id")):
            catalog = json.loads((PROJECT_ROOT / "config" / filename).read_text(encoding="utf-8-sig"))
            profile = dict(catalog[table][0])
            if chosen == "model_tag":
                profile.update(model_tag="studio-sat", mass_kg=mass)
            else:
                profile.update(station_id="studio-gs", latitude_deg=mass, longitude_deg=127)
            catalog[table].append(profile)
            path = store.folder / filename
            path.write_bytes(json.dumps(catalog).encode())
            setattr(rt, attr, path)
        return rt

    def attempt(self, spec):
        return dict(job_id=uuid4().hex, attempt_id=uuid4().hex, local_id=uuid4().hex,
                    issuer_node_id=str(uuid4()), request_sha256=jobs.request_digest(spec), spec=spec)

    def test_saved_snapshot_handles_response_loss_and_catalog_changes(self):
        sent = []
        remote_job = uuid4().hex
        def relay(path, payload):
            self.assertEqual(path, "/v1/jobs")
            sent.append(deepcopy(payload))
            if len(sent) == 1:
                raise ClusterError("coordinator_unreachable", 503)
            spec = {k: payload[k] for k in ("target_node_id", "kind", "inputs", "params")}
            return dict(job_id=remote_job, request_id=payload["request_id"], created=False,
                        request_sha256=jobs.request_digest(dict(spec, format=jobs.FORMAT)))
        self.source.agent.relay = relay
        with self.assertRaises(ClusterError) as lost:
            submitter.submit(self.source, self.body)
        self.assertEqual(lost.exception.reason, "submission_unconfirmed")
        self.source.catalog_path.write_bytes(b"{}")
        reply = submitter.submit(self.source, self.body)
        self.assertEqual(reply["job_id"], remote_job)
        self.assertEqual(sent[0], sent[1])
        with self.assertRaises(ClusterError) as conflict:
            submitter.submit(self.source, {**self.body, "params": {**self.body["params"], "name": "두번째"}})
        self.assertEqual(conflict.exception.reason, "request_conflict")
        with self.assertRaises(ClusterError) as changed_kind:
            submitter.submit(self.source, dict(self.body, kind="train_group"))
        self.assertEqual((changed_kind.exception.status, changed_kind.exception.reason), (409, "request_conflict"))
        self.assertEqual(len(sent), 2)
        with db.transaction(self.source.agent.store.path, write=False) as conn:
            row = conn.execute("SELECT spec,state FROM submissions").fetchone()
        self.assertEqual(row["state"], "confirmed")
        spec = json.loads(row["spec"])
        document = spec["params"]["document"]
        self.assertEqual(document["spacecraft"]["mass_kg"], 27.5)
        self.assertEqual(document["attitude"]["ground_stations"]["studio-gs"]["latitude_deg"], 27.5)
        self.assertNotIn("spacecraft_profile", document)
        self.assertNotIn("ground_station_profile", document)
        a = self.attempt(spec)
        with patch("stage2_web.cluster.capabilities._reference_data", return_value={"state": "ready"}):
            executors.prepare(self.runner, a)
        directory = self.runner.store.jobs / a["local_id"]
        actual = json.loads((directory / "configuration.json").read_bytes())
        self.assertEqual(actual["spacecraft"]["mass_kg"], 27.5)
        self.assertEqual(actual["attitude"]["ground_stations"]["studio-gs"]["latitude_deg"], 27.5)
        self.assertEqual(jobs.request_digest(submitter.json_config(actual)), spec["params"]["config_sha256"])
        request = json.loads((directory / "request.json").read_bytes())
        self.assertNotIn(submitter.KEY_HASHES, request)

    def test_validation_messages_redact_private_details_before_receipt(self):
        for problem, reason in ((ValueError(str(self.root / "input")), "invalid_generation"),
                                (ValueError("인증 token 확인 실패"), "invalid_generation"),
                                (OSError(str(self.root / "input")), "invalid_request")):
            with self.subTest(reason=reason), patch("stage2_web.submissions.generation_configuration",
                                                    side_effect=problem), self.assertRaises(ClusterError) as error:
                submitter.submit(self.source, self.body)
            self.assertEqual((error.exception.status, error.exception.reason), (400, reason))
            self.assertNotIn(str(problem), error.exception.payload()["error"])
            self.assertRegex(str(error.exception), "[가-힣]")
        with db.transaction(self.source.agent.store.path, write=False) as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM submissions").fetchone()[0], 0)

    def test_prepare_refuses_before_registration_and_lists_differences(self):
        spec = submitter._snapshot(self.source, self.body)
        a = self.attempt(spec)
        with patch("stage2_web.cluster.capabilities._reference_data", return_value={"state": "missing", "reason": "WMM"}):
            with self.assertRaises(ClusterError) as err:
                executors.prepare(self.runner, a)
        self.assertEqual((err.exception.reason, err.exception.details["missing"]), ("reference_data_missing", ["WMM"]))
        with patch("stage2_web.cluster.capabilities._reference_data", return_value={"state": "ready"}):
            wrong = deepcopy(spec)
            first = next(iter(wrong["params"]["references"]))
            wrong["params"]["references"][first] = "0" * 64
            with self.assertRaises(ClusterError) as err:
                executors.prepare(self.runner, self.attempt(wrong))
            self.assertEqual((err.exception.reason, err.exception.details["files"]), ("reference_mismatch", [first]))
            changed = deepcopy(spec)
            changed["params"]["document"]["spacecraft"]["mass_kg"] = 31.25
            with self.assertRaises(ClusterError) as err:
                executors.prepare(self.runner, self.attempt(changed))
            self.assertEqual((err.exception.reason, err.exception.details["changed_keys"]), ("config_mismatch", ["spacecraft"]))
            self.assertEqual(list(self.runner.store.jobs.glob("*/job.json")), [])
            with patch.object(self.runner.store, "submit", wraps=self.runner.store.submit) as register:
                executors.prepare(self.runner, a)
            self.assertEqual(register.call_count, 1)

    def synced_copy(self, live, drop_last=1):
        return write_synced_copy(live, drop_last)

    def tle_body(self):
        document = dict(self.body["params"]["document"], orbit_source="tle", attitude={"model": "sun_pointing"},
                        tle={"selection": "on_tle_arrival", "history_id": "BEE1012"})
        return dict(self.body, params=dict(name="TLE 생성", document=document))

    def test_tle_history_travels_with_the_job(self):
        # The coordinator synced a history that this node does not have. The node resolves the
        # job from the copy in the spec, so its configuration equals the coordinator's.
        coordinator_live = self.root / "one-live"
        count = self.synced_copy(coordinator_live)
        with patch("srcs.scenario.tle_catalog.TLE_LIVE_DIR", coordinator_live):
            spec = submitter._snapshot(self.source, self.tle_body())
        params = spec["params"]
        shipped = params["tle_history"]
        self.assertEqual((shipped["id"], shipped["label"], shipped["norad_cat_id"], len(shipped["pairs"])),
                         ("BEE1012", "BEE-1012", 100960, count))
        self.assertTrue(all(len(r) == 2 and "tle" in r for r in shipped["records"]))
        wire = json.dumps(spec)
        self.assertNotIn("tle.invalid", wire)
        self.assertEqual(set(params["references"]), {"bee1012_tle_history_20261124.tle", "sensor_model.jsonc",
                                                     "bee1012_bcn_receipts_20261125.csv"})
        a = self.attempt(spec)
        with patch("stage2_web.cluster.capabilities._reference_data", return_value={"state": "ready"}):
            executors.prepare(self.runner, a)
        actual = json.loads((self.runner.store.jobs / a["local_id"] / "configuration.json").read_bytes())
        self.assertEqual(actual["tle"]["catalog_size"], count)
        self.assertEqual(jobs.request_digest(submitter.json_config(actual)), params["config_sha256"])
        # The node's own catalog still resolves the release file.
        from stage2_web.submissions import generation_configuration
        document = {k: v for k, v in params["document"].items() if k != submitter.KEY_HASHES}
        _, local = generation_configuration(self.runner.store, {**document, "name": "x"},
                                            *submitter.catalog_paths(self.runner))
        self.assertEqual(local["tle"]["catalog_size"], count + 1)

    def test_tle_history_copy_is_checked(self):
        spec = submitter._snapshot(self.source, self.tle_body())
        with patch("stage2_web.cluster.capabilities._reference_data", return_value={"state": "ready"}):
            missing = deepcopy(spec)
            del missing["params"]["tle_history"]
            with self.assertRaises(ClusterError) as err:
                executors.prepare(self.runner, self.attempt(missing))
            self.assertEqual((err.exception.reason, err.exception.details["files"]), ("reference_mismatch", ["tle_history"]))
            for change in (lambda h: h.update(id="UEL-Y-Sys"), lambda h: h["pairs"][0].__setitem__(0, "1 short"),
                           lambda h: h.update(extra=1), lambda h: h["records"][0].update(fetched_utc="x"),
                           lambda h: h.update(norad_cat_id=True)):
                broken = deepcopy(spec)
                change(broken["params"]["tle_history"])
                with self.subTest(change=change), self.assertRaises(ClusterError) as err:
                    executors.prepare(self.runner, self.attempt(broken))
                self.assertEqual(err.exception.reason, "unsupported_spec")
            fewer = deepcopy(spec)
            fewer["params"]["tle_history"]["pairs"].pop()
            with self.assertRaises(ClusterError) as err:
                executors.prepare(self.runner, self.attempt(fewer))
            self.assertEqual(err.exception.reason, "config_mismatch")
            stray = submitter._snapshot(self.source, self.body)
            stray["params"]["tle_history"] = spec["params"]["tle_history"]
            with self.assertRaises(ClusterError) as err:
                executors.prepare(self.runner, self.attempt(stray))
            self.assertEqual(err.exception.reason, "unsupported_spec")
            self.assertEqual(list(self.runner.store.jobs.glob("*/job.json")), [])

    def test_tle_history_changed_while_submitting_is_refused(self):
        from stage2_web.cluster import tle_history

        real = tle_history.payload
        def synced_in_between(history, document):
            data = real(history, document)
            data["pairs"].pop()
            return data
        with patch.object(tle_history, "payload", side_effect=synced_in_between), self.assertRaises(ValueError):
            submitter._snapshot(self.source, self.tle_body())

    def test_deleted_synced_copy_falls_back_to_release_file(self):
        from srcs.scenario.tle_catalog import load_tle_histories

        live = self.root / "lost-live"
        self.synced_copy(live)
        _, histories = load_tle_histories(live_dir=live)
        self.assertEqual(histories["BEE1012"].path.parent.name, "snapshot-test")
        import shutil
        shutil.rmtree(live / "snapshot-test")
        _, histories = load_tle_histories(live_dir=live)
        self.assertEqual(histories["BEE1012"].path.name, "bee1012_tle_history_20261124.tle")
        (live / "current.json").write_text(json.dumps({"paths": {"BEE1012": "../outside.tle"}}), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_tle_histories(live_dir=live)

    def test_input_alias_equals_dependency_and_serves_original(self):
        import numpy as np
        from checks.stage2_artifact_cases import dataset, json_file
        from stage2_web.cluster.provider import _file_path, _source, verified_origin

        inv = self.source.inventory
        upload = uuid4().hex
        inv.store.uploads.mkdir(exist_ok=True)
        np.save(inv.store.uploads / (upload + ".npy"), np.ones((12, 6)))
        run_id = uuid4().hex
        directory = dataset(inv, run_id).parent.parent
        json_file(directory / "request.json", {"orbit_source": "external", "upload_id": upload})
        generated = artifacts.scan_item(inv, "generation", run_id)[0]["asset"]["dependencies"]["trajectory"]
        with db.transaction(inv.path) as conn:
            conn.execute("INSERT INTO job_inputs VALUES(?,?,?,?)", (uuid4().hex, generated, "trajectory", upload))
        inv.scan({("job_input", upload)})
        pinned = inv.lookup_item("trajectory", upload)
        self.assertEqual(pinned["scope"], "job_input")
        self.assertEqual(pinned["asset"]["asset_id"], generated)
        inv.set_shares({"selected": []})
        self.assertEqual(inv.lookup_asset("trajectory", upload), generated)
        root, _ = verified_origin(inv, generated)
        _, _, manifest = _source(inv, pinned, generated)
        self.assertEqual(_file_path(inv, root, pinned, manifest["files"][0]), inv.store.upload_path(upload))

    def test_trajectory_cache_validation_and_link(self):
        import numpy as np
        from stage2_web.cluster.cache import VerifiedCache

        cache = VerifiedCache(self.runner.store, self.runner.agent, None, safe_state(self.root / "keys"))
        cache.start()
        self.addCleanup(cache.close)
        dest = self.runner.store.uploads / (uuid4().hex + ".npy")
        def stage(array):
            buf = BytesIO()
            np.save(buf, array)
            payload = buf.getvalue()
            entry = dict(path="trajectory.npy", bytes=len(payload), sha256=sha256(payload).hexdigest())
            wire = artifacts.asset_manifest("trajectory", "orbit-studio-trajectory-npy/1", [entry])
            aid = sha256(wire).hexdigest()
            cache.file_path(aid, 0).write_bytes(payload)
            return aid, wire, payload

        for array in (np.ones((2, 6), dtype=np.float32), np.ones((2, 3)), np.asfortranarray(np.ones((2, 6))),
                      np.ones((1, 6)), np.full((2, 6), "x", dtype=object)):
            aid, wire, _ = stage(array)
            with self.assertRaises(cache_validation.CacheValidationError):
                cache.publish(aid, wire, {})
            self.assertFalse(cache.is_local(aid))
        aid, wire, payload = stage(np.ones((3, 6)))
        with patch.object(cache_validation, "MAX_ARRAY_BYTES", len(payload)-1):
            with self.assertRaises(cache_validation.CacheValidationError):
                cache.publish(aid, wire, {})
        self.assertFalse(cache.is_local(aid))
        cache.publish(aid, wire, {})
        with cache.lease(aid, "trajectory") as (root, _, _):
            executors.link_trajectory(root / "trajectory.npy", dest, aid, 2)
            original = dest.stat().st_mtime_ns
            executors.link_trajectory(root / "trajectory.npy", dest, aid, 2)
            self.assertEqual(dest.stat().st_mtime_ns, original)
            self.assertEqual(dest.read_bytes(), payload)
            with self.assertRaises(ClusterError) as err:
                executors.link_trajectory(root / "trajectory.npy", dest, aid, 9)
            self.assertEqual(err.exception.reason, "config_mismatch")
        for array in (np.zeros((3, 6)), np.full((2, 6), np.nan)):
            aid, wire, _ = stage(array)
            cache.publish(aid, wire, {})
            bad = dest.with_name(uuid4().hex + ".npy")
            with cache.lease(aid, "trajectory") as (root, _, _):
                with self.assertRaises(ClusterError) as err:
                    executors.link_trajectory(root / "trajectory.npy", bad, aid, len(array)-1)
                self.assertEqual(err.exception.reason, "invalid_trajectory")
            self.assertFalse(bad.exists())
        self.assertFalse(list(dest.parent.glob(".trajectory-*")))
