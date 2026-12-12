"""학습 노드의 TEST 입력, 분할 보존, 결과 반환을 두 앱에서 확인한다."""
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
import secrets
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from checks.cluster_harness import PROFILE
from checks.compare_options_fixture import _dataset, make_dataset, make_runtime
from checks.remote_test_asset_cases import RemoteTestAssetCases
from checks.remote_test_browser_cases import RemoteTestBrowser
from checks.remote_test_lifecycle_cases import RemoteTestLifecycle
from checks.remote_test_origin_cases import RemoteTestOriginCases
from checks.remote_test_arrays_cases import RemoteTestArrays
from checks.stage0_runtime import PROJECT, safe_state
from checks.stage8_preview import LOOPBACK
from checks.test_stage1_cluster_e2e import Node, wait_for
from checks.test_stage2_inventory_e2e import instrument_node
from checks import test_stage4_ledger as ledger
from srcs.datasets.collection_store import publish_version
from srcs.datasets.metadata import sha256_file, write_json


class RemoteTestPlacement(unittest.TestCase):
    def test_empty_test_split_is_rejected_for_both_remote_sources(self):
        from checks.batch_fixtures import isolated_layout
        from checks.stage2_catalog_cases import CatalogCases
        from stage2_web.cluster import submitter
        from stage2_web.cluster.agent import AgentStore
        from stage2_web.cluster.errors import ClusterError
        from stage2_web.cluster.inventory import Inventory
        from stage2_web.runs import RunStore

        layout = self.enterContext(isolated_layout())
        dataset = "project-600s"
        root = layout.state / "data/sensor_600s"
        _dataset(root, 70, ["TRAIN", "VAL"], rotating=True, first=1)
        self.assertEqual(json.loads((root / "split_lock.json").read_bytes())["test"], [])

        base = make_runtime(layout.runtime, duration=70)
        doc = json.loads((layout.collections / base / "manifest.json").read_bytes())
        doc["members"] = [m for m in doc["members"] if m["split"] != "TEST"]
        doc["groups"] = [g for g in doc["groups"] if g["split"] != "TEST"]
        doc["counts"]["TEST"] = dict(groups=0, datasets=0, windows=0)
        collection = publish_version(layout, doc)["id"]

        store = RunStore(layout.runtime, start=False, layout=layout)
        self.addCleanup(store.close)
        agent = SimpleNamespace(store=AgentStore(layout.runtime / "cluster" / "agent.sqlite3"))
        inventory = Inventory(agent, store, store.training)
        scopes = [("project_dataset", dataset), ("collection", collection)]
        inventory.set_shares({"selected": [dict(scope=s, local_id=k) for s, k in scopes]})
        inventory.scan(scopes)
        catalog = CatalogCases()
        self.addCleanup(catalog.doCleanups)
        catalog.setUp()
        state, rows, _ = inventory.snapshot()
        catalog.snapshot(rows, seq=state["seq"])
        agent.relay = lambda path: catalog.co.dispatch("GET", path, {}, catalog.der)
        runtime = SimpleNamespace(agent=agent, store=store)
        for kind, key in (("dataset", dataset), ("collection", collection)):
            with self.subTest(kind=kind):
                item = inventory.lookup_item(kind, key)
                self.assertIsNotNone(item["asset"])
                self.assertGreater(item["summary"]["train_windows"], 0)
                self.assertGreater(item["summary"]["validation_windows"], 0)
                self.assertEqual(item["summary"]["test_windows"], 0)
                self.assertFalse(item["usable_for_training"])
                self.assertEqual(item["reason"], "missing_test_windows")
                self.assertIsNone(inventory.lookup_item("test_windows", key))
                source = dict(kind=kind, asset_id=item["asset"]["asset_id"])
                published, = catalog.read(f"kind={kind}&asset={source['asset_id']}")["assets"]
                self.assertIs(published["usable_for_training"], False)
                alias, = [a for a in published["aliases"] if a["origin_node_id"] == catalog.net["node_id"]
                          and a["kind"] == kind and a["local_id"] == key]
                self.assertIs(alias["usable_for_training"], False)
                self.assertEqual(alias["reason"], "missing_test_windows")
                for job_kind in ("train_single", "train_group"):
                    with self.subTest(job_kind=job_kind), self.assertRaisesRegex(ClusterError, "TEST 창이 없어") as caught:
                        submitter.submit(runtime, dict(kind=job_kind, target_node_id=catalog.net["node_id"],
                                                      params=dict(source=source, start="raw60")))
                    self.assertEqual(caught.exception.reason, "invalid_training")

    def test_snapshot_requires_matching_shared_windows(self):
        from stage2_web.cluster.training_spec import _test_windows

        origin = dict(origin_node_id="one", local_id="original")
        source = "1"*64
        alias = dict(origin, kind="test_windows", summary={"source_asset_id": source})
        wrong = [dict(alias, origin_node_id="two"), dict(alias, local_id="other"),
                 dict(alias, summary={"source_asset_id": "2"*64})]
        assets = [dict(asset_id="a"*64, kind="test_windows", aliases=wrong)]
        runtime = SimpleNamespace(agent=SimpleNamespace(relay=lambda _: dict(assets=assets, next_cursor=None)))
        with self.assertRaisesRegex(ValueError, "TEST 창 공유"):
            _test_windows(runtime, source, origin)
        assets.append(dict(asset_id="b"*64, kind="test_windows", aliases=[alias]))
        self.assertEqual(_test_windows(runtime, source, origin), "b"*64)

    def test_downgrade_blocks_submission_and_claim(self):
        case = ledger.JobLedgerCases()
        self.addCleanup(case.doCleanups)
        case.setUp()
        spec = json.loads((PROJECT / "checks/fixtures/stage5_jobs.json").read_bytes())[0]["spec"]
        body = dict(case.body, kind=spec["kind"], inputs=dict(spec["inputs"], test_windows="9"*64), params=spec["params"])
        kinds = ["train_single", "evaluate_valid"]
        case.beat(kinds=kinds)
        case.reject("target_no_test_evaluation", 409, case.post, "jobs", body)
        case.beat(kinds=[*kinds, "evaluate_test"])
        jid = case.post("jobs", body)["job_id"]
        case.beat(kinds=kinds)
        self.assertEqual(case.get("jobs/" + jid)["wait_reason"], "target_no_test_evaluation")
        claim = dict(session_id=case.session, protocol_version=1, active=[], cursor=0, free=dict(generate=0, train=1))
        self.assertFalse(case.post("claims", claim, case.target)["attempts"])
        case.beat(kinds=[*kinds, "evaluate_test"])
        self.assertEqual(case.post("claims", claim, case.target)["attempts"][0]["job_id"], jid)


class RemoteTestRoundTrip(unittest.TestCase):
    def collection_fixture(self, runtime):
        first = make_runtime(runtime, duration=70)
        doc = json.loads((runtime / "collections" / first / "manifest.json").read_bytes())
        member = next(m for m in doc["members"] if m["split"] == "TEST")
        additional = "e"*32
        directory = runtime / "jobs" / additional
        data = directory / "data/stage3"
        epoch, rows = _dataset(data, 70, ["UNASSIGNED", "UNASSIGNED"], rotating=True, first=12)
        write_json(directory / "job.json", dict(id=additional, status="done", name="추가 TEST 자료"))
        refs = [dict(id=r["id"], start_s=r["start_s"], end_s=r["end_s"], source_split=r["split"]) for r in rows]
        doc["members"].append(dict(member, id=additional, label="추가 TEST 자료", epoch_utc=epoch,
                                   manifest_sha256=sha256_file(data / "manifest.json"), windows=refs))
        doc["groups"].append(dict(id="extra", split="TEST", dataset_ids=[additional]))
        doc["counts"]["TEST"] = dict(groups=2, datasets=2, windows=3)
        return publish_version(runtime, dict(doc, preview_token="b"*64))["id"]

    def test_two_apps_and_baseline(self):
        self.round_trip(node_owns_data=False)

    def test_two_apps_without_original(self):
        self.round_trip(node_owns_data=True)

    def round_trip(self, *, node_owns_data):
        with TemporaryDirectory(dir=safe_state(os.environ["TEMP"])) as tmp, ExitStack() as stack:
            parent = Path(tmp)
            origin, target = [Node(parent, n, set()) for n in (1, 2)]
            owner = target if node_owns_data else origin
            dataset = "project-600s"
            dataset_root = make_dataset(owner.state / "data/sensor_600s", duration=70)
            source_runtime = owner.state / "runtime"
            collection = self.collection_fixture(source_runtime)
            runtime = origin.state / "runtime"
            for path in (source_runtime / "jobs").glob("*/job.json"):
                write_json(path, dict(json.loads(path.read_bytes()), created_at="2026-01-01T00:00:00Z"))
            with (origin.temp / "sitecustomize.py").open("a", encoding="utf8") as setup:
                setup.write("""
if "stage2_web.server" in sys.orig_argv:
    from stage2_web import heldout_evaluation
    def unexpected_calculation(*args, **kwargs):
        (root / "unexpected-calculation").touch()
        raise AssertionError("원본 PC에서 TEST를 다시 계산했습니다.")
    heldout_evaluation._calculate = unexpected_calculation
""")
            with (target.temp / "sitecustomize.py").open("a", encoding="utf8") as setup:
                setup.write("""
if "stage2_web.test_evaluation_worker" in sys.orig_argv:
    from stage2_web import heldout_evaluation
    original_test_data = heldout_evaluation._test_data
    def hold_after_open(*args, **kwargs):
        if (root / "hold-test").is_file():
            (root / "opened-test").touch()
            while (root / "hold-test").is_file():
                time.sleep(.05)
        return original_test_data(*args, **kwargs)
    heldout_evaluation._test_data = hold_after_open
""")
            for app in (origin, target):
                instrument_node(app)
                app.extra_env.update(BSK_SUPPORT_DATA_CACHE=str(app.root / "bsk"),
                                     MPLCONFIGDIR=str(app.root / "mpl"), TORCH_HOME=str(app.root / "torch"))
                stack.callback(app.stop)
                app.start(port=0, direct_python=True, separate_console_group=True)
            network = origin.ok("network", dict(LOOPBACK, name="합성 자료 평가", label="원본"))
            enrollment = target.ok("join", dict(label="학습 PC", endpoint=network["endpoint"],
                                   invite_code=origin.invite()["invite_code"], ca_fingerprint=network["ca_fingerprint"]))
            origin.ok("approve", dict(enrollment_id=enrollment["enrollment_id"], permissions=["read", "execute", "serve", "submit"]))
            node = wait_for("노드 등록", lambda: target.ok("status").get("node_id"), 45)
            for app in (origin, target):
                app.ok("provider", LOOPBACK)
            wait_for("노드 기능", lambda: any(n["node_id"] == node and "evaluate_test" in
                     (n.get("capabilities") or {}).get("job_kinds", ()) for n in origin.ok("nodes")["nodes"]), 60)
            owner.ok("shares", dict(selected=[dict(scope="project_dataset", local_id=dataset),
                                              dict(scope="collection", local_id=collection)]))
            owner.ok("rescan", {})
            for kind, key in (("dataset", dataset), ("collection", collection)):
                with self.subTest(kind=kind):
                    def asset():
                        return next((a for a in origin.ok("catalog?kind=test_windows")["assets"]
                                     if any(x["local_id"] == key for x in a["aliases"])), None)
                    windows = wait_for(kind + " TEST 창 공유", asset, 90)
                    source_id = next(a["summary"]["source_asset_id"] for a in windows["aliases"] if a["local_id"] == key)
                    if kind == "dataset" and not node_owns_data:
                        (target.root / "hold-test").touch()
                    job = owner.ok("jobs", dict(kind="train_single", target_node_id=node, request_id=secrets.token_hex(16),
                                    params=dict(source=dict(kind=kind, asset_id=source_id), profile=PROFILE, mode="raw",
                                                features=False, start="raw60", threads=1, batch=1, cache_mib=0,
                                                passes=1, rounds=1, warmup=0, validate_every=1)))
                    if kind == "dataset" and not node_owns_data:
                        self.restart_after_open(target, job["job_id"], {source_id, windows["asset_id"]})
                    def finished():
                        doc = origin.ok("jobs/" + job["job_id"])
                        self.assertNotIn(doc["status"], ("failed", "cancelled", "unknown"), doc.get("reason"))
                        return doc["result"] if doc["status"] == "succeeded" else None
                    result = wait_for(kind + " 학습과 TEST", finished, 300)
                    test = result["run"]["test"]
                    self.assertEqual((test["state"], test["node_id"]), ("complete", node), test["error"])
                    model = result["run"]["result_asset_id"]
                    shared = next(a for a in origin.ok("catalog?kind=test_evaluation_result")["assets"]
                                  if a["asset_id"] == test["asset_id"])
                    self.assertEqual(shared["dependencies"], {"training_result": model})
                    def brought():
                        code, doc = origin.raw("import", dict(kind="training_result", asset_id=model), timeout=90)
                        self.assertTrue(200 <= code < 300, doc.get("reason"))
                        self.assertNotEqual(doc["state"], "failed", doc.get("reason"))
                        return doc if doc.get("state") == "imported" else None
                    imported = wait_for(kind + " 모델과 TEST 받기", brought, 120)
                    run = origin.state / "runs" / imported["local_id"]
                    marker = json.loads((run / "test-evaluation.json").read_bytes())
                    self.assertEqual((marker["state"], marker.get("node_id")), ("complete", node), marker.get("fallback"))
                    received_folder = runtime / "test-evaluations" / marker["id"]
                    self.assertEqual([p.name for p in received_folder.iterdir()], ["result.json"])
                    saved = json.loads((received_folder / "result.json").read_bytes())
                    self.assertEqual(saved["arrays"], dict(state="remote", node_id=node))
                    self.assertEqual(marker["arrays"], saved["arrays"])
                    self.assertEqual(saved["evaluated_by"]["node_id"], node)
                    proof = target.state / "runtime/test-evaluations" / marker["id"] / "identity/test_windows.asset.json"
                    self.assertEqual(sha256_file(proof), windows["asset_id"])
                    if kind == "collection":
                        original = json.loads((source_runtime / "collections" / key / "manifest.json").read_bytes())
                        members = [m for m in original["members"] if m["split"] == "TEST"]
                        self.assertEqual(saved["member_manifests"], {m["id"]: m["manifest_sha256"] for m in members})
                        self.assertEqual([(r["dataset_id"], r["directory"], r["window_ids"]) for r in saved["members"]],
                                         [(m["id"], f"member-{i}", [w["id"] for w in m["windows"]])
                                          for i, m in enumerate(members)])
                    journal = [json.loads(line) for line in (runtime / "test-evaluations/openings.jsonl").read_bytes().splitlines()]
                    received, = [r for r in journal if r["id"] == marker["id"]]
                    self.assertEqual(received["received_at"], saved["received_at"])
                    self.assertEqual(received["opened_at"], saved["opened_at"])
                    self.assertFalse((origin.root / "unexpected-calculation").exists())
                    self.fetch_arrays(origin, target, received_folder, shared, kind, run,
                                      disconnect=node_owns_data and kind == "collection")
                    if node_owns_data:
                        self.assertFalse((origin.state / "data/sensor_600s/manifest.json").exists())
                        self.assertFalse((runtime / "collections" / collection / "manifest.json").exists())
                    else:
                        self.baseline(parent / ("baseline-" + kind), target, result["local_id"], dataset_root, runtime, kind, key)

    def fetch_arrays(self, receiver, target, folder, summary, kind, run, *, disconnect):
        asset, = receiver.ok("catalog?kind=test_evaluation_arrays&test_evaluation_result=" + summary["asset_id"])["assets"]
        self.assertEqual(asset["dependencies"], {"test_evaluation_result": summary["asset_id"]})
        source = target.state / "runtime/test-evaluations" / folder.name
        identity = {p.relative_to(source).as_posix(): p.stat().st_size for p in (source / "identity").rglob("*.json")}
        self.assertTrue(identity)
        self.assertEqual(sum(identity.values()) + (source / "result.json").stat().st_size, summary["bytes"])
        expected = {p.relative_to(source): p.read_bytes() for p in source.rglob("*.npz")}
        self.assertTrue(expected)
        self.assertEqual(sum(map(len, expected.values())), asset["bytes"])
        print(f"{kind} summary={summary['bytes']} arrays={asset['bytes']} identity={identity}")
        self.assertFalse(any(r["asset_id"] == asset["asset_id"] for r in receiver.ok("transfers")["requests"]))
        if disconnect:
            target.stop()
            def offline():
                result = receiver.ok("test_arrays", {"id": folder.name})
                return result if result["state"] != "transferring" else None
            offline_result = wait_for("그래프 자료 노드의 연결 끊김", offline, 60)
            self.assertEqual(offline_result["state"], "unavailable")
            self.assertEqual(offline_result["arrays"]["detail"], "그래프 자료가 있는 노드(학습 PC)가 꺼져 있습니다")
            self.assertEqual(json.loads((run / "test-evaluation.json").read_bytes())["state"], "complete")
            target.start(port=0, direct_python=True, separate_console_group=True)
        def fetched():
            body = {"all": True} if kind == "collection" else {"id": folder.name}
            result = receiver.ok("test_arrays", body)
            if disconnect and result["state"] == "unavailable":
                return False
            self.assertIn(result["state"], ("available", "transferring"), result)
            return result["state"] == "available"
        wait_for("그래프 자료 받기", fetched, 90)
        self.assertEqual({p.relative_to(folder): p.read_bytes() for p in folder.rglob("*.npz")}, expected)
        self.assertEqual(json.loads((folder / "result.json").read_bytes())["arrays"], {"state": "local"})
        self.assertEqual(json.loads((run / "test-evaluation.json").read_bytes())["arrays"], {"state": "local"})
        before = len(receiver.ok("transfers")["requests"])
        self.assertEqual(receiver.ok("test_arrays", {"all": True}), dict(state="available", items=[]))
        self.assertEqual(len(receiver.ok("transfers")["requests"]), before)

    def restart_after_open(self, target, job_id, inputs):
        from stage2_web.cluster.cache import PROTECTED_INPUTS

        opened = target.root / "opened-test"
        runtime = target.state / "runtime"
        journal = runtime / "test-evaluations/openings.jsonl"
        uri = (target.cluster / "agent.sqlite3").as_uri() + "?mode=ro"

        def check_inputs(*, running):
            with closing(sqlite3.connect(uri, uri=True)) as conn:
                row = conn.execute("SELECT local_id, spec, state FROM execution_inbox WHERE job_id=?", (job_id,)).fetchone()
                self.assertIsNotNone(row)
                key, spec, state = row
                self.assertIn(state, ("reserved", "preparing", "registered", "running"))
                self.assertEqual(set(json.loads(spec)["inputs"].values()), inputs)
                query = "SELECT asset_id FROM cache_leases" if running else PROTECTED_INPUTS + " SELECT id FROM protected"
                self.assertTrue(inputs.issubset({r[0] for r in conn.execute(query)}))
            return key

        def snapshot(paths):
            return [(p.stat().st_mtime_ns, sha256_file(p)) for p in paths]

        try:
            wait_for("학습 노드의 첫 TEST 개봉", opened.is_file, 240)
            key = check_inputs(running=True)
            log = runtime / "stage9" / key / "worker.log"
            weight = target.state / "runs/web_stage9" / key / "best.pt"
            selected = snapshot((log, weight))
            original = journal.read_bytes()
            self.assertEqual(len(original.splitlines()), 1)
            first = json.loads(original)["id"]
            result = journal.parent / first / "result.json"
            first_state = result.read_bytes()
            target.stop()
            saved = json.loads((log.parent / "job.json").read_bytes())
            self.assertEqual((saved["status"], saved["test_evaluation"]["state"]), ("running", "running"))
            self.assertEqual(check_inputs(running=False), key)
            opened.unlink()
            target.start(port=0, direct_python=True, separate_console_group=True)
            wait_for("재시작한 학습 노드의 두 번째 TEST 개봉", opened.is_file, 180)
            self.assertEqual(check_inputs(running=True), key)
            self.assertEqual(snapshot((log, weight)), selected)
            self.assertEqual(result.read_bytes(), first_state)
            current = journal.read_bytes()
            self.assertTrue(current.startswith(original))
            self.assertEqual(len(current.splitlines()), 2)
            self.assertNotEqual(json.loads(current.splitlines()[1])["id"], first)
        finally:
            (target.root / "hold-test").unlink(missing_ok=True)

    def baseline(self, out, target, key, dataset_root, runtime, kind, source_id):
        from checks.compare_default_training import compare_values
        from srcs.training.artifacts import load_checkpoint

        work = target.state / "runtime/stage9" / key
        worker = json.loads((work / "worker.json").read_bytes())
        if kind == "dataset":
            manifest = json.loads((dataset_root / "manifest.json").read_bytes())
            forbidden = [p for row in manifest["records"] if row["split"] == "TEST"
                         for p in (dataset_root / row["truth"]).parent.iterdir() if p.is_file()]
            self.assertTrue(all(not (Path(worker["dataset"]) / p.relative_to(dataset_root)).exists() for p in forbidden))
        else:
            doc = json.loads((runtime / "collections" / source_id / "manifest.json").read_bytes())
            members = [m for m in doc["members"] if m["split"] == "TEST"]
            self.assertTrue(all(m["id"] not in worker["member_roots"] for m in members))
            forbidden = [p for m in members for p in (runtime / "jobs" / m["id"] / "data/stage3/windows").rglob("*")
                         if p.is_file()]
        self.assertTrue(forbidden)
        inputs = {sha256_file(p) for root in [worker["dataset"], *worker["member_roots"].values()]
                  for p in Path(root).rglob("*") if p.is_file()}
        self.assertTrue(inputs.isdisjoint(sha256_file(p) for p in forbidden))
        out.mkdir()
        write_json(out / "worker.json", dict(worker, output=str(out / "run"), result_path=str(out / "selection.json")))
        base = PROJECT / ".tmp/base-8266fca"
        proc = subprocess.run([sys.executable, "-B", "-m", "stage2_web.stage9_worker", str(out)], cwd=base,
                              env=dict(os.environ, PYTHONPATH="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                                       OPENBLAS_NUM_THREADS="1"), capture_output=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf8", errors="replace")[-800:])
        previous, current = out / "run", Path(worker["output"])
        self.assertEqual((previous / "validation.jsonl").read_bytes(), (current / "validation.jsonl").read_bytes())
        self.assertEqual(json.loads((out / "selection.json").read_bytes())["best_round"],
                         json.loads((current / "web_result.json").read_bytes())["best_round"])
        compare_values(load_checkpoint(previous / "best.pt"), load_checkpoint(current / "best.pt"), "선정 모델")
