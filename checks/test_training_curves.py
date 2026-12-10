"""Training-curve HTTP data and verified curve-only imports."""
from contextlib import closing, nullcontext
from email.message import Message
import hashlib
import io
import json
import os
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.parse import parse_qs

from checks.stage0_runtime import safe_state
from srcs.configs.paths import StorageLayout
from stage2_web.cluster import artifacts, imports, result_views
from stage2_web.cluster.errors import ClusterError
from stage2_web.cluster.training_curve import GATE_FILES, curve_bytes
from stage2_web.server import Handler
from stage2_web.training_curves import imported_curve_runs


class TrainingCurves(unittest.TestCase):
    def setUp(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        temp = self.enterContext(tempfile.TemporaryDirectory(dir=os.environ["TEMP"]))
        self.root = safe_state(temp)
        self.layout = StorageLayout(self.root / "runtime", self.root)
        self.store = SimpleNamespace(layout=self.layout, training=None)
        self.key = "a" * 32
        self.run = "web_stage9/" + self.key
        self.folder = self.layout.runs / self.run
        self.folder.mkdir(parents=True)
        self.handler = SimpleNamespace(command="GET", store=self.store, _json=lambda code, value: (code, value))

    def api(self, run=None, query=""):
        code, curve = Handler._stage9_request(self.handler, "/api/stage9/runs/" + (run or self.run) + "/curve", query)
        self.assertEqual(code, 200)
        return curve

    def rows(self, name, rows):
        (self.folder / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def test_complete_and_reduced_curve(self):
        self.rows("pretrain", [{"validation": {"step": 0, "value": 1.8}},
                  *[dict(step=n, objective=n * 0.1, lg=.2, lm=.3, ld=.4, clip=.5, gradient_norm=20)
                    for n in range(1, 61)], {"validation": {"step": 50, "value": .6}}])
        phases = [dict(phase="gain", branch=1, objective=3, att=.3, gradient_norm=4, clip=1),
                  dict(phase="sensor", objective=2, lg=.2, lm=.1, ld=.5, att=.2, gradient_norm=12, clip=.8)]
        self.rows("training", [dict(round=n, phases=phases) for n in range(1, 51)])
        validations = [dict(round=n, mean_rms_deg=.5, window_rms_deg=[.3, .7], eligible=n > 10)
                       for n in range(10, 51, 10)]
        self.rows("validation", validations)
        (self.folder / "web_result.json").write_text('{"selected_step":33,"best_round":27}', encoding="utf-8")
        curve = self.api()
        self.assertEqual(len(curve["pretrain"]), 62)
        self.assertEqual(curve["pretrain"][1], dict(step=1, objective=.1, lg=.2, lm=.3, ld=.4, clip=.5, gradient_norm=20))
        self.assertEqual(len(curve["training"]), 50)
        self.assertEqual(curve["training"][3], dict(round=4, phases=phases, loss=3))
        self.assertEqual(curve["validation"], validations)
        reduced = self.api(query="max_points=8")
        self.assertEqual(reduced["validation"], validations)
        self.assertEqual([p for p in reduced["pretrain"] if "validation" in p],
                         [{"step": 0, "validation": 1.8}, {"step": 50, "validation": .6}])
        for series, axis, selection in (("training", "round", 27), ("pretrain", "step", 33)):
            self.assertEqual(reduced["selected_" + axis], selection)
            self.assertTrue(any(r[axis] == selection for r in reduced[series]))
            self.assertLess(len(reduced[series]), len(curve[series]))

    def test_growing_log(self):
        path = self.folder / "training.jsonl"
        path.write_bytes(b'{"round":1,"loss":3}\n{"round":2,"loss":')
        self.assertEqual(self.api()["training"], [dict(round=1, loss=3)])
        with path.open("ab") as stream:
            stream.write(b'1}\n')
        self.assertEqual(self.api()["training"], [dict(round=1, loss=3), dict(round=2, loss=1)])
        with path.open("ab") as stream:
            stream.write(b'invalid\n')
        with self.assertRaisesRegex(ValueError, "로그"):
            self.api()

    def test_reduction_keeps_gradients_and_branches(self):
        phases = lambda n: [
            dict(phase="gain", branch=n % 2, objective=10 if n % 2 else 0, gradient_norm=2, clip=1),
            dict(phase="sensor", objective=1, gradient_norm=100 if n == 37 else 1, clip=.1 if n == 37 else 1)]
        self.rows("training", [dict(round=n, phases=phases(n)) for n in range(1, 1001)])
        rows = self.api(query="max_points=64")["training"]
        self.assertLessEqual(len(rows), 64)
        self.assertEqual({row["phases"][0]["branch"] for row in rows}, {0, 1})
        self.assertTrue(any(row["round"] == 37 and row["phases"][1]["clip"] == .1 for row in rows))

    def test_idle_run_and_invalid_requests(self):
        self.folder.rmdir()
        queued = self.layout.training_jobs / self.key
        queued.mkdir(parents=True)
        (queued / "job.json").write_text("{}", encoding="utf-8")
        self.assertEqual(self.api()["training"], [])
        for query in ("max_points=0", "max_points=-1", "max_points=4097"):
            with self.subTest(query=query), self.assertRaises(ValueError):
                self.api(query=query)
        with self.assertRaises(ValueError):
            self.api("../" + self.key)

    def test_imported_model_selection_count_from_gracefo_worker(self):
        from stage2_web.stage9_worker import _train

        model_id = imports.local_run_id("7" * 64)
        directory = self.layout.runs / model_id
        directory.mkdir(parents=True)
        request = dict(mode="sensor", profile="시험", cache_mib=0, name="원격 실행",
                       threads=1, batch=1, pretrain_updates=1)
        worker = dict(request=request, source={"kind": "collection"}, member_roots={}, dataset="",
                      output=str(directory))
        (self.root / "worker.json").write_text(json.dumps(worker), encoding="utf-8")
        config = dict(selected_validation_windows=19, selected_step=1, pretrain_updates=1)
        (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
        for gracefo in (False, True):
            with self.subTest(gracefo=gracefo):
                data = SimpleNamespace(requires_filter_scales=gracefo)
                _train(self.root, Mock(return_value=data), Mock(), None, Mock(return_value={}))
                result = json.loads((directory / "web_result.json").read_bytes())
                model = SimpleNamespace(label=request["name"], training_source=None, validation_window_count=19)
                expected = dict(id=model_id, name=request["name"], asset_id=None)
                if gracefo:
                    self.assertIs(result["gracefo"], True)
                    self.assertEqual(result["selected_validation_windows"], config["selected_validation_windows"])
                    expected["selected_validation_windows"] = config["selected_validation_windows"]
                else:
                    self.assertNotIn("gracefo", result)
                    self.assertNotIn("selected_validation_windows", result)
                with patch("stage2_web.stage9_checkpoints.inspect_checkpoint", return_value=model):
                    self.assertEqual(imported_curve_runs(self.store), [expected])
                    model.validation_window_count = None
                    self.assertNotIn("selected_validation_windows", imported_curve_runs(self.store)[0])

    def test_import_repair_and_hash_verification(self):
        model = "3" * 64
        local = imports.local_run_id(model)
        target = self.layout.runs / local
        target.mkdir(parents=True)
        (target / "config.json").write_bytes(b'{"rounds":1}')
        self.rows("training", [dict(round=1, phases=[dict(phase="gain", branch=0, objective=2, clip=.5)])])
        wire = curve_bytes(self.folder, dict(selected_round=1), lambda path: path.exists())
        manifest = artifacts.asset_manifest("training_curve", "orbit-studio-training-curve/1", [
            dict(path="curve.json", bytes=len(wire), sha256=hashlib.sha256(wire).hexdigest())])
        aid = hashlib.sha256(manifest).hexdigest()
        origin = dict(node_id="node", run_id=self.run)
        db_path = self.root / "agent.sqlite3"
        with closing(sqlite3.connect(db_path)) as conn:
            conn.executescript(imports.SCHEMA)
        history = dict(origin_node_id="node", local_run_id=self.key, curve_asset_id=aid, result_asset_id=model)
        def catalog(action, body):
            self.assertEqual(action, "catalog")
            self.assertEqual(parse_qs(body["query"])["asset"], [model])
            return {"histories": [history]}

        runtime = SimpleNamespace(store=self.store, action=catalog, transfers=object(),
                                  agent=SimpleNamespace(store=SimpleNamespace(path=db_path, read=lambda: dict(permissions=["read"]))),
                                  cache=SimpleNamespace(lease=lambda *a, **k: nullcontext(
                                      (self.folder, {"source": "cluster_cache", "origin": origin}, {}))))
        self.store.cluster_runtime = runtime
        body = dict(kind="training_result", asset_id=model)
        with patch.object(imports, "_model", return_value=local), patch.object(result_views, "curve_file", return_value=wire):
            self.assertEqual(imports.bring(runtime, body)["local_id"], local)
        path = target / "curve.json"
        self.assertEqual(path.read_bytes(), wire)
        data = self.api(local)
        self.assertTrue(data["curve_available"])
        self.assertEqual(data["source"], "imported")
        self.assertEqual(data["training"][0]["phases"], [dict(objective=2)])
        with patch("stage2_web.stage9_checkpoints.inspect_checkpoint", return_value=SimpleNamespace(label="원격 실행", training_source=None)):
            self.assertEqual(imported_curve_runs(self.store), [dict(id=local, name="원격 실행", asset_id=model)])
        path.unlink()
        self.assertFalse(self.api(local)["curve_available"])
        with patch.object(imports, "_model", side_effect=AssertionError("model should not be copied")), \
             patch.object(result_views, "curve_file", return_value=wire + b"extra"):
            with self.assertRaises(ClusterError) as error:
                imports.bring(runtime, dict(body, curve_only=True))
            self.assertEqual(error.exception.reason, "hash_mismatch")
        self.assertFalse(path.exists())
        with patch.object(result_views, "curve_file", return_value=wire):
            self.assertTrue(imports.bring(runtime, dict(body, curve_only=True))["curve_available"])
        self.assertEqual(path.read_bytes(), wire)

    def test_result_view_grant_reads_exact_curve_bytes(self):
        wire = curve_bytes(self.folder, {}, lambda path: path.exists())
        digest = hashlib.sha256(wire).hexdigest()
        manifest = artifacts.asset_manifest("training_curve", "orbit-studio-training-curve/1", [
            dict(path="curve.json", bytes=len(wire), sha256=digest)])
        aid = hashlib.sha256(manifest).hexdigest()
        path = self.root / "transfer.sqlite3"
        with closing(sqlite3.connect(path)) as conn:
            conn.executescript("""
                CREATE TABLE transfer_metrics(direction,kind,peer_node_id,asset_id,bytes,
                    PRIMARY KEY(direction,kind,peer_node_id,asset_id));
                CREATE TABLE result_failures(network_id,generation,asset_id,node_id,observed_at,reason,
                    PRIMARY KEY(network_id,generation,asset_id,node_id));""")
        state = dict(state="active", permissions=["read"], network_id="network", generation=1)
        agent = SimpleNamespace(store=SimpleNamespace(read=lambda: state, path=path), receiving_view=nullcontext)
        plan = Mock(return_value=[dict(state="granted", provider=dict(node_id="provider"))])
        transfer = SimpleNamespace(path=path, _plan=plan, _manifest=lambda item: (manifest, json.loads(manifest)))
        runtime = SimpleNamespace(agent=agent, transfers=transfer, clone=False, awaiting_session=False, clock=lambda: 1)
        for content in (wire, b"!" * len(wire)):
            response = io.BytesIO(content)
            response.status, response.headers = 200, Message()
            response.headers["ETag"] = '"' + digest + '"'
            response.headers["Content-Length"] = str(len(wire))
            transfer._response = lambda item, filename: response
            if content == wire:
                self.assertEqual(result_views.curve_file(runtime, aid), wire)
                plan.assert_called_once_with(aid, [], [], purpose="view")
            else:
                with self.assertRaises(ClusterError) as failed:
                    result_views.curve_file(runtime, aid)
                self.assertEqual(failed.exception.reason, "result_unavailable")

    def test_gate_result_and_curve_only_repair(self):
        from stage2_web.cluster.cache_validation import CacheValidationError, model_origin, verify_tree
        gate, log = GATE_FILES
        row = dict(cycle=1, train_loss=.4, selection_loss=.5, parameters={"c": 2.})
        self.rows("mag_gate_pretrain", [row])
        digest = lambda b: hashlib.sha256(b).hexdigest()
        weights = b"selected gate"
        cfg = {"mag_gate_file": gate, "mag_gate_sha256": digest(weights), "sensor_nn": True}
        for name, contents in [(gate, weights), ("best.pt", b"gain checkpoint"),
                               ("config.json", json.dumps(cfg).encode()), ("web_result.json", b"{}")]:
            (self.folder / name).write_bytes(contents)
        bundle = {name: (self.folder / name).read_bytes() for name in GATE_FILES}
        files = [dict(path=p.name, bytes=p.stat().st_size, sha256=digest(p.read_bytes())) for p in self.folder.iterdir()]
        wire = artifacts.asset_manifest("training_result", "stage9-split/1", files)
        manifest = json.loads(wire)
        from stage2_web.cluster import artifact_scanners
        ctx = SimpleNamespace(exports=self.root / "exports", training=SimpleNamespace(output=self.folder.parent),
                              hash_file=lambda p: digest(p.read_bytes()), validate_model=lambda _: dict(
                                  filename="best.pt", kind="split", checkpoint_sha256=digest(b"gain checkpoint")))
        job = dict(id=self.key, status="done", request={"mode": "frozen", "mag_gate_training": "frozen"})
        scanned_model, scanned_curve = artifact_scanners._training_job(ctx, job)
        self.assertEqual(scanned_model["asset"]["asset_id"], digest(wire))
        origin = model_origin(manifest, dict(run_id=self.run, node_id="00000000-1111-2222-3333-444444444444"))
        self.assertEqual(origin["sha256"], digest(b"gain checkpoint"))
        verify_tree(self.folder, manifest, None)
        record = self.api()["mag_gate_pretrain"]
        self.assertEqual(record, [dict(cycle=1, train_loss=.4, selection_loss=.5)])
        curve = curve_bytes(self.folder, {}, lambda path: path.is_file())
        self.assertEqual(json.loads(curve)["mag_gate_pretrain"], record)
        asset_id = imports._curve_digest(curve, bundle)
        self.assertEqual(scanned_curve["asset"]["asset_id"], asset_id)
        for name, content in bundle.items():
            self.assertEqual((ctx.exports / "training_curve" / self.key / name).read_bytes(), content)
        model = digest(wire)
        target = self.layout.runs / imports.local_run_id(model)
        target.mkdir(parents=True)
        (target / "config.json").write_bytes((self.folder / "config.json").read_bytes())
        runtime = SimpleNamespace(store=self.store)
        with patch.object(imports, "_curve_id", return_value=asset_id), patch.object(
                result_views, "curve_file", side_effect=lambda *a, **kw: {**bundle, "curve.json": curve}) as fetch:
            self.assertTrue(imports._import_curve(runtime, model))
            fetch.assert_called_once_with(runtime, asset_id, with_gate=True)
            self.assertEqual(self.api(imports.local_run_id(model))["mag_gate_pretrain"], record)
            (target / gate).unlink()
            (target / log).write_bytes(b"damaged")
            self.assertTrue(imports._import_curve(runtime, model))
            for name in GATE_FILES:
                self.assertEqual((target / name).read_bytes(), bundle[name])
            self.assertEqual(fetch.call_count, 2)
            self.assertTrue(imports._import_curve(runtime, model))
            self.assertEqual(fetch.call_count, 2)
        (self.folder / "config.json").unlink()
        with self.assertRaisesRegex(CacheValidationError, "^protocol_error$"):
            verify_tree(self.folder, dict(manifest, files=[f for f in files if f["path"] != "config.json"]), None)
        (self.folder / "config.json").write_bytes((target / "config.json").read_bytes())
        (self.folder / gate).write_bytes(b"other gate")
        with self.assertRaises(CacheValidationError):
            verify_tree(self.folder, manifest, None)

    def test_node_result_reduces_display_and_preserves_asset(self):
        self.rows("training", [dict(round=n, loss=n % 13) for n in range(1, 5001)])
        self.rows("pretrain", [dict(step=n, objective=n % 9) for n in range(1, 4801)]
                  + [dict(validation=dict(step=4800, value=2.5))])
        self.rows("validation", [dict(round=n, mean_rms_deg=n / 15) for n in (6, 330, 4801)])
        wire = curve_bytes(self.folder, dict(selected_round=99, selected_step=301), lambda path: path.exists())
        (self.folder / "curve.json").write_bytes(wire)
        asset_id = imports._curve_digest(wire)
        manifest = json.loads(artifacts.asset_manifest("training_curve", "orbit-studio-training-curve/1", [
            dict(path="curve.json", bytes=len(wire), sha256=hashlib.sha256(wire).hexdigest())]))
        path = self.root / "view.sqlite3"
        with closing(sqlite3.connect(path)) as conn:
            conn.execute("CREATE TABLE result_failures(network_id,generation,asset_id,node_id,observed_at,reason)")
        agent = SimpleNamespace(store=SimpleNamespace(path=path, read=lambda: {"node_id": "provider"}))
        runtime = SimpleNamespace(agent=agent, transfers=None)
        def part(name):
            return result_views._read_part(None, runtime, name, {"asset_id": asset_id}, manifest,
                                           None, self.folder, ("network", 1), "job")
        chart = part("curve")
        original = json.loads(wire)
        self.assertLess(len(chart["training"]), len(original["training"]))
        self.assertLess(len(chart["pretrain"]), len(original["pretrain"]))
        self.assertIn({"step": 4800, "validation": 2.5}, chart["pretrain"])
        self.assertIn(301, [r["step"] for r in chart["pretrain"]])
        self.assertIn(99, [r["round"] for r in chart["training"]])
        self.assertEqual(chart["validation"], original["validation"])
        fetched = part("curve_file")
        self.assertEqual(fetched, wire)
        self.assertEqual(imports._curve_digest(fetched), asset_id)


if __name__ == "__main__":
    unittest.main()
