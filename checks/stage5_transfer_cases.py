"""Stage 5 model transfer, cache publication and per-request authorization."""

from hashlib import sha256
import json
import os
from pathlib import Path
from io import BytesIO
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

from checks import stage3_provider_cases
from checks.stage0_runtime import safe_state
from stage2_web.cluster import artifacts, db
from stage2_web.cluster.cache import VerifiedCache
from stage2_web.cluster.cache_validation import CacheValidationError, MAX_MODEL, check_limits


def model_manifest(files):
    rows = [dict(path=name, bytes=len(data), sha256=sha256(data).hexdigest()) for name, data in files.items()]
    wire = artifacts.asset_manifest("training_result", "stage9-sensor/1", rows)
    return sha256(wire).hexdigest(), wire


def observe_model_transfers(path):
    """Install in a test server to record a real checkpoint inspection after cache publication."""
    from stage2_web.cluster.transfer import TransferManager

    for key in ("ORBIT_STUDIO_STATE_DIR", "ORBIT_STUDIO_CLUSTER_KEY_DIR", "ORBIT_STUDIO_CLUSTER_CACHE_DIR"):
        if os.environ.get(key):
            safe_state(os.environ[key])
    target = safe_state(Path(path))
    lock = threading.Lock()
    download = TransferManager._download

    def observe(manager, item):
        result = download(manager, item)
        if item["kind"] != "training_result":
            return result
        from stage2_web.stage9_checkpoints import stage9_asset
        aid = item["asset_id"]
        event = {"asset_id": aid}
        try:
            with manager.cache.lease(aid, "training_result") as (_, info, _):
                expected = info["origin"]["sha256"]
            with stage9_asset(manager.cache.store, aid, expected) as model:
                event.update(kind=model.run.kind, origin=model.origin, filename=model.run.filename,
                             checkpoint_sha256=sha256(model.path.read_bytes()).hexdigest(),
                             cache_file=model.path.parent == manager.cache.root / "objects" / aid)
        except Exception as error:
            event["error"] = type(error).__name__
        with lock, target.open("a", encoding="utf8", newline="\n") as log:
            log.write(json.dumps(event) + "\n")
        return result

    TransferManager._download = observe


class TrainingResultTransfers(unittest.TestCase):
    def setUp(self):
        for field in ("ORBIT_STUDIO_STATE_DIR", "ORBIT_STUDIO_CLUSTER_KEY_DIR", "ORBIT_STUDIO_CLUSTER_CACHE_DIR"):
            if field in os.environ:
                safe_state(os.environ[field])
        self.net = stage3_provider_cases.ProviderCases()
        self.addCleanup(self.net.doCleanups)
        self.net.setUp()

    def test_training_summaries_leave_whole_asset_ids_unchanged(self):
        from checks.stage2_artifact_cases import json_file, test_context
        from checks.stage3_cache_cases import scientific_files

        ctx = test_context(self.net.root / "summary")
        def expected(kind, schema, files, dependencies=None):
            rows = [dict(path=name, bytes=len(raw), sha256=sha256(raw).hexdigest()) for name, raw in files.items()]
            wire = dict(format="orbit-studio-asset/1", kind=kind, schema=schema, dependencies=dependencies or {},
                        files=sorted(rows, key=lambda row: row["path"].encode("utf-8")))
            return sha256(json.dumps(wire, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

        members, deps = [], {}
        for i, split in enumerate(("TRAIN", "VALID", "TEST")):
            key = uuid.uuid4().hex
            _, files = scientific_files(ctx, key, parent=key, day=9 + i)
            item = next(row for row in artifacts.scan_item(ctx, "project_dataset", key) if row["kind"] == "dataset")
            summary = item["summary"]
            self.assertEqual([summary[k] for k in ("window_s", "train_windows", "validation_windows", "profiles")],
                             [80, 1, 1, ["common", "other"]])
            deps[key] = expected("dataset", "bee-profile-data-v1", files)
            self.assertEqual(item["asset"]["asset_id"], deps[key])
            members.append(dict(id=key, windows=[{"id": 0}], window_s=80, split=split,
                                manifest_sha256=summary["manifest_sha256"]))
        group = uuid.uuid4().hex
        path = ctx.store.folder / "collections" / group / "manifest.json"
        json_file(path, dict(schema="scenario-collection-v1", id=group, name="pair", preview_token="fixed",
                             version=1, members=members))
        item = next(row for row in artifacts.scan_item(ctx, "collection", group) if row["kind"] == "collection")
        self.assertEqual([item["summary"][k] for k in ("window_s", "train_windows", "validation_windows", "profiles")],
                         [80, 1, 1, ["common", "other"]])
        manifest = {"manifest.json": path.read_bytes()}
        public_deps = {m["id"]: deps[m["id"]] for m in members if m["split"] != "TEST"}
        self.assertEqual(item["asset"]["dependencies"], public_deps)
        self.assertEqual(item["asset"]["asset_id"], expected("collection", "scenario-collection-v1", manifest, public_deps))
        self.assertNotEqual(item["asset"]["asset_id"], expected("collection", "scenario-collection-v1", manifest, deps))
        # TEST 의존성이 없는 컬렉션은 기존 자산 지문을 그대로 읽으며 학습 가능 여부만 별도로 판단한다.
        doc = json.loads(manifest["manifest.json"])
        doc["members"] = [m for m in members if m["split"] != "TEST"]
        json_file(path, doc)
        *_, saved = artifacts.scan_item(ctx, "collection", group)
        self.assertFalse(saved["usable_for_training"])
        self.assertEqual(saved["reason"], "missing_test_windows")
        self.assertEqual(saved["asset"]["asset_id"], expected("collection", "scenario-collection-v1",
                                                              {"manifest.json": path.read_bytes()}, public_deps))

    def test_web_sensor_transfer_pinned_origin_and_cache(self):
        import torch
        from stage2_web import stage9_checkpoints
        from stage2_web.stage9_jobs import TrainingJobs
        from checks.stage2_artifact_cases import json_file

        net = self.net
        key = uuid.uuid4().hex
        run_id = "web_stage9/" + key
        directory = net.inv.state_root / "runs" / run_id
        cfg = dict(dataset=dict(profile="common", manifest_sha256="a"*64, split_sha256="b"*64),
                   selected_step=1, window_s=80, pretrain_updates=1)
        json_file(directory / "config.json", cfg)
        json_file(directory / "web_result.json", dict(selected_step=1))
        torch.save(dict(kind="stage9_pretrained_sensor", config=cfg, selected_step=1,
                        sensor={"bias": torch.ones(1)}), directory / "pretrain_selected.pt")
        json_file(net.store.folder / "stage9" / key / "job.json",
                  dict(id=key, status="done", name="sensor", created_at="2026-11-29T00:00:00Z",
                       request=dict(mode="sensor", profile="common")))
        jobs = TrainingJobs(net.store, output_root=directory.parent)
        self.addCleanup(jobs.close)
        net.inv.training = jobs
        net.inv.set_shares({"selected": [{"scope": "training", "local_id": key}]})
        with patch.object(stage9_checkpoints, "RUNS", net.inv.state_root / "runs"):
            net.inv.scan()
        net.inv._post_snapshot(lambda body: net.agent.relay("/v1/inventory", body))
        aid = net.inv.lookup_asset("training", key)
        self.assertTrue(artifacts.is_digest(aid))
        selected = (directory / "pretrain_selected.pt").read_bytes()
        digest = sha256(selected).hexdigest()
        origin = dict(node_id=net.net["node_id"], run_id=run_id, web=True, marker=True, sha256=digest)
        sender = VerifiedCache(net.store, net.agent, net.inv, net.agent.keys,
                               root=safe_state(net.root / "origin-cache"))
        sender.start()
        self.addCleanup(sender.close)
        manager = net.start_receiver()
        req = manager.request(aid)
        net.await_state(manager, req, "verified")
        self.assertNotEqual(directory, manager.cache.root / "objects" / aid)
        store = SimpleNamespace(asset_resolver=manager.cache)
        with stage9_checkpoints.stage9_asset(store, aid, digest) as model:
            self.assertEqual(model.origin, origin)
            self.assertEqual(model.path, manager.cache.root / "objects" / aid / "pretrain_selected.pt")
            self.assertEqual(model.run.kind, "sensor")
            self.assertEqual(model.path.read_bytes(), selected)
        with sender.lease(aid, "training_result") as (root, info, _):
            self.assertEqual(root, directory)
            self.assertEqual(info["origin"], origin)
        ticket = net.plan(aid)[-1]
        net.ticket, net.url = ticket, "/v1/assets/" + aid
        net.inv.set_shares({"selected": []})
        net.inv.scan()
        net.denied("unknown_asset")

    def test_invalid_model_layout_size_json_and_sha_never_published(self):
        net = self.net
        cache = VerifiedCache(net.store, net.peer, None, net.peer.keys, root=safe_state(net.root / "model-cache"))
        cache.start()
        self.addCleanup(cache.close)
        source = {"node_id": net.net["node_id"], "run_id": "web_stage9/" + uuid.uuid4().hex}
        files = {"config.json": b"{}", "pretrain_selected.pt": b"deferred torch inspection", "web_result.json": b"{}"}
        def stage(contents, *, tamper=False):
            aid, wire = model_manifest(contents)
            for index, f in enumerate(json.loads(wire)["files"]):
                raw = contents[f["path"]]
                if tamper and f["path"].endswith(".pt"):
                    raw = b"x" * len(raw)
                cache.file_path(aid, index).write_bytes(raw)
            return aid, wire
        for name, contents in (("extra", {**files, "extra.pt": b"extra"}),
                               ("missing marker", {k: v for k, v in files.items() if k != "web_result.json"}),
                               ("wrong JSON", {**files, "config.json": b"[]"}),
                               ("hash mismatch", files)):
            with self.subTest(name=name):
                aid, wire = stage(contents, tamper=name == "hash mismatch")
                with self.assertRaises(CacheValidationError):
                    cache.publish(aid, wire, source)
                with self.assertRaises(FileNotFoundError), cache.lease(aid):
                    pass
        aid, wire = stage(dict(files, **{"config.json": b'{ "ok": true }'}))
        cache.publish(aid, wire, source)
        with cache.lease(aid, "training_result") as (root, _, _):
            self.assertEqual((root / "pretrain_selected.pt").read_bytes(), files["pretrain_selected.pt"])
        declaration = json.loads(wire)
        next(f for f in declaration["files"] if f["path"].endswith(".pt"))["bytes"] = MAX_MODEL + 1
        with self.assertRaisesRegex(CacheValidationError, "limit_exceeded"):
            check_limits(declaration)

    def test_verify_channel_rechecks_reused_tls_after_revocation(self):
        net = self.net
        seen = []
        dispatch = net.co.dispatch
        def observe(method, path, body, peer):
            if path == "/v1/transfers/verify":
                seen.append(threading.current_thread())
            return dispatch(method, path, body, peer)
        with patch.object(net.co, "dispatch", observe):
            for _ in range(3):
                self.assertEqual(net.fetch()[2], net.data)
            net.co.admin("revoke", {"node_id": net.peer.store.read()["node_id"]})
            net.denied("certificate_revoked")
        self.assertEqual(len(seen), 4)
        self.assertEqual(len(set(seen)), 1)

    def test_certificate_replaced_at_same_path_reloads_both_clients(self):
        from stage2_web.cluster import pki
        net = self.net
        transfer = net.start_receiver()
        def fetch():
            with transfer._response(net.ticket, "manifest") as response:
                return response.status, response.read()

        def replace(agent):
            state = agent.store.read()
            key = agent.load_key(state["key_name"])
            cert = pki.issue(pki.load_cert(net.net["ca_certificate"]), net.co.ca_key, key.public_key(),
                             state["node_id"], "node", net.now)
            # This CA-signed replacement has a new serial absent from the coordinator ledger.
            agent.store.update(certificate=pki.as_pem(cert))
            return state["certificate"]

        self.assertEqual(fetch(), (200, net.wire))
        for agent, reason in ((net.agent, "certificate_unknown"), (net.peer, "certificate_revoked")):
            with self.subTest(reason=reason):
                previous = replace(agent)
                try:
                    status, body = fetch()
                    self.assertEqual((status, json.loads(body)["reason"]), (403, reason))
                finally:
                    agent.store.update(certificate=previous)
                self.assertEqual(fetch(), (200, net.wire))

    def test_parallel_download_excludes_corrupt_provider_before_publication(self):
        from checks.stage4_transfer_throughput import asset
        from stage2_web.cluster.artifact_scanners import _dataset_path
        from stage2_web.cluster.provider import _Handler

        net = self.net
        aid, _, _ = asset(net, 64)
        manager = net.start_receiver()
        send = _Handler._send_body
        digest = sha256((7).to_bytes(32, "little")).hexdigest()

        def corrupt(handler, stream, size, expected, kind, peer, key):
            if key == aid and expected == digest:
                stream = BytesIO(bytes(size))
            return send(handler, stream, size, expected, kind, peer, key)

        with patch.object(_Handler, "_send_body", corrupt):
            request = manager.request(aid)
            net.await_state(manager, request, "waiting")
        self.assertIn(dict(asset_id=aid, node_id=net.net["node_id"], reason="hash_mismatch"), manager._exclusions())
        self.assertFalse(manager.cache.is_local(aid))
        # This fixture has no scanner thread. Reconfirm the original file exactly as a rescan does.
        net.inv.hash_file(_dataset_path(net.inv, "project-600s") / "samples" / "00007.bin")
        with manager.condition:
            manager.failures.clear()
        manager.wake()
        net.await_state(manager, request, "verified")

    def test_restart_keeps_all_verified_parallel_file_prefixes(self):
        from checks.stage4_transfer_throughput import asset
        from stage2_web.cluster.transfer import TransferManager

        net = self.net
        aid, _, _ = asset(net, 64)
        manager = net.start_receiver()
        receive = manager._file
        concurrent = threading.Event()
        lock = threading.Lock()
        parked = set()

        def checkpoint(item, index, *args):
            receive(item, index, *args)
            if index:
                with lock:
                    parked.add(threading.current_thread())
                    if len(parked) >= 2:
                        concurrent.set()
                manager.stop.wait(15)

        with patch.object(manager, "_file", checkpoint):
            request = manager.request(aid)
            try:
                self.assertTrue(concurrent.wait(15))
            finally:
                manager.close()
        self.assertFalse(manager.cache.is_local(aid))
        with db.transaction(manager.path, write=False) as conn:
            verified = {r[0] for r in conn.execute(
                "SELECT file_index FROM transfer_files WHERE asset_id=? AND verified=1", (aid,))}
        self.assertGreaterEqual(len(verified), 3)
        restarted = TransferManager(net.peer, manager.cache, .2)
        self.addCleanup(restarted.close)
        with patch.object(restarted, "_file", wraps=restarted._file) as resumed:
            restarted.start()
            net.await_state(restarted, request, "verified")
        self.assertTrue(verified.isdisjoint(call.args[1] for call in resumed.call_args_list))
