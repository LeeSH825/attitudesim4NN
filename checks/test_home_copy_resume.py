"""Resume an interrupted original-copy payload and register it in the live run store."""
import json
import shutil
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from checks import stage3_receiver_cases as tls
from checks.batch_fixtures import isolated_layout
from checks.stage2_artifact_cases import dataset, json_file, test_context
from stage2_web.cluster import artifacts, db, home_copy, original_assets
from stage2_web.cluster.grants import sign_grant
from stage2_web.runs import RunStore, read_json


class OriginalCopyResumeTests(unittest.TestCase):
    def test_tls_range_retry_registers_original_after_interruption(self):
        receiver = tls.ReceiverCases()
        self.addCleanup(receiver.doCleanups)
        receiver.setUp()
        layout = self.enterContext(isolated_layout())
        store = RunStore(layout.runtime, layout=layout, start=False)
        self.addCleanup(store.close)
        ctx = test_context(receiver.root / "source")
        key, job = "1" * 32, "2" * 32
        data = dataset(ctx, key).parent
        json_file(data / "manifest.json", {})
        json_file(data / "environment/run.json", {})
        np.savez(data / "attitude.npz", t_s=np.arange(32_768))
        np.savez(data / "environment/environment.npz", t_s=np.arange(32))
        cfg = data.parent / "configuration.json"
        json_file(cfg, dict(read_json(cfg), duration_s=320))
        item = original_assets.scan_run(ctx, key)
        asset = item["asset"]
        aid = asset["asset_id"]
        wire = (ctx.exports / "manifests" / (aid + ".json")).read_bytes()
        manifest = artifacts.read_asset_manifest(wire, aid)
        server = receiver.server
        server.manifest = wire
        server.files = [(data.parent / f["path"]).read_bytes() for f in manifest["files"]]
        nid = receiver.provider["node_id"]
        plan = dict(asset_id=aid, kind=asset["kind"], schema=asset["schema"], bytes=asset["bytes"],
                    dependencies={}, files=len(server.files), state="granted", provider=receiver.provider,
                    origin=dict(node_id=nid, local_id=key, display_name="원본 실행"))
        guard, signature, _ = sign_grant(receiver.ca_key, receiver.network, asset, nid, receiver.client_id,
                                         time.time(), 300)
        plan.update(grant=guard, signature=signature)
        rx = receiver.rx
        runtime = SimpleNamespace(agent=receiver.agent, store=store, transfers=rx, cache=receiver.cache,
                                  stop=Event(), wake=Event())
        meta = dict(local_id=key, name="원본 실행", node=nid, schema=asset["schema"], dependencies={},
                    summary=item["summary"])
        with db.transaction(rx.path) as conn:
            conn.execute("INSERT INTO home_copies(job_id,state,asset_id,metadata) VALUES(?,'pending',?,?)",
                         (job, aid, json.dumps(meta)))
        def step():
            with db.transaction(rx.path, write=False) as conn:
                row = conn.execute("SELECT * FROM home_copies WHERE job_id=?", (job,)).fetchone()
            home_copy._step(runtime, row)
        def relay(path, body):
            self.assertEqual(path, "/v1/transfers")
            return dict(plan=[dict(plan, state="waiting", reason="no_provider") if body["exclude"] else plan])
        # The payload remains below the receiver's parallel-download threshold.
        index = next(i for i, row in enumerate(manifest["files"]) if row["path"] == "data/attitude.npz")
        server.actions.extend(["normal"] * index + ["short"])
        with patch.object(receiver.agent, "relay", side_effect=relay), patch.object(receiver.agent.store, "accept_witness"):
            rx.start()
            step()
            with db.transaction(rx.path, write=False) as conn:
                request, = conn.execute("SELECT transfer_id FROM home_copies WHERE job_id=?", (job,)).fetchone()
            receiver._wait(request, "waiting", 20)
            with db.transaction(rx.path, write=False) as conn:
                saved = conn.execute("SELECT completed FROM transfer_files WHERE asset_id=? AND file_index=?",
                                     (aid, index)).fetchone()
            self.assertGreater(saved[0], 0)
            self.assertLess(saved[0], len(server.files[index]))
            self.assertEqual(store.count(), 0)
            rx.wake()
            receiver._wait(request, "verified", 35)
            step()
        self.assertEqual(home_copy._status(runtime, job)["state"], "complete")
        self.assertEqual(store.get(key)["imported_from"], nid)
        self.assertEqual((store.jobs / key / "data/attitude.npz").read_bytes(), server.files[index])
        self.assertTrue(any(rng == f"bytes={saved[0]}-" and i == index for rng, _, i in server.seen))
        self.assertEqual(server.sent, asset["bytes"])

    def test_collection_reuses_existing_run_over_tls(self):
        receiver = tls.ReceiverCases()
        self.addCleanup(receiver.doCleanups)
        receiver.setUp()
        layout = self.enterContext(isolated_layout())
        ctx = test_context(receiver.root / "origin")
        ctx.layout = SimpleNamespace(collections=receiver.root / "versions")
        local, missing, version, job = (f"{i:032x}" for i in range(1, 5))
        documents = {}
        members = []
        for ident, role in ((local, "TRAIN"), (missing, "TEST")):
            data = dataset(ctx, ident, source_parent=ident).parent
            json_file(data / "manifest.json", {})
            json_file(data / "environment/run.json", {})
            np.savez(data / "attitude.npz", t_s=np.arange(512))
            np.savez(data / "environment/environment.npz", t_s=np.arange(32))
            cfg = data.parent / "configuration.json"
            json_file(cfg, dict(read_json(cfg), duration_s=320))
            run = original_assets.scan_run(ctx, ident)
            members.append(dict(id=ident, split=role, **run["summary"]))
            documents[run["asset"]["asset_id"]] = (run, data.parent)
        remote = ctx.layout.collections / version
        json_file(remote / "manifest.json", dict(schema="scenario-collection-v1", id=version, name="가져온 묶음",
            members=members, version=1, created_at="2026-01-01T00:00:00Z", counts={}, groups=[], assignments={}))
        root = original_assets.scan_collection(ctx, version, None)[-1]
        aid = root["asset"]["asset_id"]
        documents[aid] = (root, remote)
        deps = root["asset"]["dependencies"]
        local_folder = layout.jobs / local
        shutil.copytree(ctx.store.jobs / local, local_folder)
        json_file(local_folder / "summary.json", {"note": "보존할 메모"})
        store = RunStore(layout.runtime, layout=layout, start=False)
        self.addCleanup(store.close)
        runtime = SimpleNamespace(agent=receiver.agent, store=store, transfers=receiver.rx, cache=receiver.cache,
                                  stop=Event(), wake=Event())
        peer = receiver.provider["node_id"]
        meta = dict(local_id=version, name="가져온 묶음", node=peer, schema=artifacts.ORIGINAL_COLLECTION,
                    dependencies=deps, summary=root["summary"])
        with db.transaction(receiver.rx.path) as conn:
            conn.execute("INSERT INTO home_copies(job_id,state,asset_id,metadata) VALUES(?,'pending',?,?)",
                         (job, aid, json.dumps(meta)))
        items = {}
        for asset_id, (entry, folder) in documents.items():
            asset = entry["asset"]
            item = dict(asset_id=asset_id, kind=asset["kind"], schema=asset["schema"], bytes=asset["bytes"],
                        dependencies=asset["dependencies"], files=asset["file_count"], state="granted",
                        provider=receiver.provider, origin=dict(node_id=peer, local_id=entry["local_id"], display_name="실행"))
            grant, sig, _ = sign_grant(receiver.ca_key, receiver.network, asset, peer, receiver.client_id,
                                        time.time(), 300)
            items[asset_id] = dict(item, grant=grant, signature=sig)
        def relay(path, body=None):
            if path.startswith("/v1/catalog?"):
                local_item = documents[deps[local]][0]
                return dict(assets=[dict(asset_id=deps[local], schema=artifacts.ORIGINAL_RUN, dependencies={},
                            aliases=[dict(origin_node_id=peer, local_id=local, availability="confirmed",
                                          summary=local_item["summary"])])])
            if path == "/v1/jobs/" + job:
                return dict(kind="generate_batch", status="succeeded", result={"assets": {"original_copy": aid}})
            self.assertEqual(path, "/v1/transfers")
            selected = body["asset_id"]
            entry, folder = documents[selected]
            wire = (ctx.exports / "manifests" / (selected + ".json")).read_bytes()
            receiver.server.manifest = wire
            receiver.server.files = [(folder / f["path"]).read_bytes()
                                     for f in artifacts.read_asset_manifest(wire, selected)["files"]]
            return dict(plan=[items[dep] for dep in entry["asset"]["dependencies"].values()] + [items[selected]])
        def step():
            with db.transaction(receiver.rx.path, write=False) as conn:
                row = conn.execute("SELECT * FROM home_copies WHERE job_id=?", (job,)).fetchone()
            home_copy._work(runtime, [row])
            return home_copy._status(runtime, job)
        with patch.object(receiver.agent, "relay", side_effect=relay), patch.object(receiver.agent.store, "accept_witness"):
            receiver.rx.start()
            receiver.server.actions.append("short")
            failed = step()
            self.assertEqual(failed["state"], "failed")
            self.assertGreater(failed["received_bytes"], 0)
            self.assertLess(failed["received_bytes"], failed["total_bytes"])
            self.assertEqual(store.count(), 1)
            stage = receiver.cache.root_for("original_copy") / "partial" / ("home-" + job)
            partial = stage / "files" / "manifest.json"
            self.assertEqual(partial.stat().st_size, failed["received_bytes"])
            # Reopen the cache between the retry button and the next heartbeat.
            home_copy.start(runtime, job)
            receiver.cache.start()
            self.assertEqual(partial.stat().st_size, failed["received_bytes"])
            receiver.cache.settings(1)
            limited = step()
            self.assertEqual(limited["state"], "failed")
            self.assertEqual(partial.stat().st_size, failed["received_bytes"])
            self.assertNotIn(stage.name, receiver.cache._copy_reservations)
            receiver.cache.settings(None)
            home_copy.start(runtime, job)
            received = step()
            self.assertIn(received["state"], ("complete", "transferring"), received.get("detail"))
            with db.transaction(receiver.rx.path, write=False) as conn:
                requests = conn.execute("SELECT request_id,asset_id FROM transfer_requests").fetchall()
            self.assertEqual([r["asset_id"] for r in requests], [deps[missing]])
            receiver._wait(requests[0]["request_id"], "verified", 30)
            if received["state"] != "complete":
                received = step()
            self.assertEqual(received["state"], "complete", received.get("detail"))
        with db.transaction(receiver.rx.path, write=False) as conn:
            sent = dict(conn.execute("SELECT asset_id,SUM(bytes) FROM transfer_metrics WHERE kind='payload' GROUP BY asset_id"))
        expected = {k: items[k]["bytes"] for k in (aid, deps[missing])}
        self.assertEqual(sent, expected)
        self.assertEqual(received["received_bytes"], sum(expected.values()))
        self.assertEqual(receiver.cache.verified([aid, *deps.values()]), {deps[missing]})
        self.assertTrue(any(h[0] == f"bytes={failed['received_bytes']}-" for h in receiver.server.seen))
        self.assertFalse(stage.exists())
        self.assertNotIn(stage.name, receiver.cache._copy_reservations)
        self.assertEqual(store.count(), 2)
        self.assertEqual(read_json(local_folder / "summary.json"), {"note": "보존할 메모"})
        self.assertEqual((layout.collections / version / "manifest.json").read_bytes(), (remote / "manifest.json").read_bytes())
        print(f"부분 중복 묶음 문서 {sent[aid]} bytes, 기존 실행 0 bytes, 새 실행 {sent[deps[missing]]} bytes")
