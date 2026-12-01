"""Exercise inventory transactions against real SQLite through the coordinator's mTLS identity gate."""
from contextlib import closing
import http.client
import json
import secrets
import ssl
from unittest.mock import patch
import unittest

from cryptography.hazmat.primitives.serialization import Encoding

from checks import stage1_coordinator_cases
from checks.stage0_runtime import safe_state
from stage2_web.cluster import catalog, db, keys, pki, transport
from stage2_web.cluster.errors import ClusterError


class CatalogCases(unittest.TestCase):
    setUp = stage1_coordinator_cases.CoordinatorCases.setUp
    beat = stage1_coordinator_cases.CoordinatorCases.beat
    epoch = "1" * 32

    def item(self, ident="one", *, aid="a" * 64, kind="dataset", revision=1, **updates):
        schema = "stage9-split/1" if kind == "training" else "bee-profile-data-v1"
        asset = {"asset_id": aid, "kind": "training_result" if kind == "training" else "dataset",
                 "schema": schema, "bytes": 23, "file_count": 1, "dependencies": {}} if aid else None
        return {"kind": kind, "local_id": ident, "asset": asset, "revision": revision,
                "display_name": "같은 표시명", "status": "done", "scope": "training" if kind == "training" else "generation",
                "availability": "confirmed", "verified_at": 100 if aid else None, "last_success_at": 100,
                "error": None, "usable_for_training": bool(aid), **updates}

    def peer(self):
        key = pki.new_key()
        joined = self.co.dispatch("POST", "/v1/enroll", {
            "invite_code": self.co.admin("invite", {})["invite_code"], "csr": pki.make_csr(key),
            "label": "다른 PC", "app_version": "1", "protocol_version": 1}, None)
        node = self.co.admin("approve", {"enrollment_id": joined["enrollment_id"],
                                         "permissions": ["read", "serve"]})["node_id"]
        with db.transaction(self.path, write=False) as conn:
            cert = conn.execute("SELECT certificate FROM certificates WHERE node_id=?", (node,)).fetchone()[0]
        return node, pki.load_cert(cert).public_bytes(Encoding.DER)

    def send(self, mode, *, peer=None, epoch=None, **body):
        return self.co.dispatch("POST", "/v1/inventory", {
            "mode": mode, "protocol_version": 1, "epoch": epoch or self.epoch, **body}, peer or self.der)

    def page(self, sid, seq, number, items, **opts):
        return self.send("snapshot", snapshot_id=sid, start_seq=seq, page=number, items=items, **opts)

    def end(self, sid, seq, pages, count, scopes=(), **opts):
        return self.send("snapshot_end", snapshot_id=sid, start_seq=seq, pages=pages, count=count,
                         scopes=list(scopes), **opts)

    def snapshot(self, items, seq=1, scopes=(), **opts):
        sid = secrets.token_hex(16)
        if items:
            self.page(sid, seq, 0, items, **opts)
        return self.end(sid, seq, int(bool(items)), len(items), scopes, **opts)

    def read(self, query="", peer=None):
        path = "/v1/catalog" + ("?" + query if query else "")
        return self.co.dispatch("GET", path, {}, peer or self.der)

    def dump(self):
        with db.transaction(self.path, write=False) as conn:
            return list(conn.iterdump())

    def rejected(self, reason, status, fn, *args, **kwargs):
        with self.assertRaises(ClusterError) as got:
            fn(*args, **kwargs)
        self.assertEqual((reason, status), (got.exception.reason, got.exception.status))
        return got.exception.details

    def test_collection_download_uses_nonrevoked_providers_for_each_dependency(self):
        member = self.item()
        aid = member["asset"]["asset_id"]
        bundle = self.item("bundle", kind="collection", scope="collection")
        bundle["asset"] = {**bundle["asset"], "kind": "collection", "schema": "scenario-collection-v1",
                           "asset_id": "b"*64, "dependencies": {"one": aid}}
        self.snapshot([bundle, dict(member, availability="read_failed", error="read_failed")])
        def downloadable():
            result, = self.read("kind=collection")["assets"]
            return result["downloadable"]
        self.assertFalse(downloadable())
        node, der = self.peer()
        self.snapshot([member], peer=der)
        self.assertTrue(downloadable())
        self.co.admin("revoke", {"node_id": node})
        self.assertFalse(downloadable())

    def test_snapshot_pages_commit_replay_and_rollback(self):
        self.assertIsNone(self.beat()["inventory_cursor"])
        self.snapshot([self.item("previous")], seq=1)
        sid = secrets.token_hex(16)
        self.page(sid, 2, 0, [self.item()])
        before = self.dump()
        self.page(sid, 2, 0, [self.item()])
        self.assertEqual(self.dump(), before)
        self.rejected("inventory_resync", 409, self.end, sid, 2, 2, 2)
        self.assertEqual(self.dump(), before)
        self.assertEqual(self.read()["assets"][0]["aliases"][0]["local_id"], "previous")
        self.page(sid, 2, 1, [self.item("two", aid="b" * 64)])
        confirmed = self.end(sid, 2, 2, 2)
        self.assertEqual(confirmed["cursor"], {"epoch": self.epoch, "seq": 2})
        before = self.dump()
        self.assertEqual(self.end(sid, 2, 2, 2), confirmed)
        self.assertEqual(self.dump(), before)
        event = {"op": "upsert", "seq": 3, "item": self.item(aid="c" * 64, revision=2)}
        with patch.object(catalog, "_advance", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                self.send("delta", events=[event])
        self.assertEqual(self.dump(), before)
        self.send("delta", events=[event])
        before = self.dump()
        self.send("delta", events=[event])
        self.send("delta", events=[{"seq": 2, "op": "upsert", "item": self.item()}])
        self.assertEqual(self.dump(), before)
        self.assertEqual(self.read()["assets"][1]["aliases"][0]["revision"], 2)
        gap = [{"op": "delete", "seq": i, "kind": "dataset", "local_id": "one"} for i in (4, 6)]
        self.rejected("inventory_resync", 409, self.send, "delta", events=gap)
        self.assertEqual(self.dump(), before)
        self.snapshot([self.item("latest")], seq=6)
        self.assertEqual(self.beat()["inventory_cursor"], {"epoch": self.epoch, "seq": 6})
        self.assertEqual(self.read()["assets"][0]["aliases"][0]["local_id"], "latest")

    def test_epoch_replacement_and_asset_conflict(self):
        self.snapshot([self.item()])
        before = self.dump()
        self.rejected("inventory_resync", 409, self.send, "delta", epoch="2" * 32, events=[])
        self.assertEqual(self.dump(), before)
        self.snapshot([self.item("new")], seq=0, epoch="2" * 32)
        self.rejected("inventory_resync", 409, self.snapshot, [self.item("stale")])
        self.assertEqual(self.beat()["inventory_cursor"], {"epoch": "2" * 32, "seq": 0})
        other = self.item("clashes")
        other["asset"]["bytes"] += 1
        before = self.dump()
        self.rejected("asset_conflict", 400, self.send, "delta", epoch="2" * 32,
                      events=[{"op": "upsert", "seq": 1, "item": other}])
        self.assertEqual(self.dump(), before)

    def test_read_failure_withdrawal_and_offline_are_distinct(self):
        node, peer = self.peer()
        self.beat()
        self.snapshot([self.item(), self.item("two")])
        self.snapshot([self.item()], peer=peer)
        self.assertEqual(len(self.read()["assets"][0]["replicas"]), 2)
        self.snapshot([], seq=2, scopes=[{"scope": "generation", "status": "read_failed", "error": "read_failed"}])
        self.assertEqual(len(self.read()["assets"][0]["aliases"]), 3)
        self.snapshot([self.item(aid=None, availability="read_failed", last_success_at=None, error="read_failed")], seq=3)
        asset = self.read()["assets"][0]
        by_node = {r["node_id"]: r for r in asset["replicas"]}
        own = self.net["node_id"]
        self.assertEqual((by_node[own]["availability"], by_node[own]["last_success_at"]), ("read_failed", 100))
        self.assertEqual(by_node[node]["availability"], "confirmed")
        self.assertEqual(len(asset["aliases"]), 2)
        self.assertTrue(asset["downloadable"])
        self.snapshot([self.item(last_success_at=120, verified_at=120)], seq=4)
        self.now += 30
        by_node = {r["node_id"]: r for r in self.read()["assets"][0]["replicas"]}
        self.assertEqual((by_node[own]["availability"], by_node[own]["verified_at"]), ("confirmed", 120))
        self.assertEqual((by_node[own]["node_state"], by_node[own]["last_seen"]), ("offline", self.now - 30))
        self.send("delta", events=[{"op": "delete", "seq": 5, "kind": "dataset", "local_id": "one"}])
        self.assertEqual([r["node_id"] for r in self.read()["assets"][0]["replicas"]], [node])
        self.snapshot([], seq=2, peer=peer)
        self.assertEqual(self.read()["assets"], [])

    def test_read_serve_gates_and_schema_reject_before_persistence(self):
        own = self.net["node_id"]
        self.co.admin("permissions", {"node_id": own, "permissions": []})
        before = self.dump()
        self.rejected("permission_denied", 403, self.read)
        self.rejected("permission_denied", 403, self.snapshot, [self.item()])
        self.assertEqual(self.dump(), before)
        self.co.admin("permissions", {"node_id": own, "permissions": ["read", "serve"]})
        self.snapshot([self.item()])
        self.assertEqual(len(self.read()["assets"]), 1)
        for bad in ({"asset_id": "A" * 64}, {"schema": "future"}, {"kind": "arbitrary"},
                    {"bytes": False}, {"file_count": 0}, {"dependencies": {"member": 1}}):
            with self.subTest(bad=bad):
                item = self.item()
                item["asset"].update(bad)
                before = self.dump()
                self.rejected("invalid_request", 400, self.send, "delta",
                              events=[{"seq": 2, "op": "upsert", "item": item}])
                self.assertEqual(self.dump(), before)
        bad_asset = self.item()["asset"]
        bad_asset["bytes"] += 1
        self.rejected("asset_conflict", 400, self.snapshot, [self.item(asset=bad_asset)])
        for extra in ({"folder": "wrong"}, {"display_name": str(self.folder / "science")},
                      {"history": {"csrf": "invalid"}}, {"files_total": 1},
                      {"files": ["truth.npz"], "files_total": 0},
                      {"unverified_files": [], "unverified_files_total": False}):
            self.rejected("invalid_request", 400, self.snapshot, [self.item(**extra)])
        for query in ("other=x", "kind=xxx", "kind=dataset&kind=dataset", "origin=no",
                      "limit=0", "limit=201", "limit=-1", "cursor=A", "limit=2#fragment"):
            self.rejected("invalid_request", 400, self.read, query)

    def test_catalog_pages_filters_history_and_zero_blob_reads(self):
        node, peer = self.peer()
        one = self.item("legacy/id", kind="training", aid="1" * 64,
                        history={"local_run_id": "legacy/id", "group_id": None, "method": None, "metrics": None})
        failed = self.item("cancelled", kind="training", aid=None, status="cancelled", history={"error": "취소됨"})
        self.snapshot([one, failed, self.item("bad", aid=None, reason="missing_input"), self.item("same")])
        self.snapshot([self.item("same"), self.item("another", aid="b" * 64)], peer=peer)
        with patch("builtins.open", side_effect=AssertionError("catalog opened a source file")):
            all_items = self.read()
            found = {"assets": [], "histories": [], "items": []}
            token = None
            for _ in range(10):
                page = self.read("limit=1" + ("&cursor=" + token if token else ""))
                for section in found:
                    found[section].extend(page[section])
                token = page["next_cursor"]
                if not token:
                    break
            self.assertIsNone(token)
            for section in found:
                self.assertEqual(found[section], all_items[section])
            self.assertEqual([len(found[s]) for s in ("assets", "histories", "items")], [3, 2, 1])
            self.assertEqual([a["asset_id"] for a in self.read(f"node={node}")["assets"]], ["a" * 64, "b" * 64])
            self.assertEqual(self.read(f"kind=dataset&node={node}&origin={self.net['node_id']}")["assets"][0]["asset_id"],
                             "a" * 64)
            self.assertEqual(len(self.read(f"origin={node}")["assets"]), 2)
            history = self.read("kind=training")["histories"]
            self.assertEqual([h["status"] for h in history], ["cancelled", "done"])
            self.assertIsNone(history[1]["metrics"])
            self.assertEqual((history[1]["origin_node_id"], history[1]["local_run_id"]), (self.net["node_id"], "legacy/id"))
            self.assertNotIn(str(self.folder), json.dumps(all_items, ensure_ascii=False))

    def test_tls_metadata_size_limits_and_query_free_logging(self):
        directory = safe_state(self.folder / "keys")
        keys.ensure_key_dir(directory)
        server_key = pki.new_key()
        ca = self.net["ca_certificate"]
        cert = pki.issue(pki.load_cert(ca), self.ca_key, server_key.public_key(), "127.0.0.1", "server", self.now)
        for name, key, pem in (("server", server_key, pki.as_pem(cert)), ("node", self.key, self.net["certificate"])):
            keys.write_secret(directory / (name + ".key"), pki.private_pem(key))
            (directory / (name + ".pem")).write_text(pem, encoding="ascii")
        tls = transport.Listener("127.0.0.1", 0)
        self.addCleanup(tls.close)
        tls.start(self.co, directory / "server.pem", directory / "server.key", ca)
        endpoint = transport.endpoint_for("127.0.0.1", tls.server_port)
        def request(path, body=None):
            return transport.request(endpoint, path, body, ca_certificate=ca, certificate=directory / "node.pem",
                                     key=directory / "node.key")

        records = [self.item(str(i), display_name="이름" * 150) for i in range(160)]
        page = {"mode": "snapshot", "epoch": self.epoch, "snapshot_id": "a" * 32, "start_seq": 1, "page": 0,
                "protocol_version": 1, "items": records}
        self.assertGreater(len(json.dumps(page, ensure_ascii=False).encode()), 65536)
        with patch("builtins.print") as logs:
            self.assertIsNone(request("/v1/inventory", page)["cursor"])
            self.end("a" * 32, 1, 1, len(records))
            self.assertEqual(len(request("/v1/catalog?kind=dataset")["assets"][0]["aliases"]), len(records))
            self.rejected("invalid_request", 413, request, "/v1/heartbeat", page)
            ctx = ssl.create_default_context(cadata=ca)
            ctx.load_cert_chain(directory / "node.pem", directory / "node.key")
            for path, length in (("/v1/inventory", transport._body_limit("/v1/inventory") + 1),
                                 ("/v1/jobs", transport.MAX_INVENTORY_BODY + 1), ("/v1/heartbeat", 65537)):
                with closing(http.client.HTTPSConnection("127.0.0.1", tls.server_port, context=ctx, timeout=3)) as conn:
                    conn.request("POST", path, headers={"Content-Type": "application/json", "Content-Length": str(length)})
                    self.assertEqual(conn.getresponse().status, 413)
        lines = [call.args[0] for call in logs.call_args_list]
        self.assertIn("cluster GET /v1/catalog 200", lines)
        self.assertTrue(all("?" not in line for line in lines))

    def test_history_origin_and_result_holder_can_differ(self):
        node, peer = self.peer()
        origin = self.net["node_id"]
        model = "5" * 64
        archived = self.item("trained", kind="training", aid=model)
        failed = self.item("failed", kind="training", aid=None, status="failed")
        self.snapshot([archived, failed])
        self.snapshot([self.item(name, kind="training", aid=model) for name in ("copy1", "copy2")], peer=peer)
        def records(holder):
            page = self.read(f"kind=training&origin={origin}&node={holder}")
            return [entry["local_run_id"] for entry in page["histories"]]
        self.assertEqual(records(node), ["trained"])
        self.assertEqual(records(origin), ["failed", "trained"])
        self.snapshot([], seq=2, peer=peer)
        self.assertEqual(records(node), [])

    def test_response_size_splits_pages_and_superseded_snapshot_stays_closed(self):
        sid = "d" * 32
        self.page(sid, 1, 0, [self.item("old")])
        items = [self.item(str(i), aid=f"{i:064x}") for i in range(8)]
        self.snapshot(items)
        before = self.dump()
        self.rejected("inventory_resync", 409, self.page, sid, 1, 0, [self.item("old")])
        self.rejected("inventory_resync", 409, self.end, sid, 1, 1, 1)
        self.assertEqual(self.dump(), before)
        capacity = catalog._wire_size(self.read("limit=2")) + 20
        with patch.object(catalog, "MAX_RESPONSE", capacity):
            ids = []
            query = ""
            for _ in range(8):
                page = self.read(query)
                self.assertLessEqual(catalog._wire_size(page), capacity)
                ids.extend(x["asset_id"] for x in page["assets"])
                token = page["next_cursor"]
                if token is None:
                    break
                query = "cursor=" + token
            self.assertEqual(ids, [r["asset"]["asset_id"] for r in items])
