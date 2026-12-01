"""A collection of many members can be listed, shared and planned for transfer."""
import json
import os
import tempfile
import time
import unittest
import unittest.mock

from checks.stage0_runtime import safe_state

MEMBERS = 20_000


class LimitCases(unittest.TestCase):
    def test_limits_fit_inside_each_other(self):
        from stage2_web import batch_plan
        from stage2_web.cluster import cache_validation, catalog, inventory, transfer, transport
        self.assertLess(inventory.MAX_COLLECTION_ITEM + 64 * 1024, transport._body_limit("/v1/inventory"))
        self.assertLess(catalog.MAX_RESPONSE, transport.RESPONSE_LIMITS["/v1/catalog"])
        self.assertEqual(transfer.MAX_PLAN_ASSETS, catalog.MAX_GRAPH_ASSETS)
        self.assertEqual(batch_plan.SHARE_LIMIT, catalog.MAX_GRAPH_ASSETS - 1)
        # Per member: about 260 bytes in a collection item, 270 in a catalog entry, 1 KB per grant
        # in a plan, 66 bytes per locally held asset in a plan request and 1.4 KB in the collection document.
        limit = batch_plan.SHARE_LIMIT
        self.assertGreaterEqual(inventory.MAX_COLLECTION_ITEM, limit * 260 * 2)
        self.assertGreaterEqual(catalog.MAX_RESPONSE, limit * 270 * 2)
        self.assertGreaterEqual(transport.RESPONSE_LIMITS["/v1/transfers"], catalog.MAX_GRAPH_ASSETS * 1024)
        self.assertGreaterEqual(transport._body_limit("/v1/transfers"), limit * 66 * 2)
        self.assertGreaterEqual(cache_validation.MAX_JSON, limit * 1400 * 2)
        # Routes that need no more keep their earlier limits; bodies are read before revocation is checked.
        for route in ("/v1/jobs", "/v1/attempts/{id}/events"):
            self.assertEqual(transport._body_limit(route), 1 << 20)

    def test_a_large_collection_item_is_kept_and_other_items_stay_bounded(self):
        from stage2_web.cluster.inventory import MAX_BODY, _bounded_item
        dependencies = {f"{i:032x}": f"{i:064x}" for i in range(MEMBERS)}
        item = {"kind": "collection", "local_id": "a" * 32, "display_name": "큰 묶음", "status": "done",
                "asset": {"asset_id": "b" * 64, "dependencies": dependencies}}
        self.assertGreater(len(json.dumps(item)), MAX_BODY)
        self.assertEqual(_bounded_item(item), item)
        other = {**item, "kind": "generation"}
        self.assertEqual(_bounded_item(other)["reason"], "metadata_too_large")


class PlanCases(unittest.TestCase):
    def setUp(self):
        from stage2_web.cluster import db, pki
        from stage2_web.cluster.coordinator import Coordinator
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        tmp = tempfile.TemporaryDirectory(dir=os.environ["TEMP"])
        self.addCleanup(tmp.cleanup)
        self.now = time.time()
        self.path = safe_state(tmp.name) / "coordinator.sqlite3"
        self.co = Coordinator(self.path, pki.new_key(), clock=lambda: self.now, interval=1)
        self.net = self.co.create("시험", "127.0.0.1", "127.0.0.1", 8443, pki.new_key(),
                                  pki.make_csr(pki.new_key()), "1")
        with db.transaction(self.path) as conn:
            cfg = self.co._config(conn)
            provider = self.co._register(conn, cfg, "공급", pki.new_key().public_key(), ["read", "serve"])
            conn.execute("UPDATE nodes SET provider_endpoint='127.0.0.1:9',last_seen=? WHERE node_id=?",
                         (self.now, provider["node_id"]))
            members = {f"{i:032x}": f"{i + 1:064x}" for i in range(MEMBERS)}
            self.collection = "c" * 64
            rows = [(aid, "dataset", "bee-profile-data-v1", 10, 1, "{}") for aid in members.values()]
            rows.append((self.collection, "collection", "scenario-collection-v1", 10, 1, json.dumps(members)))
            conn.executemany("INSERT INTO assets VALUES (?,?,?,?,?,?)", rows)
            conn.executemany("INSERT INTO replicas VALUES(?,?,'confirmed',?,?,NULL)",
                             [(aid, provider["node_id"], self.now, self.now) for aid, *_ in rows])

    def test_plan_for_a_large_collection_fits_its_response_limit(self):
        from stage2_web.cluster import db, jobs
        from stage2_web.cluster.transport import RESPONSE_LIMITS
        started = time.perf_counter()
        with db.transaction(self.path) as conn:
            cfg = self.co._config(conn)
            recipient = conn.execute("SELECT * FROM nodes WHERE node_id=?", (self.net["node_id"],)).fetchone()
            reply = self.co._plan(conn, cfg, recipient, {"protocol_version": 1, "asset_id": self.collection,
                                                         "purpose": "input", "local": [], "exclude": []})
        elapsed = time.perf_counter() - started
        plan = reply["plan"]
        self.assertEqual(len(plan), MEMBERS + 1)
        self.assertEqual(plan[-1]["asset_id"], self.collection)
        self.assertTrue(all(row["state"] == "granted" for row in plan))
        size = len(jobs.canonical_bytes(reply))
        self.assertLess(size, RESPONSE_LIMITS["/v1/transfers"] * 0.8)
        print(f"plan {len(plan)} assets: {size / 2**20:.1f} MiB in {elapsed:.1f} s")

    def test_a_collection_above_the_limit_fails_with_a_final_reason(self):
        from stage2_web.cluster import catalog, db
        from stage2_web.cluster.errors import ClusterError
        with db.transaction(self.path, write=False) as conn, \
                unittest.mock.patch.object(catalog, "MAX_GRAPH_ASSETS", MEMBERS):
            with self.assertRaises(ClusterError) as refused:
                list(catalog.transfer_assets(conn, self.collection))
        # The receiver marks limit_exceeded as failed instead of waiting to try again.
        self.assertEqual(refused.exception.reason, "limit_exceeded")

    def test_catalog_finds_one_collection_by_its_asset_id(self):
        from stage2_web.cluster.catalog import _parse_query
        args, _, _ = _parse_query(f"kind=collection&asset={self.collection}&limit=1")
        self.assertEqual(args["asset"], self.collection)
        from stage2_web.cluster.errors import ClusterError
        with self.assertRaises(ClusterError):
            _parse_query("asset=nothex")
