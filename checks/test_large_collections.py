"""A collection of many members can be listed, shared and planned for transfer."""
import json
import os
import tempfile
import time
import unittest

from checks.stage0_runtime import safe_state

MEMBERS = 20_000


class LimitCases(unittest.TestCase):
    def test_limits_fit_inside_each_other(self):
        from stage2_web.cluster import catalog, inventory, transfer, transport
        self.assertLess(inventory.MAX_COLLECTION_ITEM + 64 * 1024, transport.MAX_INVENTORY_BODY)
        self.assertLess(catalog.MAX_RESPONSE, transport.RESPONSE_LIMITS["/v1/catalog"])
        self.assertEqual(transfer.MAX_PLAN_ASSETS, catalog.MAX_GRAPH_ASSETS)
        # About 260 bytes per member in a collection item, 800 bytes per grant in a plan.
        self.assertGreaterEqual(inventory.MAX_COLLECTION_ITEM, 100_000 * 260)
        self.assertGreaterEqual(transport.RESPONSE_LIMITS["/v1/transfers"], catalog.MAX_GRAPH_ASSETS * 800)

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
        # Scale to the 100,000-member limit and keep a margin.
        self.assertLess(size * 100_000 / MEMBERS, RESPONSE_LIMITS["/v1/transfers"] * 0.9)
        print(f"plan {len(plan)} assets: {size / 2**20:.1f} MiB in {elapsed:.1f} s")
