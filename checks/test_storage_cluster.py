"""사용자 지정 위치의 자료 제공, 수신, 목록 해시와 캐시 정리 시험."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

from checks.stage0_runtime import safe_state
from checks import stage3_provider_cases
from srcs.configs.paths import storage_layout
from stage2_web.cluster import provider
from stage2_web.cluster.errors import ClusterError
from stage2_web.cluster.inventory import Inventory


class ProviderPaths(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=safe_state(os.environ["TEMP"]))
        self.addCleanup(tmp.cleanup)
        self.base = safe_state(tmp.name)
        self.state = self.base / "state"
        self.runtime = self.state / "runtime"
        self.runtime.mkdir(parents=True)

    def inventory(self, **active):
        layout = storage_layout(self.runtime, active, self.state)
        store = SimpleNamespace(folder=self.runtime, layout=layout)
        agent = SimpleNamespace(store=SimpleNamespace(path=self.runtime / "unused.sqlite3"))
        return Inventory(agent, store, None)

    def test_labels_keep_cached_keys_and_choose_nearest_root(self):
        inv = self.inventory()
        self.assertEqual(inv._key(self.runtime / "jobs" / "example"), "runtime/jobs/example")
        self.assertEqual(inv._key(self.state / "runs" / "example"), "state/runs/example")
        shared = self.base / "custom"
        train = shared / "models"
        inv = self.inventory(generation=shared, training=train)
        self.assertEqual(inv._key(shared / "jobs" / "example"), "generation/jobs/example")
        self.assertEqual(inv._key(train / "runs" / "example"), "training/runs/example")
        inv = self.inventory(generation=shared, training=shared)
        self.assertEqual(inv._key(shared / "runs" / "example"), "training/runs/example")
        self.assertEqual(inv._key(shared / "jobs" / "example"), "generation/jobs/example")

    def test_key_and_cache_overrides_stay_outside_custom_locations(self):
        from stage2_web.cluster import config
        from stage2_web.cluster.cache import VerifiedCache
        custom = self.base / "storage"
        key_dir = self.base / "keys"
        agent = SimpleNamespace(store=SimpleNamespace(path=self.runtime / "agent.sqlite3"))
        for category in ("generation", "training", "analysis"):
            with self.subTest(category=category):
                inv = self.inventory(**{category: custom})
                with patch.dict(os.environ, ORBIT_STUDIO_CLUSTER_MODE="on",
                                ORBIT_STUDIO_CLUSTER_KEY_DIR=str(custom / "keys")), patch.object(
                        config, "PROJECT_ROOT", self.base / "app"), patch.object(
                        config, "current_layout", return_value=inv.layout):
                    with self.assertRaisesRegex(ValueError, "전용 폴더"):
                        config.read_cluster_settings(inv.store.folder)
                with self.assertRaises(ClusterError) as bad:
                    VerifiedCache(inv.store, agent, None, key_dir, root=custom / "override")
                self.assertEqual(bad.exception.reason, "invalid_cache_dir")

    def test_outside_and_unreachable_roots_terminate(self):
        script = """
import sys
from pathlib import Path
from types import SimpleNamespace
from srcs.configs.paths import storage_layout
from stage2_web.cluster.inventory import Inventory
from stage2_web.cluster.provider import _plain
base = Path(sys.argv[1])
layout = storage_layout(base / "state/runtime", state=base / "state")
inv = Inventory(SimpleNamespace(store=SimpleNamespace(path=base / "unused.sqlite3")),
                SimpleNamespace(folder=layout.runtime,layout=layout), None)
def reject(owner, path):
    try:
        _plain(owner, path)
    except ValueError as exc:
        assert str(exc) == "unsupported_path", str(exc)
    else:
        raise AssertionError("범위 밖의 경로를 받았습니다.")
reject(inv, base)
drive = Path(base.anchor)
reject(inv, drive)
reject(SimpleNamespace(_named_root=lambda path: ("generation", drive)), drive)
inconsistent = SimpleNamespace(_named_root=lambda path: ("state", base / "another"))
reject(inconsistent, layout.runtime)
"""
        subprocess.run([sys.executable, "-B", "-c", script, str(self.base)], check=True, timeout=10,
                       cwd=Path(__file__).resolve().parents[1])

    def test_real_open_matches_requested_custom_path(self):
        generation = self.base / "generation"
        inv = self.inventory(generation=generation)
        actual = generation / "jobs" / "real"
        actual.mkdir(parents=True)
        (actual / "check").write_bytes(b"payload")
        path = provider._plain(inv, actual / "check")
        with provider._pinned(path) as stream:
            self.assertEqual(stream.read(), b"payload")
        link = generation / "alias"
        if os.name == "nt":
            subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(link), str(actual)],
                           check=True, stdout=subprocess.DEVNULL)
        else:
            link.symlink_to(actual, target_is_directory=True)
        try:
            with self.assertRaisesRegex(ValueError, "unsupported_path"):
                provider._plain(inv, link / "check")
            with self.assertRaises(ClusterError) as changed, provider._pinned(link / "check"):
                self.fail("열린 파일의 경로가 다른데 승인했습니다.")
            self.assertEqual(changed.exception.reason, "asset_changed")
        finally:
            if os.name == "nt":
                link.rmdir()
            else:
                link.unlink()


class NetworkStorage(unittest.TestCase):
    def test_custom_provider_and_two_recipient_cache_roots(self):
        import torch
        from checks.stage2_artifact_cases import json_file
        from checks.stage3_cache_cases import scientific_files
        from stage2_web import stage9_checkpoints
        from stage2_web.cluster.cache import VerifiedCache
        from stage2_web.cluster.transfer import TransferManager
        from stage2_web.runs import RunStore

        net = stage3_provider_cases.ProviderCases()
        self.addCleanup(net.doCleanups)
        net.setUp()
        dataset, model = uuid4().hex, uuid4().hex
        layout = storage_layout(net.store.folder, {"generation": safe_state(net.root / "source-data")},
                                state=net.inv.state_root)
        net.store.jobs = layout.jobs
        net.store.layout = layout
        _, files = scientific_files(net.inv, dataset)
        checkpoint = layout.runs / "web_stage9" / model
        config = dict(dataset=dict(profile="common", manifest_sha256="a"*64, split_sha256="b"*64),
                      selected_step=1, window_s=80, pretrain_updates=1)
        json_file(checkpoint / "config.json", config)
        json_file(checkpoint / "web_result.json", {"selected_step": 1})
        torch.save(dict(kind="stage9_pretrained_sensor", config=config, selected_step=1,
                        sensor={"bias": torch.ones(1)}), checkpoint / "pretrain_selected.pt")
        json_file(layout.training_jobs / model / "job.json",
                  dict(id=model, status="done", name="sensor", created_at="2026-11-29T00:00:00Z",
                       request=dict(mode="sensor", profile="common")))
        source = RunStore(layout.runtime, layout=layout)
        self.addCleanup(source.close)
        net.inv.store, net.inv.layout, net.inv.training = source, layout, source.training
        net.inv.set_shares({"selected": [{"scope": "generation", "local_id": dataset},
                                         {"scope": "training", "local_id": model}]})
        with patch.object(stage9_checkpoints, "RUNS", layout.runs):
            net.inv.scan()
        net.inv._post_snapshot(lambda body: net.agent.relay("/v1/inventory", body))
        data_id = net.inv.lookup_asset("dataset", dataset)
        model_id = net.inv.lookup_asset("training", model)
        self.assertTrue(data_id and model_id)

        state = safe_state(net.root / "receiving-state")
        active = {key: safe_state(net.root / key) for key in ("generation", "training")}
        target = storage_layout(state / "runtime", active, state)
        store = SimpleNamespace(folder=target.runtime, layout=target)
        cache = VerifiedCache(store, net.peer, None, net.peer.keys)
        cache.start()
        self.addCleanup(cache.close)
        net.peer.tick()
        manager = TransferManager(net.peer, cache, .2)
        manager.start()
        self.addCleanup(manager.close)
        for key in (data_id, model_id):
            net.await_state(manager, manager.request(key), "verified")
        with cache.lease(data_id, "dataset") as (root, _, _):
            self.assertEqual(root, active["generation"] / "transfer-cache" / "objects" / data_id)
            self.assertEqual((root / "split_lock.json").read_bytes(), files["split_lock.json"])
        with cache.lease(model_id, "training_result") as (root, _, _):
            self.assertEqual(root, active["training"] / "transfer-cache" / "objects" / model_id)
            self.assertEqual((root / "pretrain_selected.pt").read_bytes(),
                             (checkpoint / "pretrain_selected.pt").read_bytes())
        sizes = {row["asset_id"]: row["bytes"] for row in cache.status()["items"]}
        self.assertGreater(sizes[data_id], sizes[model_id])
        cache.settings(sizes[data_id])
        self.assertEqual(cache.available("dataset"), 0)
        self.assertEqual(cache.available("training_result"), sizes[data_id] - sizes[model_id])
        cache.settings(sizes[data_id] - 1)
        self.assertFalse(cache.is_local(data_id))
        self.assertTrue(cache.is_local(model_id))
        cache.settings(0)
        self.assertFalse(cache.is_local(model_id))
