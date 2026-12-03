"""Run Stage 2 scanner, inventory, synchronization and optional local-hook regressions."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from checks.stage0_runtime import safe_state
from checks.stage2_artifact_cases import ArtifactCases, dataset, json_file, test_context
from checks.stage2_catalog_cases import CatalogCases
from checks.stage2_inventory_cases import InventoryCases
from stage2_web.cluster.config import ClusterSettings
from stage2_web.cluster.runtime import Runtime
from stage2_web.collections import create_collection
from stage2_web.runs import RunStore


class LocalHookCases(unittest.TestCase):
    def setUp(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        if "ORBIT_STUDIO_CLUSTER_KEY_DIR" in os.environ:
            safe_state(os.environ["ORBIT_STUDIO_CLUSTER_KEY_DIR"])
        temp = TemporaryDirectory(dir=os.environ["TEMP"])
        self.addCleanup(temp.cleanup)
        self.root = safe_state(Path(temp.name))
        self.key = "a" * 32
        self.train = "b" * 32
        self.group = "c" * 32

    def local_store(self, name):
        ctx = test_context(self.root / name)
        dataset(ctx, self.key)
        train = dict(id=self.train, name="시험 학습", status="done", created_at="2026-01-01T00:00:00Z")
        json_file(ctx.store.folder / "stage9" / self.train / "job.json", train)
        store = RunStore(ctx.store.folder)
        self.addCleanup(store.close)
        return store

    def mutate(self, store):
        store._update(self.key, status="done", progress=100)
        store.training._update(self.train, status="cancelled")
        group_record = dict(id=self.group, jobs=[], created_at="2026-01-01T00:00:00Z")
        store.training._save_group(group_record)
        version = create_collection(store, dict(name="고정 버전", dataset_ids=[self.key],
                                    ratios={"TRAIN": 100, "VALID": 0, "TEST": 0}))
        job = store.jobs / self.key / "job.json"
        train = store.training.folder / self.train / "job.json"
        group = store.training.group_folder / (self.group + ".json")
        captured = job.read_bytes(), train.read_bytes(), group.read_bytes()
        self.assertEqual(json.loads(captured[0])["progress"], 100)
        self.assertEqual(json.loads(captured[1])["status"], "cancelled")
        self.assertEqual(json.loads(captured[2]), group_record)
        return captured, store.delete(self.key), version["id"]

    def test_mode_on_connects_hooks_to_inventory_queue(self):
        from stage2_web.cluster.inventory import Inventory

        store = self.local_store("enabled")
        keys = safe_state(self.root / "keys")
        rt = Runtime(ClusterSettings(True, keys, 1), store, store.training)
        with patch.object(Inventory, "enqueue", autospec=True) as enqueue:
            rt.start()
            try:
                self.assertIsNone(rt.failure)
                rt.action("network", dict(name="재검사", bind_host="127.0.0.1", advertise_host="127.0.0.1", port=0))
                _, _, version = self.mutate(store)
                self.assertEqual([(args[1], args[2]) for args, _ in enqueue.call_args_list],
                                 [("generation", self.key), ("training", self.train), ("training", self.group),
                                  ("collection", version), ("generation", self.key)])
            finally:
                rt.close()

    def test_disabled_and_broken_hooks_preserve_local_files_and_responses(self):
        observed = []
        def broken(scope, key):
            observed.append((scope, key))
            raise OSError("hook failed")

        off = self.local_store("off")
        self.assertIsNone(off.inventory_hook)
        expected = self.mutate(off)
        self.assertEqual(expected[1], {"id": self.key})
        self.assertFalse((off.folder / "cluster").exists())
        throwing = self.local_store("throwing")
        throwing.inventory_hook = broken
        self.assertEqual(self.mutate(throwing), expected)
        self.assertEqual(len(observed), 5)
        self.assertFalse((throwing.folder / "cluster").exists())

    def test_individually_shared_group_child_is_notified_on_state_change(self):
        store = self.local_store("group")
        manager = store.training
        child_id = "d" * 32
        sibling_id = "e" * 32
        child = dict(id=child_id, group_id=self.group, status="queued", depends_on=None)
        sibling = dict(child, id=sibling_id, depends_on=child_id)
        manager._save_group(dict(id=self.group, jobs=[child, sibling]))
        calls = []
        store.inventory_hook = lambda scope, key: calls.append((scope, key))
        manager._update(child_id, status="failed")
        self.assertEqual(calls, [("training", self.group), ("training", child_id), ("training", sibling_id)])


class ProgressFileCases(unittest.TestCase):
    """A status poll and the generation worker share progress.json. Windows refuses a replace while it is open."""

    def setUp(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        temp = TemporaryDirectory(dir=os.environ["TEMP"])
        self.addCleanup(temp.cleanup)
        self.path = safe_state(Path(temp.name)) / "progress.json"

    @unittest.skipUnless(os.name == "nt", "Windows sharing mode")
    def test_replace_waits_for_a_poll_that_keeps_the_file_open(self):
        from threading import Timer
        from stage2_web import runs

        runs.write_json(self.path, {"stage": "environment", "progress": 1})
        reader = self.path.open("rb")  # Python opens without FILE_SHARE_DELETE, like the status poll.
        timer = Timer(0.3, reader.close)
        timer.start()
        try:
            runs.write_json(self.path, {"stage": "attitude", "progress": 2})
        finally:
            timer.cancel()
            reader.close()
        self.assertEqual({"stage": "attitude", "progress": 2}, runs.read_json(self.path))

    def test_status_read_retries_then_keeps_the_stored_stage(self):
        from stage2_web import runs

        runs.write_json(self.path, {"stage": "sensors", "progress": 40})
        refusals = [PermissionError(13, "denied")] * 2
        real = runs.read_json

        def flaky(path):
            if refusals:
                raise refusals.pop()
            return real(path)

        with patch.object(runs, "read_json", side_effect=flaky):
            self.assertEqual({"stage": "sensors", "progress": 40}, runs._read_progress(self.path))
        with patch.object(runs, "read_json", side_effect=PermissionError(13, "denied")) as refused:
            self.assertIsNone(runs._read_progress(self.path))
        self.assertGreater(refused.call_count, 1)
        self.assertIsNone(runs._read_progress(self.path.with_name("missing.json")))


class DatasetPublishCases(unittest.TestCase):
    """The sensor dataset is staged next to its destination and renamed into place in one step."""

    def setUp(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        temp = TemporaryDirectory(dir=os.environ["TEMP"])
        self.addCleanup(temp.cleanup)
        self.base = safe_state(Path(temp.name))

    @staticmethod
    def refusal(winerror):
        exc = PermissionError(13, "denied")
        exc.winerror = winerror
        return exc

    @unittest.skipUnless(os.name == "nt", "Windows sharing mode")
    def test_rename_waits_for_a_reader_inside_the_staged_folder(self):
        from threading import Timer
        from srcs.datasets import writer

        root = self.base / ".stage3-x" / "dataset"
        (root / "windows").mkdir(parents=True)
        (root / "windows" / "w0.npz").write_bytes(b"data")
        reader = (root / "windows" / "w0.npz").open("rb")  # A scanner holding a fresh file blocks the folder rename.
        timer = Timer(0.3, reader.close)
        timer.start()
        try:
            writer._publish(root, self.base / "stage3")
        finally:
            timer.cancel()
            reader.close()
        self.assertFalse(root.exists())
        self.assertEqual(b"data", (self.base / "stage3" / "windows" / "w0.npz").read_bytes())

    def test_rename_retries_only_sharing_refusals_while_the_target_is_free(self):
        from srcs.datasets import writer

        class Staged:
            def __init__(self, exc):
                self.exc, self.calls = exc, 0

            def rename(self, dest):
                self.calls += 1
                raise self.exc

        waits = []
        free, taken = self.base / "free", self.base / "taken"
        taken.mkdir()
        with patch.object(writer, "sleep", side_effect=waits.append):
            locked = Staged(self.refusal(5))
            with self.assertRaises(PermissionError):
                writer._publish(locked, free)
            self.assertEqual(len(waits) + 1, locked.calls)
            self.assertGreaterEqual(sum(waits), 9.0)
            for staged, dest in ((Staged(self.refusal(None)), free), (Staged(self.refusal(5)), taken)):
                waits.clear()
                with self.assertRaises(PermissionError):
                    writer._publish(staged, dest)
                self.assertEqual((1, []), (staged.calls, waits))


class EnvironmentPublishCases(unittest.TestCase):
    """environment.npz and run.json move from .writing onto a reserved name in the run folder."""

    def setUp(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        temp = TemporaryDirectory(dir=os.environ["TEMP"])
        self.addCleanup(temp.cleanup)
        self.base = safe_state(Path(temp.name))

    refusal = staticmethod(DatasetPublishCases.refusal)

    @unittest.skipUnless(os.name == "nt", "Windows sharing mode")
    def test_move_waits_for_a_reader_of_the_staged_file(self):
        from threading import Timer
        from srcs.recording import run_output

        staged = self.base / ".writing" / "environment.npz"
        staged.parent.mkdir()
        staged.write_bytes(b"data")
        reader = staged.open("rb")  # A scanner holding the fresh file blocks the move.
        timer = Timer(0.3, reader.close)
        timer.start()
        try:
            run_output._publish_file(staged, self.base / staged.name)
        finally:
            timer.cancel()
            reader.close()
        self.assertFalse(staged.exists())
        self.assertEqual(b"data", (self.base / staged.name).read_bytes())

    @unittest.skipUnless(os.name == "nt", "Windows sharing mode")
    def test_move_waits_for_a_reader_of_the_reserved_name(self):
        # The app's batches stopped with WinError 5 when the empty reserved file was being read.
        from threading import Timer
        from srcs.recording import run_output

        real_open, timers = Path.open, []

        def reserve_and_read(path, mode="r", *args, **kwargs):
            stream = real_open(path, mode, *args, **kwargs)
            if mode == "xb":
                reader = real_open(path, "rb")
                timers.append((Timer(0.3, reader.close), reader))
                timers[-1][0].start()
            return stream

        staged = self.base / ".writing" / "run.json"
        staged.parent.mkdir()
        staged.write_bytes(b"{}")
        try:
            with patch.object(Path, "open", reserve_and_read):
                run_output._publish_file(staged, self.base / staged.name)
        finally:
            for timer, reader in timers:
                timer.cancel()
                reader.close()
        self.assertEqual(1, len(timers))
        self.assertEqual(b"{}", (self.base / staged.name).read_bytes())

    def test_move_retries_only_sharing_refusals_and_frees_the_name(self):
        from srcs.recording import run_output

        class Staged:
            def __init__(self, *errors):
                self.errors, self.calls = list(errors), 0

            def replace(self, destination):
                self.calls += 1
                if self.errors:
                    raise self.errors.pop(0)

        waits = []
        destination = self.base / "run.json"
        with patch.object(run_output, "sleep", side_effect=waits.append):
            staged = Staged(self.refusal(32), self.refusal(5))
            run_output._publish_file(staged, destination)
            self.assertEqual((3, [0.1, 0.2]), (staged.calls, waits))
            destination.unlink()
            for staged, calls, waited in ((Staged(*[self.refusal(5)] * 8), 8, 9.0), (Staged(self.refusal(None)), 1, 0)):
                waits.clear()
                with self.assertRaises(PermissionError):
                    run_output._publish_file(staged, destination)
                self.assertEqual((calls, calls - 1), (staged.calls, len(waits)))
                self.assertGreaterEqual(sum(waits), waited)
                self.assertFalse(destination.exists())

    def test_environment_run_survives_a_refused_move(self):
        import numpy as np
        from srcs.recording import run_output

        real_replace = Path.replace
        refused = []

        def replace_once_refused(source, target):
            if not refused:
                refused.append(Path(source).name)
                raise self.refusal(5)
            return real_replace(source, target)

        env = {"t_s": np.arange(3.0), "r_I_m": np.ones((3, 3)), "v_I_m_s": np.zeros((3, 3))}
        with patch.object(Path, "replace", replace_once_refused):
            folder = run_output.save_environment_run(self.base / "env", {"epoch_utc_iso": "2026-01-01T00:00:00"}, env)
        self.assertEqual(["environment.npz"], refused)
        self.assertEqual(["environment.npz", "run.json"], sorted(path.name for path in folder.iterdir()))
        with np.load(folder / "environment.npz") as saved:
            self.assertEqual([0.0, 1.0, 2.0], saved["t_s"].tolist())


class MetadataWriteCases(unittest.TestCase):
    """write_json replaces an existing file, e.g. the empty config.json created by training start_run."""

    VALUE = {"b": [1, 2.5], "a": "센서"}

    def setUp(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        temp = TemporaryDirectory(dir=os.environ["TEMP"])
        self.addCleanup(temp.cleanup)
        self.base = safe_state(Path(temp.name))
        self.target = self.base / "config.json"
        self.target.touch()
        # The bytes the function wrote before the retry existed: UTF-8, LF, two-space indent, trailing LF.
        self.expected = (json.dumps(self.VALUE, ensure_ascii=True, indent=2, allow_nan=False) + "\n").encode()

    def leftovers(self):
        return sorted(p.name for p in self.base.iterdir() if p.name != "config.json")

    @unittest.skipUnless(os.name == "nt", "Windows sharing mode")
    def test_replace_waits_for_a_reader_of_the_fresh_target(self):
        from threading import Timer
        from srcs.datasets import metadata

        waits = []
        real_sleep = metadata.sleep

        def counted(delay):
            waits.append(delay)
            real_sleep(delay)

        # A plain open shares read and write but not delete, like a scanner holding the new file.
        reader = self.target.open("rb")
        timer = Timer(0.3, reader.close)
        timer.start()
        try:
            with patch.object(metadata, "sleep", counted):
                metadata.write_json(self.target, self.VALUE)
        finally:
            timer.cancel()
            reader.close()
        self.assertTrue(waits, "the held handle did not force a retry")
        self.assertEqual(self.expected, self.target.read_bytes())
        self.assertEqual([], self.leftovers())

    @unittest.skipUnless(os.name == "nt", "Windows sharing mode")
    def test_replace_gives_up_after_the_budget_and_removes_the_temporary_file(self):
        from srcs.datasets import metadata

        waits = []
        with self.target.open("rb"), patch.object(metadata, "sleep", side_effect=waits.append):
            with self.assertRaises(PermissionError) as caught:
                metadata.write_json(self.target, self.VALUE)
        self.assertIn(getattr(caught.exception, "winerror", None), (5, 32, 33))
        self.assertEqual(8, len(waits))
        self.assertGreaterEqual(sum(waits), 9.0)
        self.assertEqual(b"", self.target.read_bytes())
        self.assertEqual([], self.leftovers())

    def test_other_refusals_are_raised_without_retry(self):
        from srcs.datasets import metadata

        for winerror in (None, 1224, 13):
            with self.subTest(winerror=winerror):
                exc = PermissionError(13, "denied")
                exc.winerror = winerror
                calls, waits = [], []

                def refuse(source, target):
                    calls.append(target)
                    raise exc

                with patch.object(Path, "replace", refuse), patch.object(metadata, "sleep", side_effect=waits.append):
                    with self.assertRaises(PermissionError):
                        metadata.write_json(self.target, self.VALUE)
                self.assertEqual((1, []), (len(calls), waits))
                self.assertEqual([], self.leftovers())
        metadata.write_json(self.target, self.VALUE)
        self.assertEqual(self.expected, self.target.read_bytes())


if __name__ == "__main__":
    unittest.main()
