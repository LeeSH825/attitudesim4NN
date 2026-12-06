"""Migration, atomic publication, forced process termination and recovery."""
from contextlib import closing
import errno
import hashlib
import json
import os
import signal
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from checks.stage0_runtime import PROJECT, safe_state
from stage2_web import storage_move as move
from stage2_web.storage import StorageSettings


def snapshot(folder):
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
            for p in folder.rglob("*")}


def cross_volume(original, source_root, winerror=False):
    def rename(src, dst):
        if src.is_relative_to(source_root) and not dst.is_relative_to(source_root):
            exc = OSError(errno.EXDEV, "different device")
            if winerror:
                exc = OSError("other drive")
                exc.winerror = 17
            raise exc
        return original(src, dst)
    return rename


def _child(state, phase):
    state = safe_state(state)
    runtime = state/"runtime"
    marked = state/"checkpoint"
    original = move._checkpoint
    copy_file = move._copy_file

    def pause():
        temp = marked.with_suffix(".tmp")
        temp.write_text(str(os.getpid()), encoding="ascii")
        temp.replace(marked)
        sys.stdin.buffer.read(1)
        raise RuntimeError("시험 제어 프로세스가 종료되었습니다.")

    def copying(src, dst, progress):
        def written(size):
            progress(size)
            if phase == "copying":
                pause()
        return copy_file(src, dst, written)

    def interrupt(path, j, step=None):
        original(path, j, step)
        cross = any(item["method"] == "copy" for item in j["items"])
        if cross and phase != "copying" and step == phase:
            pause()

    with (patch.object(move, "_checkpoint", interrupt), patch.object(move, "_copy_file", copying),
          patch.object(move, "_rename", cross_volume(move._rename, runtime))):
        StorageSettings(runtime, state).start()


class MoveTest(unittest.TestCase):
    def setUp(self):
        safe_state(os.environ["ORBIT_STUDIO_STATE_DIR"])
        tmp = tempfile.TemporaryDirectory(dir=os.environ["TEMP"])
        self.addCleanup(tmp.cleanup)
        self.base = safe_state(tmp.name)

    def prepare(self, group="one"):
        state = self.base/group/"state"
        rt = state/"runtime"
        old = rt/"jobs"
        dest = state.parent/"gen"
        (old/"data/empty").mkdir(parents=True)
        (old/"data/file").write_bytes(bytes(range(256))*321)
        (old/"unicode.txt").write_text("이동 시험", encoding="utf-8")
        settings = StorageSettings(rt, state)
        settings.save(dict(generation=str(dest)))
        settings.close()
        return state, old, dest

    def test_progress_units(self):
        self.assertEqual(move._progress(1024, 1 << 20, 59), "1,024바이트/1.0 MiB, 예상 남은 시간 59초")
        self.assertEqual(move._progress(3 << 19, 1 << 30, 90), "1.5 MiB/1.0 GiB, 예상 남은 시간 1.5분")
        self.assertTrue(move._progress(0, 0, 60).endswith("1.0분"))

    def test_same_volume_renames_directly(self):
        state, old, dest = self.prepare()
        before = snapshot(old)
        with patch.object(move, "_copy_tree", side_effect=AssertionError("unexpected copy")):
            layout = StorageSettings(state/"runtime", state).start()
        self.assertEqual(layout.jobs, dest/"jobs")
        self.assertFalse(old.exists())
        self.assertEqual(before, snapshot(layout.jobs))

    def test_cross_volume_and_windows_error_verify_and_keep_times(self):
        for winerror in (False, True):
            with self.subTest(winerror=winerror):
                state, old, dest = self.prepare(str(winerror))
                before, stamp = snapshot(old), (old/"data/file").stat().st_mtime_ns
                with patch.object(move, "_rename", cross_volume(move._rename, state/"runtime", winerror)):
                    layout = StorageSettings(state/"runtime", state).start()
                self.assertEqual(snapshot(layout.jobs), before)
                self.assertEqual((layout.jobs/"data/file").stat().st_mtime_ns, stamp)
                self.assertFalse(old.exists())

    def test_wal_backup_and_integrity(self):
        state, old, dest = self.prepare()
        rt = state/"runtime"
        db = rt/"experiments.sqlite3"
        cache = rt / "internals" / ("a" * 32) / "window.npz"
        cache.parent.mkdir(parents=True)
        cache.write_bytes(b"cached observations")
        target = self.base/"analysis"
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("CREATE TABLE evidence(value)")
            conn.execute("INSERT INTO evidence VALUES (73)")
            conn.commit()
            manager = StorageSettings(rt, state)
            manager.save(dict(analysis=str(target)))
            manager.close()
            with patch.object(move, "_rename", cross_volume(move._rename, rt)), patch.object(
                    move, "_backup", wraps=move._backup) as backup:
                layout = manager.start()
            self.assertEqual(backup.call_count, 1)
            self.assertEqual((target / cache.relative_to(rt)).read_bytes(), b"cached observations")
            self.assertFalse(cache.exists())
            with closing(sqlite3.connect(layout.experiments)) as copied:
                self.assertEqual(copied.execute("PRAGMA integrity_check").fetchone(), ("ok",))
                self.assertEqual(copied.execute("SELECT value FROM evidence").fetchall(), [(73,)])

    def test_kill_process_and_resume_every_phase(self):
        for phase in ("copying", "verified", "switched"):
            with self.subTest(phase=phase):
                state, old, dest = self.prepare(phase)
                before = snapshot(old)
                rt = state/"runtime"
                training = rt/"stage9"
                training.mkdir()
                (training/"record.json").write_text("{}", encoding="utf-8")
                train_before = snapshot(training)
                train_dest = state.parent/"train"
                settings = StorageSettings(rt, state)
                settings.save(dict(generation=str(dest), training=str(train_dest)))
                settings.close()
                cmd = [sys.executable, "-B", "-m", "checks.test_storage_move", str(state), phase]
                with subprocess.Popen(cmd, cwd=PROJECT, stdin=subprocess.PIPE, env={**os.environ, "ORBIT_STUDIO_STATE_DIR":str(state)}) as p:
                    try:
                        deadline = time.monotonic() + 25
                        while not (state/"checkpoint").is_file():
                            self.assertIsNone(p.poll(), "자식 프로세스가 중단 지점 전에 종료되었습니다.")
                            self.assertLess(time.monotonic(), deadline)
                            time.sleep(.03)
                        if phase in ("copying", "verified"):
                            self.assertEqual(snapshot(old), before)
                            self.assertEqual(snapshot(training), train_before)
                            self.assertFalse((dest/"jobs").exists())
                            self.assertFalse((train_dest/"stage9").exists())
                    finally:
                        if (state/"checkpoint").is_file():
                            child_pid = int((state/"checkpoint").read_text(encoding="ascii"))
                            os.kill(child_pid, signal.SIGTERM if os.name == "nt" else signal.SIGKILL)
                        else:
                            p.stdin.close()
                            p.kill()
                        p.wait(timeout=10)
                manager = StorageSettings(rt, state)
                with patch.object(move, "_rename", cross_volume(move._rename, rt)):
                    layout = manager.start()
                self.assertEqual(before, snapshot(layout.jobs))
                self.assertEqual(train_before, snapshot(layout.training_jobs))
                self.assertFalse(training.exists())
                self.assertEqual(layout.jobs, dest/"jobs")
                self.assertFalse(old.exists())
                self.assertFalse((rt/"storage-move.json").exists())
                self.assertFalse(list(state.parent.rglob(".orbit-mov*")))

    def test_hash_mismatch_and_space_failure_rollback(self):
        for fault in ("hash", "space"):
            with self.subTest(fault=fault):
                state, old, dest = self.prepare(fault)
                before = snapshot(old)
                manager = StorageSettings(state/"runtime", state)
                usage = move.shutil.disk_usage(dest)
                corrupt = hashlib.sha256(b"damaged")
                injection = (patch.object(move.hashlib, "file_digest", return_value=corrupt)
                             if fault == "hash" else patch.object(move.shutil, "disk_usage", return_value=usage._replace(free=0)))
                with patch.object(move, "_rename", cross_volume(move._rename, state/"runtime")), injection:
                    layout = manager.start()
                self.assertEqual(layout.jobs, old)
                self.assertEqual(snapshot(old), before)
                self.assertFalse((dest/"jobs").exists())
                self.assertNotIn("pending", manager.doc)
                self.assertIn("검증" if fault == "hash" else "공간", manager.doc["result"]["message"])

    def test_split_merge_caches_and_retain_unmoved_hashes(self):
        state, _, gen = self.prepare()
        rt = state/"runtime"
        cache = rt/"cluster/cache"
        training = state.parent/"training"
        dataset, model = "a"*64, "b"*64
        for key, kind in ((dataset,"dataset"), (model,"training_result")):
            folder = cache/"objects"/key
            folder.mkdir(parents=True)
            (folder/"file").write_bytes(kind.encode())
            (cache/"manifests").mkdir(exist_ok=True)
            (cache/"manifests"/(key+".json")).write_text(json.dumps(dict(kind=kind)), encoding="utf-8")
        empty = cache/"partial"
        empty.mkdir()
        stamp = empty.stat().st_mtime_ns
        db = rt/"cluster/agent.sqlite3"
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("CREATE TABLE inventory_models(identifier,signature,result)")
            conn.execute("INSERT INTO inventory_models VALUES ('model','old','seen')")
            conn.execute("CREATE TABLE inventory_hashes(path PRIMARY KEY)")
            conn.executemany("INSERT INTO inventory_hashes VALUES (?)", [
                ("runtime/jobs/a",), ("state/runs/b",), ("state/data/c",)])
            conn.commit()
        settings = StorageSettings(rt, state)
        settings.save(dict(generation=str(gen),training=str(training)))
        settings.close()
        layout = settings.start()
        for key, kind in ((dataset,"dataset"), (model,"training_result")):
            self.assertEqual((layout.cache(kind)/"objects"/key/"file").read_bytes(), kind.encode())
        self.assertFalse(cache.exists())
        for kind in ("dataset", "training_result"):
            self.assertEqual((layout.cache(kind)/"partial").stat().st_mtime_ns, stamp)
        with closing(sqlite3.connect(db)) as conn:
            self.assertEqual(conn.execute("SELECT path FROM inventory_hashes").fetchall(), [("state/data/c",)])
            self.assertEqual(conn.execute("SELECT count(*) FROM inventory_models").fetchone()[0], 0)
        second = StorageSettings(rt, state)
        second.save(dict(training=str(gen)))
        second.close()
        merged = second.start()
        self.assertEqual(merged.cache("training_result"), merged.cache("dataset"))
        self.assertFalse((training/"transfer-cache").exists())
        for key, kind in ((dataset,"dataset"), (model,"training_result")):
            self.assertEqual((merged.cache(kind)/"objects"/key/"file").read_bytes(), kind.encode())

    def test_cleanup_failure_reports_original_and_starts(self):
        state, old, dest = self.prepare()
        before = snapshot(old)
        original = move._remove

        def locked(path):
            if path.name.startswith(".orbit-moved-"):
                raise PermissionError
            original(path)

        manager = StorageSettings(state/"runtime", state)
        with patch.object(move, "_rename", cross_volume(move._rename, state/"runtime")), patch.object(move, "_remove", locked):
            layout = manager.start()
        self.assertEqual(layout.jobs, dest/"jobs")
        self.assertEqual(snapshot(layout.jobs), before)
        remaining, = manager.doc["result"]["remaining"]
        self.assertEqual(snapshot(Path(remaining)), before)
        self.assertNotIn("pending", manager.doc)

    @unittest.skipUnless(os.name == "nt", "삭제 공유를 허용하지 않는 Windows 파일 핸들 검사")
    def test_windows_locked_original_allows_start_and_reports_remaining_path(self):
        import ctypes
        from ctypes import wintypes
        from zipfile import ZipFile

        state, old, dest = self.prepare()
        key = "d"*32
        job = old/key
        job.mkdir()
        (job/"job.json").write_text(json.dumps(dict(id=key, status="done")), encoding="utf-8")
        archive = job/"results.zip"
        with ZipFile(archive, "w") as z:
            z.writestr("result.txt", "saved")
        before = snapshot(old)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
        kernel.CreateFileW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        # GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, OPEN_EXISTING.
        # Copy and verification can read this file while cleanup cannot remove it.
        handle = kernel.CreateFileW(str(archive), 0x80000000, 0x3, None, 3, 0x80, None)
        if handle == wintypes.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            rt = state/"runtime"
            manager = StorageSettings(rt, state)
            with patch.object(move, "_rename", cross_volume(move._rename, rt)):
                layout = manager.start()
            self.assertEqual(layout.jobs, dest/"jobs")
            self.assertEqual(snapshot(layout.jobs), before)
            remaining, = manager.doc["result"]["remaining"]
            self.assertTrue((Path(remaining)/key/"results.zip").is_file())
            reopened = StorageSettings(rt, state)
            self.assertEqual(reopened.start().jobs, layout.jobs)
            self.assertEqual(reopened.doc["result"]["remaining"], [remaining])
            self.assertNotIn("pending", reopened.doc)
        finally:
            kernel.CloseHandle(handle)

    def test_live_previous_worker_defers_but_abandoned_record_moves(self):
        from stage2_web.cluster.ownership import storage_workers
        state, old, dest = self.prepare()
        rt = state/"runtime"
        key = "c"*32
        record = old/key/"job.json"
        record.parent.mkdir()
        record.write_text(json.dumps(dict(id=key,status="running")), encoding="utf-8")
        settings = StorageSettings(rt, state)
        env = dict(settings.layout.worker_env(), ORBIT_STUDIO_STATE_DIR=str(state),
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        cmd = [sys.executable, "-B", "-m", "stage2_web.experiment_worker"]
        with subprocess.Popen(cmd, cwd=PROJECT, env=env, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as worker:
            try:
                # A response proves the actual evaluator (including a Windows venv
                # redirector's child) has started and is waiting for more input.
                worker.stdin.write(b"{}\n")
                worker.stdin.flush()
                self.assertTrue(worker.stdout.readline(4096))
                self.assertIn("이전 필터 분석 작업자", storage_workers(settings.layout))
                self.assertEqual(settings.start().jobs, old)
                self.assertIn("이전 필터 분석 작업자", settings.doc["result"]["busy"])
                self.assertFalse((dest/"jobs").exists())
                self.assertIn("pending", settings.doc)
            finally:
                worker.stdin.close()
                worker.wait(timeout=30)
        self.assertEqual(settings.start().jobs, dest/"jobs")
        self.assertEqual(json.loads((dest/"jobs"/key/"job.json").read_text(encoding="utf-8"))["status"], "running")
        self.assertNotIn("pending", settings.doc)

    def test_postpones_recorded_transfer_and_lease(self):
        for table in ("transfer_requests", "execution_inbox"):
            with self.subTest(table=table):
                state, old, dest = self.prepare(table)
                rt = state/"runtime"
                db = rt/"cluster/agent.sqlite3"
                db.parent.mkdir()
                with closing(sqlite3.connect(db)) as conn:
                    conn.execute("CREATE TABLE transfer_requests(asset_id,state)")
                    conn.execute("CREATE TABLE execution_inbox(attempt_id,state)")
                    conn.execute("CREATE TABLE execution_outbox(attempt_id,sent)")
                    conn.execute(f"INSERT INTO {table} VALUES ('example','preparing')")
                    conn.commit()
                manager = StorageSettings(rt, state)
                self.assertEqual(manager.start().jobs, old)
                self.assertFalse((dest/"jobs").exists())
                self.assertIn("pending", manager.doc)
                self.assertEqual(manager.doc["result"]["status"], "deferred")
                self.assertTrue(manager.doc["result"]["busy"])


if __name__ == "__main__":
    _child(sys.argv[1], sys.argv[2])
