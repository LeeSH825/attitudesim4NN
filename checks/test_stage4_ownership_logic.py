"""Recovery, process containment and atomic registration on an isolated Windows state root."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event, Thread
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

from checks.stage0_runtime import PROJECT, safe_state
from stage2_web.cluster import job_object
from stage2_web.runs import RunBusyError, RunStore, write_json


CFG = {"duration_s": 2, "orbit_source": "elements", "attitude": {"model": "test"}}


def read_line(pipe, timeout):
    result = []
    reader = Thread(target=lambda: result.append(pipe.readline()), daemon=True)
    reader.start()
    reader.join(timeout)
    if not result:
        raise AssertionError("시험 보조 프로세스 응답 시간 초과")
    return result[0]


def reap(processes):
    """Terminate only previously recorded test descendants, tolerating their concurrent exit."""
    import psutil
    for p in reversed(processes):
        try:
            if p.is_running():
                p.kill()
        except psutil.NoSuchProcess:
            pass
    _, remaining = psutil.wait_procs(processes, timeout=5)
    if remaining:
        raise AssertionError("시험 자손 종료 시간 초과")


def ensure_scratch():
    safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
    for key in ("ORBIT_STUDIO_CLUSTER_KEY_DIR", "ORBIT_STUDIO_CLUSTER_CACHE_DIR",
                "BSK_SUPPORT_DATA_CACHE", "TORCH_HOME", "MPLCONFIGDIR"):
        if key in os.environ:
            safe_state(os.environ[key])


class StoreTests(unittest.TestCase):
    def setUp(self):
        ensure_scratch()
        root = tempfile.TemporaryDirectory(dir=safe_state(os.environ["TEMP"]))
        self.addCleanup(root.cleanup)
        self.store = RunStore(safe_state(Path(root.name) / "runtime"), start=False)
        self.addCleanup(self.store.close)
        self.local_id = uuid4().hex
        self.cluster = {"attempt_id": uuid4().hex, "job_id": uuid4().hex, "request_sha256": "3" * 64,
                        "issuer_node_id": uuid4().hex}

    def submit(self):
        return self.store.submit("시험", {}, CFG, job_id=self.local_id, cluster=self.cluster)

    def test_idempotent_registration_and_queue_guard(self):
        initial = self.submit()
        self.assertEqual(self.submit(), initial)
        self.assertEqual(self.store.find_cluster(self.local_id), initial)
        with self.assertRaises(ValueError):
            self.store.submit("시험", {}, CFG, job_id=self.local_id, cluster={**self.cluster, "request_sha256": "4"*64})
        self.assertTrue(self.store._queue.empty())
        with patch("stage2_web.runs.subprocess.Popen") as popen:
            popen.return_value.wait.return_value = 0
            self.store.open_queues()
            self.store._queue.put(self.local_id)
            self.store._queue.join()
            self.assertEqual(popen.call_count, 1)
        self.assertFalse(self.store.cancel_queued(self.local_id))

    def test_only_confirmed_inbox_resumes_remote_queue(self):
        self.submit()
        with patch("stage2_web.runs.subprocess.Popen") as popen:
            popen.return_value.wait.return_value = 0
            self.store.open_queues(cluster_ids=set())
            self.assertFalse(self.store.generation_busy())
            self.store.resume_cluster(set())
            self.assertEqual(self.store.find_cluster(self.local_id)["status"], "queued")
            popen.assert_not_called()
            self.store.resume_cluster({self.local_id})
            self.store.resume_cluster({self.local_id})
            self.store._queue.join()
            self.assertEqual(popen.call_count, 1)
            self.assertEqual(self.store.find_cluster(self.local_id)["status"], "done")

    def test_cancel_only_before_start(self):
        self.submit()
        self.assertTrue(self.store.cancel_queued(self.local_id))
        self.assertFalse(self.store.cancel_queued(self.local_id))
        self.store._queue.put(self.local_id)
        with patch("stage2_web.runs.subprocess.Popen") as popen:
            self.store.open_queues()
            self.store._queue.join()
            popen.assert_not_called()
        self.assertTrue(self.store.find_cluster(self.local_id)["cancelled"])

    def test_evidence_checked_again_before_recovery(self):
        self.submit()
        self.store._update(self.local_id, status="running")
        directory = self.store.jobs / self.local_id
        write_json(directory / "summary.json", {})
        path = directory / "job.json"
        initial = path.read_bytes()
        self.assertFalse(self.store.classify()["generation"][self.local_id])
        self.assertEqual(path.read_bytes(), initial)
        self.store.reconcile()
        self.assertEqual(self.store.find_cluster(self.local_id)["status"], "failed")
        self.store._update(self.local_id, status="running")
        (directory / "results.zip").touch()
        self.store.reconcile()
        self.assertEqual(self.store.find_cluster(self.local_id)["status"], "done")

    def test_recover_training_requires_config_model_and_sha(self):
        manager = self.store.training
        manager.output = self.store.folder / "test-outputs"
        for case in ("valid", "missing_model", "wrong_sha", "missing_config"):
            key = uuid4().hex
            directory = manager.folder / key
            output = manager.output / key
            directory.mkdir()
            output.mkdir(parents=True)
            job = dict(id=key, created_at="0", status="running", request={"mode": "sensor"})
            manager.records[key] = job
            write_json(directory / "job.json", job)
            result = {"checkpoint_sha256": hashlib.sha256(b"model").hexdigest()}
            if case == "wrong_sha":
                result["checkpoint_sha256"] = "0"*64
            write_json(output / "web_result.json", result)
            if case != "missing_model":
                (output / "pretrain_selected.pt").write_bytes(b"model")
            if case != "missing_config":
                write_json(output / "config.json", {})
            manager.reconcile()
            with self.subTest(case=case):
                entry = manager.get(key)
                self.assertEqual(entry["status"], "done" if case == "valid" else "failed")
                if case == "valid":
                    self.assertEqual(entry["result"], result)

    @unittest.skipUnless(os.name == "nt", "Windows Job Object 편입 실패 주입")
    def test_failed_job_attachment_keeps_persisted_queues_closed(self):
        from stage2_web.cluster import ownership
        self.submit()
        self.store._update(self.local_id, status="running")
        path = self.store.jobs / self.local_id / "job.json"
        before = path.read_bytes()
        with patch.object(job_object, "attach", return_value={"ok": False}):
            startup = ownership.Startup()
        self.addCleanup(startup.close)
        startup.start(self.store, None)
        self.assertEqual(startup.status()["reason"], "job_object_unavailable")
        self.assertIsNone(startup.thread)
        self.assertFalse(self.store._thread.is_alive())
        self.assertIsNone(self.store.training.pool)
        self.assertIsNone(self.store.experiments.worker)
        self.assertFalse(self.store.batches.thread.is_alive())
        self.assertEqual(path.read_bytes(), before)

    def test_ownership_uses_cwd_id_and_visibility(self):
        import psutil
        from unittest.mock import Mock
        from stage2_web.cluster import ownership
        self.submit()
        p = Mock(pid=123)
        p.name.return_value = "python.exe"
        p.username.return_value = "tester"
        p.cmdline.return_value = [sys.executable, "-B", "-m", "stage2_web.runs", str(self.store.jobs / self.local_id)]
        p.cwd.return_value = str(PROJECT)
        with patch.object(job_object, "contains", return_value=False):
            known = ownership._worker(p, self.store, "tester")
            self.assertEqual((known["ownership"], known["record_id"]), ("owned_previous", self.local_id))
            p.cwd.return_value = str(self.store.folder)
            self.assertEqual(ownership._worker(p, self.store, "tester")["ownership"], "unknown")
            p.cwd.side_effect = psutil.AccessDenied(p.pid)
            self.assertEqual(ownership._worker(p, self.store, "tester")["ownership"], "unknown")

    @unittest.skipUnless(os.name == "nt", "Windows file sharing")
    def test_exclusive_handle_released_and_timeout(self):
        # A separate process holds a real file without FILE_SHARE_DELETE or FILE_SHARE_READ.
        kernel_script = """
import ctypes,sys,time
from ctypes import wintypes as w
k=ctypes.WinDLL("kernel32",use_last_error=True)
k.CreateFileW.restype=w.HANDLE
k.CreateFileW.argtypes=[w.LPCWSTR,w.DWORD,w.DWORD,w.LPVOID,w.DWORD,w.DWORD,w.HANDLE]
h=k.CreateFileW(sys.argv[1],0x80000000,0,None,3,0,None)
if h==w.HANDLE(-1).value: raise ctypes.WinError(ctypes.get_last_error())
print("locked",flush=True)
if sys.argv[2] == "hold":
    sys.stdin.buffer.read(1)
else:
    time.sleep(float(sys.argv[2]))
"""
        from stage2_web import jobs
        publish = jobs._publish_output
        for duration in (.3, 15):
            self.local_id = uuid4().hex
            processes = []

            def locked(source, target):
                p = subprocess.Popen([sys.executable, "-B", "-c", kernel_script, str(source / "job.json"),
                                      "hold" if duration > 10 else str(duration)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=PROJECT)
                processes.append(p)
                try:
                    self.assertEqual(read_line(p.stdout, 8).strip(), b"locked")
                    publish(source, target)
                finally:
                    # EOF reaches the interpreter holding the handle, including through a venv launcher.
                    p.stdin.close()
                    p.wait(timeout=5)
                    p.stdout.close()

            with patch.object(jobs, "_publish_output", locked):
                start = time.monotonic()
                if duration > 10:
                    with self.assertRaises(PermissionError):
                        self.submit()
                    self.assertGreaterEqual(time.monotonic()-start, 9.5)
                    self.assertIsNone(self.store.find_cluster(self.local_id))
                else:
                    self.submit()
                    self.assertEqual(self.store.find_cluster(self.local_id)["id"], self.local_id)
            self.assertFalse(list(self.store.jobs.glob(".submitting-*")))
        error = PermissionError("unrelated")
        error.winerror = 123
        with patch.object(Path, "rename", side_effect=error) as rename, self.assertRaises(PermissionError):
            self.submit()
        rename.assert_called_once()


@unittest.skipUnless(os.name == "nt", "Windows file sharing")
class RunDeletionTests(unittest.TestCase):
    def setUp(self):
        ensure_scratch()
        root = tempfile.TemporaryDirectory(dir=safe_state(os.environ["TEMP"]))
        self.addCleanup(root.cleanup)
        self.store = RunStore(safe_state(Path(root.name) / "runtime"), start=False)
        self.addCleanup(self.store.close)
        self.key = self.completed_record()
        self.directory = self.store.jobs / self.key
        self.removed = self.store.jobs / (".deleting-" + self.key)

    def completed_record(self):
        key = self.store.submit("삭제 시험", {}, CFG)["id"]
        write_json(self.store.jobs / key / "summary.json", {"attitude_preview": []})
        self.store._update(key, status="done", stage="done", progress=100)
        return key

    def test_delete_retries_without_blocking_other_reads(self):
        other = self.completed_record()
        opened = Event()
        retrying = Event()

        def hold_file():
            # The Windows CRT opens regular files without FILE_SHARE_DELETE.
            with (self.directory / "job.json").open("rb"):
                opened.set()
                self.assertTrue(retrying.wait(5))
                time.sleep(.3)

        def read_during_backoff():
            self.assertTrue(retrying.wait(5))
            return {record["id"] for record in self.store.list()}, self.store.get(other)["id"]

        with ThreadPoolExecutor(max_workers=2) as pool:
            holder = pool.submit(hold_file)
            reader = pool.submit(read_during_backoff)

            def backoff(delay):
                if not retrying.is_set():
                    retrying.set()
                    # Keep this retry in its wait until the reader finishes. A normal 0.3 s
                    # handle release alone would let a lock-holding implementation pass 0.5 s.
                    try:
                        observed = reader.result(timeout=.5)
                    except TimeoutError:
                        self.fail("삭제 재시도 대기 중 list/get이 0.5초 안에 완료되지 않았습니다.")
                    self.assertEqual(observed, ({self.key, other}, other))
                time.sleep(delay)

            try:
                self.assertTrue(opened.wait(5))
                with self.assertRaises(PermissionError) as busy:
                    self.directory.rename(self.removed)
                self.assertIn(busy.exception.winerror, (5, 32, 33))
                with patch("stage2_web.runs.sleep", side_effect=backoff) as pause:
                    self.assertEqual(self.store.delete(self.key), {"id": self.key})
                self.assertTrue(pause.called)
            finally:
                retrying.set()
                holder.result(timeout=5)
        with self.assertRaises(KeyError):
            self.store.get(self.key)
        self.assertFalse(self.directory.exists())
        self.assertFalse(self.removed.exists())

    def test_delete_persistent_handle_exhausts_backoff(self):
        before = (self.directory / "job.json").read_bytes()
        with (
            (self.directory / "job.json").open("rb"),
            patch.object(Path, "rename", autospec=True, side_effect=Path.rename) as rename,
            patch("stage2_web.runs.sleep", wraps=time.sleep) as pause,
        ):
            start = time.monotonic()
            with self.assertRaises(RunBusyError) as busy:
                self.store.delete(self.key)
            self.assertGreaterEqual(time.monotonic() - start, 9)
        self.assertEqual(str(busy.exception), "실행 파일이 사용 중입니다. 잠시 후 다시 시도하세요.")
        self.assertEqual(rename.call_count, 9)
        self.assertEqual([call.args[0] for call in pause.call_args_list], [.05, .1, .2, .4, .8, 1.6, 3.2, 3.2])
        self.assertEqual(self.store.get(self.key)["status"], "done")
        self.assertEqual((self.directory / "job.json").read_bytes(), before)
        self.assertFalse(self.removed.exists())

    def test_delete_other_permission_errors_do_not_retry(self):
        for winerror in (None, 13):
            problem = PermissionError("rename denied")
            if winerror is not None:
                problem.winerror = winerror
            with (
                self.subTest(winerror=winerror),
                patch.object(Path, "rename", side_effect=problem) as rename,
                patch("stage2_web.runs.sleep") as pause,
            ):
                with self.assertRaises(RunBusyError) as busy:
                    self.store.delete(self.key)
                self.assertIs(busy.exception.__cause__, problem)
                rename.assert_called_once_with(self.removed)
                pause.assert_not_called()
                self.assertTrue(self.directory.is_dir())
                self.assertFalse(self.removed.exists())

    def test_delete_rechecks_readers_before_retry(self):
        with ExitStack() as readers, ThreadPoolExecutor(max_workers=1) as pool, (self.directory / "job.json").open("rb"):
            def new_reader(delay):
                pool.submit(readers.enter_context, self.store.read_record(self.key)).result(timeout=1)

            with patch("stage2_web.runs.sleep", side_effect=new_reader) as pause:
                with self.assertRaisesRegex(RunBusyError, "실행 결과를 읽거나 다운로드"):
                    self.store.delete(self.key)
            pause.assert_called_once_with(.05)
        self.assertEqual(self.store.get(self.key)["status"], "done")
        self.assertFalse(self.removed.exists())


# PowerShell is a native child in the server's innermost Job. Unlike Windows'
# Python venv launcher it creates no intervening Job before this CreateProcessW.
NATIVE_JOB = r"""
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
using System.Text;
public class NativeJobChild {
    [DllImport("kernel32", CharSet=CharSet.Unicode, SetLastError=true)]
    static extern bool CreateProcessW(string application, StringBuilder args, IntPtr pa, IntPtr ta,
        bool inherit, uint flags, IntPtr environment, string cwd, IntPtr startup, IntPtr info);
    [DllImport("kernel32")]
    static extern bool CloseHandle(IntPtr handle);
    [DllImport("kernel32", CharSet=CharSet.Unicode, SetLastError=true)]
    static extern IntPtr CreateJobObjectW(IntPtr attributes, string name);
    [DllImport("kernel32", SetLastError=true)]
    static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
    [DllImport("kernel32")]
    static extern IntPtr GetCurrentProcess();
    // The native owner keeps its only handle until termination.
    static IntPtr controlJob;
    public static void EnterControlJob() {
        controlJob = CreateJobObjectW(IntPtr.Zero, null);
        if (controlJob == IntPtr.Zero || !AssignProcessToJobObject(controlJob, GetCurrentProcess()))
            throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error());
    }
    public static int Probe() {
        int startupSize = IntPtr.Size == 8 ? 104 : 68;
        IntPtr startup = Marshal.AllocHGlobal(startupSize);
        IntPtr info = Marshal.AllocHGlobal(2 * IntPtr.Size + 8);
        try {
            Marshal.Copy(new byte[startupSize], 0, startup, startupSize);
            Marshal.WriteInt32(startup, startupSize);
            bool ok = CreateProcessW(Environment.GetEnvironmentVariable("ComSpec"),
                new StringBuilder("cmd.exe /d /c exit 0"), IntPtr.Zero, IntPtr.Zero, false, 0x01000000,
                IntPtr.Zero, null, startup, info);
            if (!ok) return Marshal.GetLastWin32Error();
            CloseHandle(Marshal.ReadIntPtr(info));
            CloseHandle(Marshal.ReadIntPtr(info, IntPtr.Size));
            return 0;
        } finally {
            Marshal.FreeHGlobal(info);
            Marshal.FreeHGlobal(startup);
        }
    }
}
'@
"""
DIRECT_BREAKAWAY = NATIVE_JOB + "[Console]::WriteLine([NativeJobChild]::Probe())"
NO_KILL_CONTROL = NATIVE_JOB + r"""
[NativeJobChild]::EnterControlJob()
$child = [Diagnostics.Process]::new()
$child.StartInfo.UseShellExecute = $false
$child.StartInfo.FileName = $env:JOB_TEST_PYTHON
$child.StartInfo.Arguments = '-B -c "import os, time; print(os.getpid(), flush=True); time.sleep(40)"'
$child.StartInfo.RedirectStandardOutput = $true
$child.Start() | Out-Null
$interpreter = $child.StandardOutput.ReadLine()
[Console]::WriteLine("$PID $($child.Id) $interpreter")
Start-Sleep -Seconds 40
"""


@unittest.skipUnless(os.name == "nt", "Windows Job Object")
class JobObjectTests(unittest.TestCase):
    def test_job_owns_tree_and_forbids_breakaway(self):
        import psutil
        ensure_scratch()
        workspace = tempfile.TemporaryDirectory(dir=safe_state(os.environ["TEMP"]))
        self.addCleanup(workspace.cleanup)
        probe = Path(workspace.name) / "native.ps1"
        probe.write_text(DIRECT_BREAKAWAY, encoding="ascii", newline="\n")
        script = """
import json, os, subprocess, sys, time
from stage2_web.cluster import job_object
status=job_object.attach()
cmd=[sys.executable,"-B","-c","import time; time.sleep(40)"]
from pathlib import Path
scratch = Path(sys.argv[1]).parent
native_env = dict(os.environ, PSModuleAnalysisCachePath=str(scratch / "module-cache"),
                  APPDATA=str(scratch), LOCALAPPDATA=str(scratch))
native = subprocess.Popen(["powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-Command",
                           Path(sys.argv[1]).read_text(encoding="ascii")], env=native_env, stdout=subprocess.PIPE)
native_member = job_object.contains(native.pid)
native_error = int(native.communicate(timeout=30)[0].strip())
nested = '''import json, os, subprocess, time
cmd = ''' + repr(cmd) + '''
try:
    escaped_process = subprocess.Popen(cmd, creationflags=0x01000000)
except OSError as exc:
    if exc.winerror != 5:
        raise
    flagged_pid = None
else:
    flagged_pid = escaped_process.pid
grandchild = subprocess.Popen(cmd)
print(json.dumps([flagged_pid, os.getpid(), grandchild.pid]), flush=True)
time.sleep(40)
'''
child = subprocess.Popen([sys.executable, "-B", "-c", nested], stdout=subprocess.PIPE)
flagged_pid, child_python, grandchild = json.loads(child.stdout.readline())
retained = flagged_pid is None or job_object.contains(flagged_pid)
print(json.dumps([status, native_member, native_error, retained, os.getpid(), child.pid, child_python,
                  grandchild, flagged_pid]), flush=True)
time.sleep(40)
"""
        wrapper = subprocess.Popen([sys._base_executable, "-B", "-c", script, str(probe)], cwd=PROJECT,
                                   env={**os.environ, "__PYVENV_LAUNCHER__": sys.executable},
                                   stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
        own = psutil.Process(wrapper.pid)
        descendants = []
        try:
            (status, native_member, native_error, retained, server_pid, child_pid, child_python,
             grandchild, flagged) = json.loads(read_line(wrapper.stdout, 40))
            self.assertEqual((server_pid, own.ppid()), (wrapper.pid, os.getpid()))
            descendants = own.children(recursive=True)
            ids = {p.pid for p in descendants} | {own.pid}
            self.assertTrue({server_pid, child_pid, child_python, grandchild} <= ids)
            self.assertTrue(status["ok"] and status["in_job"])
            self.assertFalse(status["inheritable"])
            self.assertTrue(native_member)
            self.assertEqual(native_error, 5)
            self.assertTrue(retained)
            if flagged is not None:
                self.assertIn(flagged, ids)
            psutil.Process(server_pid).kill()
            wrapper.wait(timeout=10)
            _, alive = psutil.wait_procs(descendants, timeout=10)
            self.assertEqual(alive, [])
            self.assertEqual(status["limit_flags"], 0x2000)
        finally:
            children = descendants or (own.children(recursive=True) if own.is_running() else [])
            reap(children)
            if wrapper.poll() is None:
                wrapper.kill()
            wrapper.wait(timeout=10)
            wrapper.stdout.close()

    def test_native_job_without_kill_on_close_leaves_worker_alive(self):
        import psutil
        ensure_scratch()
        with tempfile.TemporaryDirectory(dir=safe_state(os.environ["TEMP"])) as temp:
            env = dict(os.environ, JOB_TEST_PYTHON=sys.executable, APPDATA=temp, LOCALAPPDATA=temp,
                       PSModuleAnalysisCachePath=str(Path(temp) / "module-cache"))
            native = subprocess.Popen(["powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive",
                                       "-Command", NO_KILL_CONTROL], cwd=PROJECT, env=env,
                                      stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
            owner = psutil.Process(native.pid)
            recorded = []
            try:
                owner_pid, launcher_pid, worker_pid = map(int, read_line(native.stdout, 30).split())
                recorded = owner.children(recursive=True)
                self.assertEqual(owner_pid, owner.pid)
                self.assertTrue({launcher_pid, worker_pid} <= {p.pid for p in recorded})
                worker = next(p for p in recorded if p.pid == worker_pid)
                native.kill()
                native.wait(timeout=10)
                with self.assertRaises(psutil.TimeoutExpired):
                    worker.wait(timeout=.5)
            finally:
                children = recorded or (owner.children(recursive=True) if owner.is_running() else [])
                reap(children)
                if native.poll() is None:
                    native.kill()
                native.wait(timeout=10)
                native.stdout.close()
