"""Linux worker containment and installation identity, with injected kernel/manager inputs."""

import builtins
import json
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from checks import cluster_harness
from checks.stage0_runtime import PROJECT, safe_state
from stage2_web.cluster import capabilities, ownership, service_unit


UNIT = "orbit-studio-test-012abc.service"
PREFIX = "/user.slice/user-123.slice/user@123.service/"
GROUP = PREFIX + "app.slice/" + UNIT
CGROUP = "0::" + GROUP + "\n"
SHOW = {
    "Id": UNIT, "ControlGroup": GROUP, "KillMode": "control-group", "SendSIGKILL": "yes",
    "MainPID": "456", "InvocationID": "a" * 32, "ActiveState": "active",
}


class ServiceUnitTests(unittest.TestCase):
    def startup(self, cgroups=(CGROUP, CGROUP), show=SHOW, invocation=SHOW["InvocationID"], error=None):
        raw = "\n".join(f"{k}={v}" for k, v in show.items())
        store = Mock()
        with (
            patch.object(ownership, "protection", service_unit),
            patch.object(service_unit, "_cgroup", side_effect=cgroups),
            patch.object(os, "getuid", create=True, return_value=123),
            patch.object(os, "getpid", return_value=456),
            patch.dict(os.environ, {"INVOCATION_ID": invocation}),
            patch.object(subprocess, "run", return_value=Mock(stdout=raw), side_effect=error) as run,
            patch.object(ownership, "previous_workers", return_value={}),
        ):
            startup = ownership.Startup()
            startup.start(store, None)
            if startup.thread:
                startup.thread.join(timeout=5)
                self.assertFalse(startup.thread.is_alive())
            return startup, store, run

    def assert_blocked(self, check, **kwargs):
        startup, store, run = self.startup(**kwargs)
        status = startup.status()
        self.assertEqual(status["job_object"], {"ok": False, "reason": "service_unit_unavailable", "check": check})
        self.assertEqual((status["state"], status["reason"]), ("blocked", "service_unit_unavailable"))
        self.assertIn("systemd 사용자 서비스", status["error"])
        store.open_queues.assert_not_called()
        self.assertNotIn("queues_open", status["steps"])
        if check != "cgroup_changed":
            store.classify.assert_not_called()
            self.assertIsNone(startup.thread)
        return run

    def test_only_user_service_cgroup_v2_is_accepted(self):
        for text, expected in (
            ("1:name=systemd:" + GROUP + "\n", "cgroup_format"),
            (CGROUP + "1:name=systemd:" + GROUP, "cgroup_format"),
            (CGROUP + CGROUP, "cgroup_format"), ("", "cgroup_format"),
            (CGROUP.replace("user-123.", "user-124."), "not_service_unit"),
            (CGROUP.replace("user@123.", "user@124."), "not_service_unit"),
            ("0::/user.slice/user-123.slice/session-3.scope", "not_service_unit"),
            ("0::" + PREFIX + "init.scope", "not_service_unit"),
            ("0::" + PREFIX + "app.slice/orbit-studio-test-abcd.scope", "not_service_unit"),
            ("0::" + PREFIX + "foreign.service/" + UNIT, "not_service_unit"),
            (CGROUP.replace(UNIT, "foreign.service"), "unit_name"),
            (CGROUP.replace(UNIT, "orbit-studio-test-xyz.service"), "unit_name"),
        ):
            with self.subTest(text=text):
                self.assert_blocked(expected, cgroups=[text]).assert_not_called()

    def test_systemctl_properties_block_before_recovery(self):
        for key, value, check in (
            ("Id", "another.service", "id"), ("ControlGroup", GROUP + "/elsewhere", "control_group"),
            ("KillMode", "process", "kill_mode"), ("KillMode", "mixed", "kill_mode"),
            ("KillMode", "none", "kill_mode"), ("SendSIGKILL", "no", "send_sigkill"),
            ("MainPID", "457", "main_pid"), ("InvocationID", "b" * 32, "invocation_id"),
            ("InvocationID", "", "invocation_id"), ("ActiveState", "deactivating", "active_state"),
        ):
            with self.subTest(key=key, value=value):
                self.assert_blocked(check, show={**SHOW, key: value})
        self.assert_blocked("invocation_id", invocation="")

    def test_systemctl_failure_is_closed(self):
        for error in (FileNotFoundError(), subprocess.TimeoutExpired("systemctl", 10),
                      subprocess.CalledProcessError(1, "systemctl")):
            with self.subTest(error=type(error)):
                self.assert_blocked("systemctl_unavailable", error=error)

    def test_cgroup_is_rechecked_before_opening_queues(self):
        self.assert_blocked("cgroup_changed", cgroups=[CGROUP, CGROUP.replace(UNIT, "orbit-studio-node.service")])
        self.assert_blocked("cgroup_changed", cgroups=[CGROUP, "0::/"])

    def test_valid_service_opens_queues_and_keeps_invocation_private(self):
        escaped = GROUP.replace("app.slice", r"app.slice/orbit\x2dworker.slice")
        self.assertEqual(service_unit._location("0::" + escaped, 123)["control_group"], escaped)
        for unit, state in ((UNIT, "active"), ("orbit-studio-node.service", "activating")):
            group = GROUP.replace(UNIT, unit)
            cgroup = "0::" + group + "\n"
            with self.subTest(unit=unit):
                startup, store, run = self.startup(
                    cgroups=[cgroup, cgroup], show={**SHOW, "Id": unit, "ControlGroup": group, "ActiveState": state})
                status = startup.status()
                self.assertEqual(status["state"], "open")
                self.assertEqual(status["job_object"], {"ok": True, "mechanism": "systemd_user_service", "unit": unit,
                                                       "control_group": group, "main_pid": 456,
                                                       "kill_mode": "control-group"})
                store.open_queues.assert_called_once_with(cluster_ids=set())
                args, kwargs = run.call_args
                self.assertEqual(args[0], ["systemctl", "--user", "show", unit,
                                           "--property=Id,ControlGroup,KillMode,MainPID,InvocationID,ActiveState,SendSIGKILL"])
                self.assertEqual(kwargs["timeout"], 10)
                self.assertIs(kwargs["stdin"], subprocess.DEVNULL)
                self.assertTrue(kwargs["check"])

    def test_contains_requires_same_cgroup_and_creation_time(self):
        for group, created, expected in ((CGROUP, 2, True), (CGROUP, 1, True), (CGROUP, 0, False),
                                         ("0::/other", 2, False)):
            with self.subTest(group=group, created=created):
                worker, server = Mock(), Mock()
                worker.create_time.return_value = created
                worker.is_running.return_value = True
                server.create_time.return_value = 1
                with (patch.object(service_unit.psutil, "Process", side_effect=[worker, server]),
                      patch.object(service_unit, "_cgroup", side_effect={123: group, "self": CGROUP}.__getitem__)):
                    self.assertIs(service_unit.contains(123), expected)
        with patch.object(service_unit.psutil, "Process", side_effect=service_unit.psutil.NoSuchProcess(123)):
            self.assertFalse(service_unit.contains(123))


class BindingTests(unittest.TestCase):
    def test_machine_id_hash_and_path_binding_without_winreg(self):
        import_module = builtins.__import__

        def checked_import(name, *args, **kwargs):
            if name == "winreg":
                self.fail("Linux installation binding imported winreg")
            return import_module(name, *args, **kwargs)

        key = b"1234abcd" * 4
        folder = Path(__file__).parent
        with (patch.object(ownership.sys, "platform", "linux"),
              patch("builtins.__import__", side_effect=checked_import),
              patch.object(Path, "read_bytes", autospec=True, return_value=key + b"\n") as read):
            first = ownership.installation_binding(folder)
            read.assert_called_once_with(Path("/etc/machine-id"))
            second = ownership.installation_binding(folder / "another")
            self.assertEqual(first["machine_guid_sha256"], sha256(key).hexdigest())
            self.assertEqual(second["machine_guid_sha256"], first["machine_guid_sha256"])
            self.assertNotEqual(first["state_root_sha256"], second["state_root_sha256"])
            read.return_value = b"f" * 32
            self.assertNotEqual(ownership.installation_binding(folder)["machine_guid_sha256"], first["machine_guid_sha256"])

    def test_invalid_machine_id_refused(self):
        for data in (b"", b"A" * 32, b"a" * 31, b"a" * 33, b"a" * 15 + b" " + b"a" * 16, b"g" * 32):
            with (self.subTest(data=data), patch.object(ownership.sys, "platform", "linux"),
                  patch.object(Path, "read_bytes", return_value=data), self.assertRaises(OSError)):
                ownership.installation_binding(Path(__file__).parent)

    def test_python3_worker_names_preserve_record_and_command_matching(self):
        from stage2_web.runs import PROJECT
        store = Mock(jobs=PROJECT / "jobs")
        store.batch_job_states.return_value = {"r": "running"}
        worker = Mock(pid=os.getpid() + 1)
        worker.username.return_value = "tester"
        worker.cwd.return_value = str(PROJECT)
        argv = ["python", "-B", "-m", "stage2_web.runs", str(store.jobs / "r")]
        with patch.object(ownership.protection, "contains", return_value=False):
            for name in ("python3", "python3.13", "python3x", "bash"):
                with self.subTest(name=name):
                    worker.name.return_value = name
                    worker.cmdline.return_value = argv
                    result = ownership._worker(worker, store, "tester")
                    if name in ("python3", "python3.13"):
                        self.assertEqual((result["ownership"], result["record_id"]), ("owned_previous", "r"))
                    else:
                        self.assertIsNone(result)
            worker.name.return_value = "python3.13"
            worker.cmdline.return_value = ["python", "-m", "stage2_web.runs", str(store.jobs / "r")]
            self.assertIsNone(ownership._worker(worker, store, "tester"))


class ArchiveBuild(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=safe_state(os.environ["TEMP"]))
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.revision = "a1" * 20
        self.metadata = self.root / "orbit-build.json"
        self.addCleanup(patch.stopall)
        patch.object(capabilities, "__file__", str(self.root / "stage2_web/cluster/capabilities.py")).start()
        patch.object(cluster_harness, "PROJECT", self.root).start()

    def write(self, **changes):
        self.metadata.write_text(json.dumps({"format": "orbit-studio-build/1", "commit": self.revision, **changes}),
                                 encoding="utf8")

    def test_archive_format_and_commit_validated_without_children(self):
        with patch("subprocess.Popen", side_effect=AssertionError("archive spawned a process")):
            for data in (None, b"{", b"[]", b"null",
                         json.dumps({"format": "other", "commit": self.revision}).encode(),
                         json.dumps({"format": "orbit-studio-build/1", "commit": "b" * 39}).encode()):
                with self.subTest(data=data):
                    if data is not None:
                        self.metadata.write_bytes(data)
                    self.assertEqual(capabilities._source_revision.__wrapped__(), "source")
                    with self.assertRaises(ValueError):
                        cluster_harness.build_identifier()
            self.write()
            self.assertEqual(capabilities._source_revision.__wrapped__(), "source-" + self.revision[:12])
            self.assertEqual(cluster_harness.build_identifier(),
                             {"commit": self.revision, "source": "git-archive", "worktree_changes_sha256": None})
            with patch.dict(os.environ, {"ORBIT_STUDIO_INSTALL_ROOT": str(self.root)}):
                (self.root / "current.json").write_bytes(b'{"tag":"v1.2.3"}')
                self.assertEqual(capabilities._version(), "v1.2.3")

    def test_git_has_priority_over_archive_metadata(self):
        self.write()
        head = "b2" * 20
        (self.root / ".git").mkdir()
        (self.root / ".git/HEAD").write_text(head, encoding="ascii")
        self.assertEqual(capabilities._source_revision.__wrapped__(), "source-" + head[:12])
        with patch("subprocess.check_output", side_effect=[head.encode(), b"", b""]):
            result = cluster_harness.build_identifier()
        self.assertEqual(result["commit"], head)
        self.assertNotIn("source", result)
        self.assertRegex(result["worktree_changes_sha256"], r"^[a-f0-9]{64}$")


class ServiceFiles(unittest.TestCase):
    def test_service_and_exec_script_are_lf(self):
        directory = PROJECT / "scripts/linux"
        for name in ("orbit-studio-node.service", "orbit-studio-node.sh", "node.env.example", "node.sh", "README.md"):
            self.assertNotIn(b"\r", (directory / name).read_bytes(), name)
        lines = (directory / "orbit-studio-node.service").read_text("utf8").splitlines()
        for prop in ("Type=exec", "KillMode=control-group", "SendSIGKILL=yes", "KillSignal=SIGINT",
                     "ExecStart=%h/orbit_studio_node/current/scripts/linux/orbit-studio-node.sh"):
            self.assertIn(prop, lines)
        self.assertIn('exec "$ROOT/.venv/bin/python" -B -m stage2_web.server --port "${ORBIT_STUDIO_PORT:-8012}"',
                      (directory / "orbit-studio-node.sh").read_text("utf8").splitlines())
