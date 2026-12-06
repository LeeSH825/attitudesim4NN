"""Single-mode configuration, ownership, deferred runtime and release contracts."""
from contextlib import closing, ExitStack, redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import socket
import sqlite3
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from checks.stage0_runtime import PROJECT, safe_state
from orbit_update import deployment, launcher
from stage2_web.cluster import config, job_object, membership, ownership, service_unit
from stage2_web.cluster.agent import AgentStore
from stage2_web.cluster.errors import ClusterError
from stage2_web.cluster.runtime import Runtime


NETWORK = dict(name="검증", advertise_host="127.0.0.1", bind_host="127.0.0.1", port=0)


class ScratchTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=safe_state(os.environ["TEMP"]))
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(patch.dict(os.environ))
        # Both services use the scratch store's own cache regardless of the parent process.
        os.environ.pop("ORBIT_STUDIO_CLUSTER_CACHE_DIR", None)
        os.environ.pop("ORBIT_STUDIO_INSTALL_ROOT", None)


class SingleMode(ScratchTest):

    def test_default_and_override(self):
        with patch.dict(os.environ):
            for mode in (None, "", "on", "off", "On"):
                with self.subTest(mode=mode):
                    if mode is None:
                        os.environ.pop("ORBIT_STUDIO_CLUSTER_MODE", None)
                    else:
                        os.environ["ORBIT_STUDIO_CLUSTER_MODE"] = mode
                    if mode == "On":
                        with self.assertRaises(ValueError):
                            config.read_cluster_settings()
                    else:
                        self.assertIs(config.read_cluster_settings().enabled, mode != "off")

    def test_source_key_directory_follows_membership(self):
        from stage2_web.cluster.web import LocalCluster
        with patch.dict(os.environ), patch.object(config, "STATE_ROOT", config.PROJECT_ROOT):
            for key in ("ORBIT_STUDIO_CLUSTER_MODE", "ORBIT_STUDIO_CLUSTER_KEY_DIR", "ORBIT_STUDIO_STATE_DIR"):
                os.environ.pop(key, None)
            settings = config.read_cluster_settings(self.root)
            self.assertIsNone(settings.key_dir)
            local = LocalCluster(settings, SimpleNamespace(folder=self.root, training=None), 0)
            self.addCleanup(local.close)
            self.assertIsNone(local.sessions)
            public = local.status(False)
            self.assertFalse(public["network"])
            self.assertIn("ORBIT_STUDIO_CLUSTER_KEY_DIR", public["key_dir_notice"])
            self.assertNotIn("key_dir", public)
            self.assertFalse(any(self.root.rglob("operator-login.txt")))
            folder = self.root / "cluster"
            folder.mkdir(exist_ok=True)
            (folder / "coordinator.sqlite3").touch()
            with self.assertRaisesRegex(ValueError, "소스 실행에는 ORBIT_STUDIO_CLUSTER_KEY_DIR"):
                config.read_cluster_settings(self.root)

    def test_settings_ignored_and_deprecated_cli(self):
        path = self.root / "settings.json"
        message = "--cluster-mode는 v1.1.1부터 쓰지 않습니다. 노드 네트워크는 앱의 «노드 네트워크» 화면에서 만들거나 참가합니다."
        with patch.dict(os.environ), ExitStack() as stack:
            os.environ.pop("ORBIT_STUDIO_CLUSTER_MODE", None)
            for name in ("_apply_pending", "_version_dir", "_environment"):
                stack.enter_context(patch.object(launcher, name, return_value=self.root))
            proc = stack.enter_context(patch.object(launcher.subprocess, "Popen"))
            proc.return_value.__enter__.return_value.wait.return_value = 0
            for previous in (None, b'{ "cluster_mode": "off" }\n', b"invalid JSON"):
                if previous:
                    path.write_bytes(previous)
                for mode in ("off", "on"):
                    before = path.stat().st_mtime_ns if path.exists() else None
                    with self.subTest(mode=mode, existing=bool(previous)), patch.object(
                        sys, "argv", ["start", "--no-browser", "--cluster-mode", mode]
                    ), patch.object(launcher, "configure_output"), redirect_stdout(io.StringIO()) as output:
                        self.assertEqual(launcher.main(self.root), 0)
                        self.assertEqual(output.getvalue().splitlines(), [message])
                        self.assertNotIn("ORBIT_STUDIO_CLUSTER_MODE", proc.call_args.kwargs["env"])
                        self.assertEqual(path.read_bytes() if path.exists() else None, previous)
                        self.assertEqual(path.stat().st_mtime_ns if path.exists() else None, before)

    def test_browser_targets_current_network_roles(self):
        root_url = "http://127.0.0.1:49123/"
        code = "A" * 43
        node_link = root_url + "#cluster/login/" + code
        # Members land on the node page. Other PCs log in and stay on the start page.
        targets = {"agent": node_link, "coordinator": node_link, "unconfigured": root_url + "#login/" + code}
        for status, ready_link, expected_delay in (
            ({"enabled": True, "role": "unconfigured"}, True, .5), ({"enabled": True, "role": "unconfigured"}, False, 10),
            ({"enabled": True, "role": "unconfigured", "key_dir_notice": "키 폴더 없음"}, False, 0),
            (OSError(), False, 0), (b"{", False, 0), ({"enabled": False}, False, 0),
            ({"enabled": True, "role": "agent"}, True, .5), ({"enabled": True, "role": "coordinator"}, True, .5),
            ({"enabled": True, "role": "coordinator"}, False, 10),
        ):
            with self.subTest(status=type(status).__name__, delay=expected_delay), ExitStack() as stack:
                proc = Mock()
                proc.poll.return_value = None
                opener = stack.enter_context(patch.object(launcher, "build_opener")).return_value
                response = MagicMock()
                response.__enter__.return_value.status = 200
                if isinstance(status, OSError):
                    reply = status
                else:
                    reply = MagicMock()
                    reply.__enter__.return_value.read.return_value = status if isinstance(status, bytes) else json.dumps(status).encode()
                opener.open.side_effect = [response, reply]
                now = [0.]
                def tick(delay):
                    now[0] += delay
                stack.enter_context(patch.object(launcher.time, "sleep", side_effect=tick))
                stack.enter_context(patch.object(launcher.time, "monotonic", side_effect=lambda: now[0]))
                link = stack.enter_context(patch.object(deployment, "login_url", return_value=None))
                if ready_link:
                    link.side_effect = [None, node_link]
                opened = stack.enter_context(patch.object(launcher.webbrowser, "open"))
                launcher._open_when_ready(proc, 49123, self.root, 1, {})
                self.assertEqual([c.args[0] for c in opener.open.call_args_list], [root_url, root_url + "api/cluster/status"])
                self.assertEqual(now[0], expected_delay)
                if expected_delay == 0:
                    link.assert_not_called()
                opened.assert_called_once_with(targets[status["role"]] if ready_link else root_url)

    def test_membership_read_only_and_damaged_states(self):
        folder = self.root / "cluster"
        self.assertFalse(membership.in_network(self.root))
        self.assertFalse(folder.exists())
        folder.mkdir()
        path = folder / "agent.sqlite3"
        agent = AgentStore(path)
        for role, state, expected in (
            ("unconfigured", "unconfigured", False), ("agent", "pending", True), ("agent", "active", True),
            ("unconfigured", "rejected", False), ("agent", "rejected", True), ("agent", "revoked", True),
            ("agent", "trust_reset", True), ("agent", "clone_suspected", True), ("coordinator", "active", True),
        ):
            with self.subTest(role=role, state=state):
                agent.update(role=role, state=state)
                before = {p.name: (sha256(p.read_bytes()).digest(), p.stat().st_mtime_ns) for p in folder.iterdir()}
                self.assertIs(membership.in_network(self.root), expected)
                self.assertEqual(before, {p.name: (sha256(p.read_bytes()).digest(), p.stat().st_mtime_ns) for p in folder.iterdir()})
        for damaged in ({"role": "unconfigured"}, {"role": "unconfigured", "state": None}):
            with closing(sqlite3.connect(path)) as conn:
                conn.execute("UPDATE agent_state SET document=? WHERE id=1", (json.dumps(damaged),))
                conn.commit()
            self.assertTrue(membership.in_network(self.root))
        path.write_bytes(b"damaged")
        self.assertTrue(membership.in_network(self.root))
        path.unlink()
        with closing(sqlite3.connect(path)) as conn:
            conn.execute("CREATE TABLE unrelated (id INTEGER)")
        self.assertTrue(membership.in_network(self.root))
        path.unlink()
        (folder / "coordinator.sqlite3").touch()
        self.assertTrue(membership.in_network(self.root))

    def test_membership_fails_closed_with_journal_or_wal_without_shm(self):
        def snapshot(folder):
            return {p.name: (sha256(p.read_bytes()).digest(), p.stat().st_mtime_ns) for p in folder.iterdir()}

        for role, state in (("agent", "active"), ("unconfigured", "unconfigured")):
            for sidecar in ("agent.sqlite3-journal", "agent.sqlite3-wal"):
                with self.subTest(role=role, state=state, sidecar=sidecar):
                    root = self.root / role / sidecar
                    folder = root / "cluster"
                    folder.mkdir(parents=True)
                    AgentStore(folder / "agent.sqlite3").update(role=role, state=state)
                    (folder / sidecar).write_bytes(b"unfinished")
                    before = snapshot(folder)
                    self.assertEqual(set(before), {"agent.sqlite3", sidecar})
                    joined = membership.in_network(root)
                    self.assertEqual(snapshot(folder), before)
                    self.assertIs(joined, True)

    def test_membership_reads_committed_live_wal(self):
        path = self.root / "cluster" / "agent.sqlite3"
        AgentStore(path)
        with closing(sqlite3.connect(path)) as writer:
            writer.execute("PRAGMA wal_autocheckpoint=0")
            writer.execute("UPDATE agent_state SET document=? WHERE id=1",
                           (json.dumps({"role": "agent", "state": "pending"}),))
            writer.commit()
            files = set(path.parent.iterdir())
            self.assertIn(path.with_suffix(".sqlite3-wal"), files)
            self.assertTrue(membership.in_network(self.root))
            self.assertEqual(files, set(path.parent.iterdir()))

    def check_startup(self, joined, attached, rechecked=None):
        folder = self.root / "cluster"
        folder.mkdir(exist_ok=True)
        marker = folder / "coordinator.sqlite3"
        if joined:
            marker.touch()
        else:
            marker.unlink(missing_ok=True)
        module = job_object if rechecked is None else service_unit
        reason = "job_object_unavailable" if module is job_object else "service_unit_unavailable"
        store, runtime = Mock(), Mock()
        runtime.registered_ids.return_value = set()
        runtime.in_network.return_value = joined
        with ExitStack() as stack:
            stack.enter_context(patch.object(ownership, "protection", module))
            stack.enter_context(patch.object(module, "attach", return_value={"ok": attached, "reason": reason}))
            if rechecked is not None:
                stack.enter_context(patch.object(module, "recheck", return_value={"ok": rechecked, "reason": reason}))
            stack.enter_context(patch.object(ownership, "previous_workers", return_value={}))
            startup = ownership.Startup()
            startup.check_storage(self.root)
            startup.start(store, runtime)
            if startup.thread:
                startup.thread.join(5)
                self.assertFalse(startup.thread.is_alive())
            guarded = attached and rechecked is not False
            status = startup.status()
            if joined and not guarded:
                self.assertEqual(status["state"], "blocked")
                store.open_queues.assert_not_called()
                if not attached:
                    self.assertIsNone(startup.thread)
                    store.classify.assert_not_called()
            else:
                self.assertEqual(status["state"], "open")
                self.assertEqual(bool(status.get("protection_warning")), not guarded)
                store.reconcile.assert_called_once()
                store.open_queues.assert_called_once_with(cluster_ids=set())
            startup.close()

    def test_startup_membership_and_job_object_matrix(self):
        for joined in (False, True):
            for attached in (False, True):
                with self.subTest(joined=joined, attached=attached):
                    self.check_startup(joined, attached)

    def test_linux_recheck_opens_only_local_queue(self):
        for joined in (False, True):
            with self.subTest(joined=joined):
                self.check_startup(joined, True, False)

    def test_protection_refuses_enrollment_before_writes_or_sockets(self):
        store = SimpleNamespace(folder=self.root)
        with patch.object(ownership, "protection", job_object), patch.object(job_object, "attach", return_value={"ok": False}):
            store.startup = ownership.Startup()
        store.startup.check_storage(self.root)
        rt = Runtime(config.ClusterSettings(True, self.root / "keys"), store, None)
        self.addCleanup(rt.close)
        rt.start()
        before = {p: (sha256(p.read_bytes()).digest(), p.stat().st_mtime_ns) for p in self.root.rglob("*") if p.is_file()}
        with patch.object(socket, "socket", side_effect=AssertionError("등록 거부 중 소켓 열림")):
            for action in ("network", "join", "rejoin"):
                with self.subTest(action=action), self.assertRaises(ClusterError) as err:
                    rt.action(action, NETWORK if action == "network" else {})
                self.assertEqual((err.exception.status, err.exception.reason), (409, "protection_unavailable"))
        self.assertEqual(before, {p: (sha256(p.read_bytes()).digest(), p.stat().st_mtime_ns) for p in self.root.rglob("*") if p.is_file()})
        self.assertFalse(rt.in_network())

    def test_no_services_until_create_or_join_and_only_one_start(self):
        from stage2_web.runs import RunStore
        def runtime(number):
            store = RunStore(self.root / str(number) / "runtime", start=False)
            self.addCleanup(store.close)
            check = self.enterContext(patch.object(store.training.readiness, "ensure", return_value={"state": "ready"}))
            rt = Runtime(config.ClusterSettings(True, self.root / str(number) / "keys"), store, store.training)
            self.addCleanup(rt.close)
            before = set(threading.enumerate())
            with (patch.object(socket, "socket", side_effect=AssertionError("네트워크 없는 시작 중 소켓 열림")) as opened,
                  patch("stage2_web.cluster.runtime.Inventory") as inventory,
                  patch("stage2_web.cluster.runtime.TransferManager") as transfers):
                rt.start()
                rt.classify()
                rt.reconcile()
                self.assertEqual(rt.registered_ids(), set())
            opened.assert_not_called()
            inventory.assert_not_called()
            transfers.assert_not_called()
            check.assert_not_called()
            self.assertEqual(before, set(threading.enumerate()))
            for name in ("inventory", "cache", "transfers", "provider", "listener", "thread", "control_thread"):
                self.assertIsNone(getattr(rt, name), name)
            return rt

        coordinator, agent = runtime(1), runtime(2)
        first = coordinator.action("network", NETWORK)
        invite = coordinator.action("invite", {"ttl_s": 600, "memo": "검증"})
        join = dict(label="실행", endpoint=first["endpoint"], ca_fingerprint=first["ca_fingerprint"],
                    invite_code=invite["invite_code"])
        agent.action("join", join)
        for rt, action, body in ((coordinator, "network", NETWORK), (agent, "join", join)):
            with self.subTest(action=action):
                self.assertTrue(rt.in_network())
                threads = (rt.thread, rt.control_thread, rt.execution.thread)
                self.assertTrue(all(t and t.is_alive() for t in threads))
                self.assertIsNotNone(rt.inventory)
                self.assertIsNotNone(rt.cache)
                self.assertIsNotNone(rt.transfers)
                with self.assertRaises(ClusterError):
                    rt.action(action, body)
                self.assertEqual(threads, (rt.thread, rt.control_thread, rt.execution.thread))
        for name in ("cluster-heartbeat", "cluster-claims", "cluster-execution"):
            self.assertEqual(sum(t.name == name for t in threading.enumerate()), 2, name)

    def test_network_required_actions(self):
        rt = Runtime(config.ClusterSettings(True, self.root / "keys"), SimpleNamespace(folder=self.root), None)
        self.addCleanup(rt.close)
        rt.start()
        for action in ("shares", "set_shares", "inventory", "rescan", "provider", "set_provider", "cache",
                       "cache/settings", "cache/remove", "transfers", "request_transfer", "catalog", "nodes",
                       "list_jobs", "jobs", "jobs/" + "a"*32, "jobs/" + "a"*32 + "/retry"):
            with self.subTest(action=action), self.assertRaises(ClusterError) as err:
                rt.action(action, {})
            self.assertEqual((err.exception.status, err.exception.reason), (409, "network_required"))

    def test_version_notes_and_release_fallback(self):
        notes = (PROJECT / "release-notes/v1.1.1.md").read_text("utf8")
        for text in ("Linux 실행 노드 지원(베타)", "하나의 모드", "도움말 아이콘", "키보드"):
            self.assertIn(text, notes)
        install = "Windows 설치: Python 3.13으로 Install-OrbitStudio.pyz를 실행하세요. 기존 설치에서는 앱에서 업데이트할 수 있습니다."
        self.assertEqual(notes.splitlines()[-1], install)
        workflow = (PROJECT / ".github/workflows/release.yml").read_bytes()
        selection = (
            f"            notes=(--notes '{install}')\n"
            '            if [[ -f "release-notes/$TAG.md" ]]; then\n'
            '              notes=(--notes-file "release-notes/$TAG.md")\n'
            '            fi\n'
        ).encode()
        self.assertIn(selection, workflow)
        reference = workflow.replace(selection, b"").replace(b'"${notes[@]}"', f"--notes '{install}'".encode())
        # The Node 24 versions of the two actions are the only other change since then.
        for node24, node20 in ((b"actions/checkout@v5", b"actions/checkout@v4"),
                               (b"actions/setup-python@v6", b"actions/setup-python@v5")):
            self.assertEqual(1, reference.count(node24))
            reference = reference.replace(node24, node20)
        # Temp and state folders under RUNNER_TEMP for the launcher tests came later too.
        runner_temp = (
            "          # Launcher tests refuse to run unless temp and state folders sit under RUNNER_TEMP.\n"
            '          tmp="$RUNNER_TEMP/orbit-tmp"\n'
            '          state="$RUNNER_TEMP/orbit-release-state"\n'
            '          python -c "import os, sys; [os.makedirs(p, exist_ok=True) for p in sys.argv[1:]]" "$tmp" "$state"\n'
            '          export TEMP="$tmp" TMP="$tmp" ORBIT_STUDIO_STATE_DIR="$state"\n'
        ).encode()
        self.assertEqual(1, reference.count(runner_temp))
        reference = reference.replace(runner_temp, b"")
        # SHA-256 of release.yml at c9bded3 (also works in shallow checkouts).
        self.assertEqual(sha256(reference).hexdigest(), "65b5cd3fd43432070e4cb3e854c2fcc3ba019e6b9fae66231e49c5afe1b8dccb")


class HelpCopy(unittest.TestCase):
    def test_all_help_keys_are_referenced_by_screens(self):
        import re
        from checks.stage8_help_table import SOURCE, entries

        # Look only at the key operand of helpers and the keyed rows consumed by their loops.
        # Identical strings elsewhere can be element names, request paths or button types.
        quoted = r'"([a-z][a-z-]*)"'
        used = set()
        for path in SOURCE.parent.glob("cluster-*.js"):
            if path == SOURCE:
                continue
            source = path.read_text(encoding="utf-8")
            factories = r"(?:info|action|control|section|button)\(\s*(?:v,\s*)?"
            fields = r"(?:line|field|submit)\(\s*\w+,\s*"
            operands = rf"\b(?:{factories}|{fields})"
            used.update(re.findall(operands + quoted + r"\s*,", source))
            alternatives = re.findall(operands + r'[^"(),\n]+\?\s*' + quoted + r"\s*:\s*" + quoted, source)
            for first, second in alternatives:
                used.update((first, second))
            for line in source.splitlines():
                if ".mark(" in line:
                    # The key is the final argument of mark(), after the constructed DOM node.
                    for key in re.findall(r"\.mark\([^;\n]*?,\s*" + quoted + r"\s*\)", line):
                        used.add(key)
                    conditional = re.search(r'\.mark\(\w+,\s*[^"(),]+\?\s*' + quoted + r"\s*:\s*" + quoted, line)
                    if conditional:
                        used.update(conditional.groups())

            rows = (r"(?:\bdetails\(\[|\btable\(\[\[|const columns = \[|const parts = \{|"
                    r"function (?:certificates|nodeRows)\(record\)\s*\{\s*return \[)(.*?)(?:;|\},\s*current\))")
            for block in re.findall(rows, source, re.S):
                # table([[... consumes the opening bracket of its first column.
                used.update(re.findall(r"(?:^|\[)\s*" + quoted + r"\s*,", block))
            choices = r"for \(const \[(?:key, help, label, choices|decision,key,label)\] of \[(.*?)\]\)"
            for block in re.findall(choices, source, re.S):
                used.update(re.findall(r'\[\s*"[^"]+",\s*' + quoted, block))
            permissions = re.search(r"const permissionNames = \{([^}]+)\}", source)
            if permissions:
                used.update(re.findall(quoted + r"\s*:", permissions.group(1)))
        # The comparison and dataset panels put help keys on the controls themselves.
        for filename in ("comparison-window.js", "disturbances.js"):
            source = (SOURCE.parent / filename).read_text(encoding="utf-8")
            used.update(re.findall(r"\bdata-help-key=" + quoted, source))
            # A factory inserts the first argument into the control's data-help-key.
            # Derive its prefix from that attribute, then check its rendered calls.
            template = (r'const (\w+) = \((\w+),[^\n]*?=>[^\n]*?'
                        r'data-help-key="([a-z-]*)\$\{\2\}"')
            for factory, _, prefix in re.findall(template, source):
                calls = r"\$\{" + re.escape(factory) + r"\(\s*" + quoted + r"\s*,"
                used.update(prefix + key for key in re.findall(calls, source))
        copy = entries()
        self.assertTrue(copy)
        self.assertEqual(sorted(copy.keys() - used), [], "화면에서 사용하지 않는 도움말 키")
        self.assertEqual(sorted(used - copy.keys()), [], "화면에서 참조한 미등록 도움말 키")
        for key, entry in copy.items():
            with self.subTest(key=key):
                self.assertEqual(set(entry), {"screen", "item", "text"})
                self.assertTrue(all(isinstance(s, str) and s.strip() for s in entry.values()))
                self.assertNotRegex(entry["text"], r"[a-z]+_[a-z_]+|https?://|#cluster/login/")


class EnrollmentRecovery(ScratchTest):
    def test_first_create_retries_committed_listener(self):
        from checks.test_stage1_cluster_e2e import wait_for
        from stage2_web.cluster.coordinator import Coordinator
        from stage2_web.cluster import ledger

        rt = Runtime(config.ClusterSettings(True, self.root / "keys", .2), SimpleNamespace(folder=self.root), None)
        self.addCleanup(rt.close)
        rt.start()
        read_identity = Coordinator.self_identity
        attempts = []

        def interrupted(coordinator):
            attempts.append(coordinator.network()["network_id"])
            if len(attempts) == 1:
                raise OSError("interrupted")
            return read_identity(coordinator)

        with patch.object(Coordinator, "self_identity", interrupted):
            with self.assertRaises(OSError):
                rt.action("network", NETWORK)
            wait_for("첫 생성 뒤 같은 조정자 리스너 복구", lambda: rt.listener is not None)
        self.assertEqual(attempts, [rt.status()["network_id"]] * 2)
        events = [json.loads(row["entry_json"])["kind"] for row in ledger.read_ledger(rt.coordinator.path)]
        self.assertEqual(events.count("network_created"), 1)
        self.assertEqual(events.count("certificate_issued"), 2)
        self.assertTrue(rt.thread.is_alive())

    def test_partial_service_start_closes_then_retries(self):
        from checks.test_stage1_cluster_e2e import wait_for
        from stage2_web.cluster.provider import Provider
        from stage2_web.cluster.transfer import TransferManager
        from stage2_web.runs import RunStore

        store = RunStore(self.root / "runtime", start=False)
        self.addCleanup(store.close)
        self.enterContext(patch.object(store.training.readiness, "ensure", return_value={"state": "ready"}))
        rt = Runtime(config.ClusterSettings(True, self.root / "keys", .2), store, store.training)
        self.addCleanup(rt.close)
        rt.start()
        providers, transfers = [], []
        tick, start = Provider.tick, TransferManager.start

        def start_transfers(manager):
            transfers.append(manager)
            start(manager)

        def interrupted(provider):
            if provider not in providers:
                providers.append(provider)
            if len(providers) == 1:
                raise OSError("interrupted")
            tick(provider)

        with patch.object(TransferManager, "start", start_transfers), patch.object(Provider, "tick", interrupted):
            rt.action("network", NETWORK)
            wait_for("첫 생성 뒤 일부 시작한 서비스 정리와 재시작", lambda: rt.control_thread is not None)
        self.assertEqual((len(providers), len(transfers)), (2, 2))
        self.assertTrue(providers[0].closed)
        self.assertTrue(transfers[0].closed)
        self.assertFalse(any(t.is_alive() for t in providers[0].inventory.threads + transfers[0].workers))
        self.assertIs(store.asset_resolver, rt.cache)
        self.assertIs(rt.transfers, transfers[1])
        self.assertIs(rt.provider, providers[1])
        self.assertTrue(rt.execution.thread.is_alive())

    def test_public_status_for_damaged_member_omits_stored_values(self):
        from stage2_web.cluster.web import LocalCluster

        path = self.root / "cluster" / "agent.sqlite3"
        AgentStore(path)
        with closing(sqlite3.connect(path)) as conn:
            conn.execute("UPDATE agent_state SET document=?", (json.dumps(["private stored text"]),))
            conn.commit()
        local = LocalCluster(config.ClusterSettings(True, self.root / "keys"),
                             SimpleNamespace(folder=self.root, training=None), 0)
        self.addCleanup(local.close)
        status = local.status(False)
        self.assertTrue(status["network"])
        self.assertEqual(status["reason"], "cluster_state_incomplete")
        self.assertNotIn("private stored text", str(status))
        self.assertNotIn(str(self.root), str(status))
        self.assertNotIn("endpoint", status)
        with closing(sqlite3.connect(path)) as conn:
            conn.execute("UPDATE agent_state SET document=?", (json.dumps(
                {"role": "private stored role", "state": "unknown", "reason": "private stored diagnostic"}
            ),))
            conn.commit()
        status = local.status(False)
        self.assertTrue(status["network"])
        self.assertEqual(status["role"], "unconfigured")
        self.assertNotIn("private stored", str(status))

    def test_storage_lock_rechecks_source_without_keys(self):
        with patch.object(ownership.protection, "attach", return_value={"ok": True}):
            startup = ownership.Startup()
        startup.check_storage(self.root, keys_available=False)
        folder = self.root / "cluster"
        folder.mkdir()
        (folder / "coordinator.sqlite3").touch()
        with self.assertRaisesRegex(ValueError, "소스 실행에는 ORBIT_STUDIO_CLUSTER_KEY_DIR"):
            startup.check_storage(self.root, keys_available=False)
