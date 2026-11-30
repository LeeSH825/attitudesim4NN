"""Check Linux transient unit arguments and cleanup with an injected user manager."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from checks import stage7_test_units as units


class TestUnitRunner(unittest.TestCase):
    def test_server_crash_signals_only_the_owned_main_process(self):
        owner = units.TestUnits()
        owner.current = "orbit-studio-test-a.service"
        with patch.object(owner, "owns", return_value=True) as owns, patch.object(units, "systemctl") as ctl:
            owner.kill()
        owns.assert_called_once_with(owner.current)
        ctl.assert_called_once_with("kill", "--kill-whom=main", "--signal=SIGKILL", owner.current)
        ctl.return_value.check_returncode.assert_called_once()

    def test_forced_cleanup_fails_after_collecting_a_leftover(self):
        owner = units.TestUnits()
        name = "orbit-studio-test-a.service"
        owner.descriptions[name] = "test"
        ctl = Mock(side_effect=[SimpleNamespace(returncode=1), SimpleNamespace(returncode=0)])
        with patch.object(owner, "remaining", side_effect=[{name}, set()]), patch.object(
                owner, "owns", return_value=True), patch.object(units, "systemctl", ctl), patch.object(
                units.time, "monotonic", side_effect=[0, 6, 7]):
            with self.assertRaisesRegex(AssertionError, "정리 단계에서 종료"):
                owner.cleanup(after_force=True)
        self.assertEqual([c.args for c in ctl.call_args_list],
                         [("stop", name), ("kill", "--kill-whom=all", "--signal=SIGKILL", name)])
        self.assertFalse(owner.descriptions)

    def test_forced_cleanup_waits_for_collection_without_signaling(self):
        owner = units.TestUnits()
        owner.descriptions["mine"] = "test"
        with patch.object(owner, "remaining", side_effect=[{"mine"}, set(), set()]), patch.object(
                units.time, "sleep"), patch.object(units, "systemctl") as ctl:
            owner.cleanup(after_force=True)
        ctl.assert_not_called()

    def test_only_the_nodes_explicit_optional_settings_are_forwarded(self):
        values = units.runner_settings({"ORBIT_TEST_NODE_ROOT": "test-node"},
                                       {"BSK_SUPPORT_DATA_CACHE": "test-cache",
                                        "ORBIT_STUDIO_CLUSTER_CACHE_DIR": "operator-cache",
                                        "ORBIT_STAGE6_HEARTBEATS": "unrelated-file"})
        self.assertEqual(values, {"ORBIT_TEST_NODE_ROOT": "test-node", "BSK_SUPPORT_DATA_CACHE": "test-cache"})

    @patch.object(units, "require_user_manager")
    def test_only_test_environment_names_and_hosted_python_library(self, manager):
        owner = units.TestUnits()
        command = ["python", "-B", "-m", "stage2_web.server", "--port", "0"]
        env = {"PYTHONPATH": "test-imports", "ORBIT_STUDIO_STATE_DIR": "test-state",
               "UNRELATED": "unrelated-value", "LD_LIBRARY_PATH": "unrelated-library"}
        for hosted in (False, True):
            with self.subTest(hosted=hosted):
                if hosted:
                    env.update(GITHUB_ACTIONS="true", RUNNER_ENVIRONMENT="github-hosted")
                args = owner.command(command, Path("project"), env)
                self.assertEqual(args[args.index("--") + 1:], command)
                self.assertRegex(owner.current, r"^orbit-studio-test-[0-9a-f]{32}\.service$")
                self.assertIn("--description=" + owner.descriptions[owner.current], args)
                exports = [args[i+1] for i, arg in enumerate(args) if arg == "-E"]
                expected = ["ORBIT_STUDIO_STATE_DIR", "PYTHONPATH"]
                if hosted:
                    expected += ["GITHUB_ACTIONS", "RUNNER_ENVIRONMENT",
                                 "LD_LIBRARY_PATH=" + str(Path(sys.base_prefix) / "lib")]
                self.assertCountEqual(exports, expected)
                self.assertFalse(set(env.values()).intersection(args))
        self.assertEqual(manager.call_count, 2)

    def test_cleanup_only_stops_registered_units_and_checks_collection(self):
        owner = units.TestUnits()
        mine = "orbit-studio-test-0.service"
        other = "orbit-studio-test-f.service"
        owner.descriptions[mine] = "independent launch marker"
        live = {mine, other}
        stopped = []

        def manager(*args):
            if args[0] == "list-units":
                return SimpleNamespace(returncode=0, stdout="".join(name + " loaded\n" for name in live))
            if args[0] == "show":
                self.assertEqual(args[1], mine)
                return SimpleNamespace(returncode=0, stdout=owner.descriptions[mine] + "\n")
            self.assertEqual(args, ("stop", mine))
            stopped.append(args[1])
            live.remove(args[1])
            return SimpleNamespace(returncode=0)

        with patch.object(units, "systemctl", side_effect=manager):
            owner.cleanup()
        self.assertEqual(stopped, [mine])
        self.assertEqual(live, {other})
        self.assertFalse(owner.descriptions)

    @patch.object(units, "require_user_manager")
    def test_failed_launch_cannot_signal_an_existing_unit_with_the_same_name(self, manager):
        owner = units.TestUnits()
        owner.command(["python"], Path("test"), {})
        name = owner.current

        def existing(*args):
            if args[0] == "list-units":
                return SimpleNamespace(returncode=0, stdout=name + " loaded\n")
            self.assertEqual(args[:2], ("show", name))
            if "MainPID" in args[2]:
                return SimpleNamespace(returncode=0, stdout="Description=original service\nMainPID=100\n")
            return SimpleNamespace(returncode=0, stdout="original service\n")

        with patch.object(units, "systemctl", side_effect=existing):
            with self.assertRaises(AssertionError):
                owner.main_pid()
            owner.kill()
            owner.cleanup()
        manager.assert_called_once_with()

    def test_cleanup_fails_when_its_service_survives_stop(self):
        owner = units.TestUnits()
        name = "orbit-studio-test-a.service"
        owner.descriptions[name] = "this service"

        def manager(*args):
            output = {"list-units": name + " loaded", "show": "this service", "stop": ""}[args[0]]
            return SimpleNamespace(returncode=0, stdout=output)

        with patch.object(units, "systemctl", side_effect=manager), patch.object(
                units.time, "monotonic", side_effect=[0, 6]):
            with self.assertRaisesRegex(AssertionError, "정리 후에도"):
                owner.cleanup()
