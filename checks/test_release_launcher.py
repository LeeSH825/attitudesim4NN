"""Exercise installation, activation and restart using small GitHub Release fixtures."""

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

from orbit_update import launcher
from checks.stage0_runtime import safe_state


BASELINE = "v1.0.0"
UPGRADE = "v1.1.0"
REPO = "example/orbit-studio"


def zipped(files):
    result = io.BytesIO()
    with ZipFile(result, "w") as out:
        for name, value in files.items():
            out.writestr(name, value)
    return result.getvalue()


def code_asset(tag):
    # The child records its real cwd and state directory, using the launcher's actual process entry point.
    main = """
import os
from pathlib import Path
state = Path(os.environ['ORBIT_STUDIO_STATE_DIR'])
with (state / 'launches.txt').open('a', encoding='utf-8') as log:
    log.write(Path.cwd().parent.name + '\\n')
"""
    files = {
        "requirements.txt": "# test environment",
        "stage2_web/__init__.py": "",
        "stage2_web/__main__.py": main,
        "stage2_web/cluster/preflight.py": "from stage2_web.configuration import options\noptions()\n",
        "stage2_web/server.py": "def main(): pass\n",
        "stage2_web/configuration.py": "def options(): return {}\n",
        "release.json": json.dumps({"tag": tag, "repository": REPO, "models_tag": BASELINE,
                                    "models_asset": "my_filter-models.zip"}),
    }
    return zipped({"my_filter/" + key: value for key, value in files.items()})


class ReleaseLauncherTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "Orbit Studio"
        self.current = self.root / "current.json"
        self.pending = self.root / "update-request.json"
        self.state = self.root / "state"
        models = zipped({"runs/baseline/best.pt": b"baseline model"})
        fixtures = {BASELINE: [(11, "my_filter-release.zip", code_asset(BASELINE)),
                               (12, "my_filter-models.zip", models)],
                    UPGRADE: [(13, "my_filter-release.zip", code_asset(UPGRADE))]}
        self.assets = {str(id_): raw for items in fixtures.values() for id_, name, raw in items}
        self.releases = {}
        for tag, items in fixtures.items():
            rows = [{"id": id_, "name": name, "state": "uploaded", "size": len(raw),
                     "digest": "sha256:" + hashlib.sha256(raw).hexdigest()} for id_, name, raw in items]
            self.releases[tag] = {"tag_name": tag, "draft": False, "prerelease": False, "assets": rows}
        api = patch.object(launcher.client, "_api", side_effect=self._serve)
        self.api = api.start()
        self.addCleanup(api.stop)
        python = patch.object(launcher, "_environment", return_value=Path(sys.executable))
        self.environment = python.start()
        self.addCleanup(python.stop)

    def _serve(self, path, *, binary=False):
        self.assertTrue(path.startswith(f"/repos/{REPO}/releases/"))
        key = path.rsplit("/", 1)[1]
        if binary:
            return io.BytesIO(self.assets[key])
        # A pinned upgrade must still install the requested version if latest changes.
        self.assertNotEqual(key, "latest")
        return io.BytesIO(json.dumps(self.releases[key]).encode())

    def launch(self):
        with patch.object(sys, "argv", ["start.py", "--no-browser", "--port", "0"]):
            self.assertEqual(launcher.main(self.root), 0)

    def install(self):
        launcher.install(self.root, REPO, BASELINE)

    def request_upgrade(self):
        self.pending.write_text(json.dumps({"tag": UPGRADE}), encoding="utf-8")

    def test_first_install_then_offline_start_and_installer_reentry(self):
        self.install()
        self.assertEqual(json.loads(self.current.read_bytes()), {"tag": BASELINE})
        self.assertTrue((self.root / "Start.cmd").is_file())
        self.assertTrue((self.root / "start.py").is_file())
        self.api.reset_mock()
        self.api.side_effect = AssertionError("An installed app tried to download on ordinary start")
        self.launch()
        self.launch()
        self.install()
        self.api.assert_not_called()
        self.assertEqual((self.state / "launches.txt").read_text().splitlines(), [BASELINE, BASELINE])

    def test_pinned_upgrade_preserves_state_and_next_start(self):
        self.install()
        keep = {"runs/trained.pt": b"custom weights", "data/sensor_600s/user-input": b"local samples",
                "config/spacecraft.json": b'{"local":true}', "runtime/history.db": b"history"}
        for name, contents in keep.items():
            path = self.state / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents)
        self.api.reset_mock()
        self.request_upgrade()
        self.launch()
        self.assertEqual(json.loads(self.current.read_bytes()), {"tag": UPGRADE, "previous": BASELINE})
        self.assertFalse(self.pending.exists())
        self.assertEqual([call.args[0].split("/releases/")[1] for call in self.api.call_args_list],
                         ["tags/" + UPGRADE, "assets/13"])
        self.api.reset_mock()
        launcher.install(self.root, REPO, BASELINE)
        self.launch()
        self.api.assert_not_called()
        self.assertEqual((self.state / "launches.txt").read_text().splitlines(), [UPGRADE, UPGRADE])
        for name, contents in keep.items():
            self.assertEqual((self.state / name).read_bytes(), contents)
        self.assertEqual((self.state / "runs/baseline/best.pt").read_bytes(), b"baseline model")
        self.assertTrue((self.root / "versions" / BASELINE / "my_filter/release.json").is_file())

    def test_restart_reapplies_pending_and_opens_authenticated_tab(self):
        safe_state(self.root)
        self.install()
        app = self.root / "versions" / BASELINE / "my_filter"
        fake = """
import os, secrets, sys, time
from pathlib import Path
state = Path(os.environ["ORBIT_STUDIO_STATE_DIR"])
first = state / "first-start"
if not first.exists():
    first.touch()
    sys.exit(75)
keys = Path(os.environ["ORBIT_STUDIO_CLUSTER_KEY_DIR"])
keys.mkdir()
link = "http://127.0.0.1:49124/#cluster/login/" + secrets.token_urlsafe(32)
(keys / "operator-login.txt").write_text(link, encoding="ascii")
deadline = time.monotonic() + 15
while not (state / "opened").exists() and time.monotonic() < deadline:
    time.sleep(0.02)
sys.exit(0 if (state / "opened").exists() else 1)
"""
        (app / "stage2_web/__main__.py").write_text(fake, encoding="utf-8")
        keys = safe_state(self.state / "fixture-keys")
        target = keys / "operator-login.txt"
        opener = MagicMock()
        def reply(*args, **kwargs):
            if not target.is_file():
                raise OSError("waiting")
            result = MagicMock()
            result.__enter__.return_value.status = 200
            return result
        opener.open.side_effect = reply
        accepted = []
        def open_tab(url):
            accepted.append(target.is_file() and url == target.read_text(encoding="ascii"))
            (self.state / "opened").touch()
        with patch.dict(os.environ, ORBIT_STUDIO_CLUSTER_KEY_DIR=str(keys), ORBIT_STUDIO_CLUSTER_MODE="on"), \
                patch.object(launcher.deployment, "network_status", return_value={"enabled": True, "role": "agent"}), \
                patch.object(launcher, "build_opener", return_value=opener), \
                patch.object(launcher, "_apply_pending", wraps=launcher._apply_pending) as apply, \
                patch.object(launcher.webbrowser, "open", side_effect=open_tab), \
                patch.object(sys, "argv", ["start.py", "--port", "49124"]):
            self.assertEqual(launcher.main(self.root), 0)
        self.assertEqual(apply.call_count, 2)
        self.assertEqual(accepted, [True])

    def test_failed_dependency_install_keeps_working_version_and_retries(self):
        self.install()
        self.request_upgrade()
        previous = self.current.read_bytes()

        def fail_new(root, app):
            if app.parent.name == UPGRADE:
                raise subprocess.CalledProcessError(1, ["pip", "install"])
            return Path(sys.executable)

        self.environment.side_effect = fail_new
        self.launch()
        self.assertEqual(self.current.read_bytes(), previous)
        self.assertTrue(self.pending.is_file())
        self.environment.side_effect = None
        self.launch()
        self.assertEqual(json.loads(self.current.read_bytes())["tag"], UPGRADE)
        self.assertEqual((self.state / "launches.txt").read_text().splitlines(), [BASELINE, UPGRADE])

    def test_install_retries_after_failed_preflight(self):
        self.environment.side_effect = subprocess.CalledProcessError(1, ["pip", "check"])
        with self.assertRaises(subprocess.CalledProcessError):
            self.install()
        self.assertFalse(self.current.exists())
        self.assertFalse((self.state / "runs").exists())
        self.environment.side_effect = None
        self.install()
        self.assertEqual(json.loads(self.current.read_bytes())["tag"], BASELINE)
        self.assertEqual(sum(call.args[0].endswith("/assets/11") for call in self.api.call_args_list), 1)
        self.assertEqual((self.state / "runs/baseline/best.pt").read_bytes(), b"baseline model")

    def test_install_resumes_if_interrupted_after_models_were_published(self):
        save = launcher._save_json

        def interrupt(path, data):
            if path.name == "models-installed.json":
                raise OSError("simulated interruption")
            return save(path, data)

        with patch.object(launcher, "_save_json", side_effect=interrupt), self.assertRaises(OSError):
            self.install()
        self.assertFalse(self.current.exists())
        self.assertTrue((self.state / "runs/baseline/best.pt").is_file())
        self.install()
        self.assertTrue(self.current.is_file())
        self.assertEqual(sum(call.args[0].endswith("/assets/12") for call in self.api.call_args_list), 1)


class EnvironmentCacheTests(unittest.TestCase):
    def test_pip_only_runs_when_dependencies_change(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            app = root / "app"
            app.mkdir()
            requirements = app / "requirements.txt"
            requirements.write_text("numpy==2.3.1")
            relative = "Scripts/python.exe" if os.name == "nt" else "bin/python"

            def create(folder):
                python = folder / relative
                python.parent.mkdir(parents=True)
                python.touch()

            with patch.object(launcher.venv, "EnvBuilder") as builder, patch.object(launcher.subprocess, "run") as run:
                builder.return_value.create.side_effect = create
                first = launcher._environment(root, app)
                self.assertEqual(launcher._environment(root, app), first)
                self.assertEqual(run.call_count, 2)
                requirements.write_text("numpy==2.3.2")
                self.assertNotEqual(launcher._environment(root, app), first)
                self.assertEqual(run.call_count, 4)
                for call in run.call_args_list:
                    self.assertIsNone(call.kwargs.get("stdout"))
                    self.assertIsNone(call.kwargs.get("stderr"))
                    self.assertFalse(call.kwargs.get("capture_output"))


if __name__ == "__main__":
    unittest.main()
