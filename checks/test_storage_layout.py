"""Storage layout, validation and read-only planning on isolated local folders."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event, current_thread
from time import monotonic
import unittest
from unittest.mock import patch

from checks.stage0_runtime import PROJECT, safe_state
from srcs.configs.paths import storage_layout
from stage2_web.storage import StorageSettings


class LayoutTest(unittest.TestCase):
    def setUp(self):
        safe_state(os.environ["ORBIT_STUDIO_STATE_DIR"])
        tmp = tempfile.TemporaryDirectory(dir=os.environ["TEMP"])
        self.addCleanup(tmp.cleanup)
        self.base = safe_state(tmp.name)
        self.state = self.base / "state"
        self.rt = self.state / "runtime"
        self.rt.mkdir(parents=True)
        self.manager = StorageSettings(self.rt, self.state)
        self.addCleanup(self.manager.close)

    def test_experiment_identity_matches_current_files(self):
        from hashlib import sha256
        from stage2_web import experiment_identity

        for name, (current, _) in experiment_identity._PATH_ONLY_CHANGES.items():
            with self.subTest(file=name):
                path = Path(experiment_identity.__file__).with_name(name)
                self.assertEqual(sha256(path.read_bytes()).hexdigest(), current,
                                 f"{name}의 경로 처리만 바꿨다면 표의 SHA-256을 새 값으로 고치세요. "
                                 "계산이 바뀌었다면 항목을 지우세요. 진행 중인 실험은 새 실험으로 평가해야 합니다.")

    def assert_start_failure(self, *messages, deny=None):
        args = ["-m", "stage2_web"]
        if deny:
            # Root can bypass POSIX mode bits. Reject the same file open in that case.
            args = ["-c", """
import os, runpy, sys
from pathlib import Path
target = Path(sys.argv.pop(1))
def denied(event, args):
    if event == "open" and args[2] & os.O_CREAT and Path(args[0]).parent == target:
        raise PermissionError
sys.addaudithook(denied)
runpy.run_module("stage2_web", run_name="__main__")
""", str(deny)]
        env = dict(os.environ, ORBIT_STUDIO_STATE_DIR=str(safe_state(self.state)), ORBIT_STUDIO_CLUSTER_MODE="off",
                   PYTHONUTF8="1")
        result = subprocess.run([sys.executable, "-B", *args, "--port", "0"], cwd=PROJECT, env=env,
                                capture_output=True, encoding="utf-8", timeout=60)
        self.assertEqual(result.returncode, 1)
        self.assertNotIn("Traceback", result.stderr)
        self.assertIn(len(result.stderr.strip().splitlines()), (1, 2))
        for expected in messages:
            self.assertIn(str(expected), result.stderr)
        for managed in (self.rt / "jobs", self.rt / "stage9", self.state / "runs", self.rt / "experiments.sqlite3"):
            self.assertFalse(managed.exists(), managed)

    def test_start_reports_missing_active_location(self):
        config = self.state / "settings" / "storage.json"
        config.parent.mkdir()
        for kind, label in (("generation", "생성 자료"), ("training", "학습 자료"), ("analysis", "필터 분석 자료")):
            with self.subTest(kind=kind):
                active = dict.fromkeys(("generation", "training", "analysis"))
                active[kind] = str(self.base / "unplugged")
                config.write_text(json.dumps(dict(format=1, active=active)), encoding="utf-8")
                self.assert_start_failure(label, active[kind], config, kind + " 값을 null", "보이지 않게")

    def test_start_reports_unwritable_active_location(self):
        config = self.state / "settings" / "storage.json"
        config.parent.mkdir()
        target = self.base / "read-only"
        target.mkdir()
        active = dict(generation=None, training=str(target), analysis=None)
        config.write_text(json.dumps(dict(format=1, active=active)), encoding="utf-8")
        deny = None
        if os.name == "nt":
            subprocess.run(["icacls", str(target), "/deny", "*S-1-1-0:(WD)"], check=True, capture_output=True)
            self.addCleanup(subprocess.run, ["icacls", str(target), "/remove:d", "*S-1-1-0"],
                            check=True, capture_output=True)
        else:
            target.chmod(0o555)
            self.addCleanup(target.chmod, 0o755)
            if os.access(target, os.W_OK):
                deny = target
        self.assert_start_failure("학습 자료", target, "쓰기 권한", deny=deny)

    def test_start_reports_invalid_settings(self):
        config = self.state / "settings" / "storage.json"
        config.parent.mkdir()
        for content in (b"{bad", b'{"format":1,"active":[]}', b"\xff"):
            with self.subTest(content=content):
                config.write_bytes(content)
                self.assert_start_failure("설정", config)
        config.unlink()
        config.mkdir()
        self.assert_start_failure("읽을 수 없습니다", config)

    def test_start_reports_invalid_move_journal(self):
        path = self.rt / "storage-move.json"
        for content in ("{bad", "null", '{"id":1}', json.dumps(dict(
                id="a" * 32, phase="copying", items=[], dirs={}, created=[]))):
            with self.subTest(content=content):
                path.write_text(content, encoding="utf-8")
                self.assert_start_failure("이동 기록", path)
                self.assertEqual(path.read_text(encoding="utf-8"), content)
        path.unlink()
        path.mkdir()
        self.assert_start_failure("읽을 수 없습니다", path)

    def test_source_and_installed_default_strings(self):
        script = """import json
from srcs.configs.paths import storage_layout
s=storage_layout()
print(json.dumps([str(x) for x in (s.jobs,s.uploads,s.batches,s.collections,s.training_jobs,s.runs,
                                   s.experiments,s.cache('dataset'),s.cache('training_result'))]))
"""
        for state in (None, self.state):
            env = dict(os.environ)
            env.pop("ORBIT_STUDIO_CLUSTER_CACHE_DIR", None)
            if state:
                env["ORBIT_STUDIO_STATE_DIR"] = str(state)
            else:
                env.pop("ORBIT_STUDIO_STATE_DIR", None)
            rt = state / "runtime" if state else PROJECT / "stage2_web" / "runtime"
            actual = subprocess.check_output([sys.executable, "-B", "-c", script], env=env, cwd=PROJECT)
            self.assertEqual(json.loads(actual), [str(v) for v in (
                rt / "jobs", rt / "uploads", rt / "batches", rt / "collections", rt / "stage9",
                (state or PROJECT) / "runs", rt / "experiments.sqlite3", rt / "cluster/cache", rt / "cluster/cache")])

    def test_training_index_bytes_and_moved_relative_paths(self):
        from contextlib import nullcontext
        from io import StringIO
        from types import SimpleNamespace
        from stage2_web.training_index import write_training_index

        manifest = {"records": [{"id": 0, "truth_sha256": "t", "field_sha256": "f",
                                 "profiles": {"p": {"sha256": "s"}}}], "seed": 41}
        collection = {"id": "collection", "groups": [{"id": "group", "dataset_ids": ["dataset"]}],
                      "members": [{"id": "dataset", "split": "TRAIN", "epoch_utc": "epoch",
                                   "windows": [{"id": 0, "start_s": 0, "end_s": 80}],
                                   "sensor_profiles": {"gyro": ["p"], "mag": ["p"]}}]}
        header = ("collection_id,split,group_id,dataset_id,window_id,epoch_utc,start_s,end_s,sensor_seed,path_root,"
                  "truth_npz,field_npz,gyro_npz_by_profile,mag_npz_by_profile,truth_sha256,field_sha256,"
                  "sensor_sha256_by_profile\r\n")
        for custom, source, label, prefix in [
                (None, "workbench", "runtime", "jobs/dataset/data/stage3"),
                (self.base / "G", "workbench", "generation", "jobs/dataset/data/stage3"),
                (self.base / "G", "cluster_cache", "generation", "transfer-cache/objects/asset"),
                (self.base / "G", "project", "state", "data/sensor_600s"),
                (self.base / "G", "cluster_cache", "state", "../override/objects/asset")]:
            with self.subTest(source=source, label=label):
                override = prefix.startswith("../")
                env = {"ORBIT_STUDIO_CLUSTER_CACHE_DIR": str(self.base / "override")} if override else {}
                with patch.dict(os.environ, env):
                    layout = storage_layout(self.rt, {"generation": custom}, self.state)
                base = {"runtime": self.rt, "generation": custom, "state": self.state}[label]
                dataset = (base / prefix).resolve()
                window = dataset / "windows/0000"
                window.mkdir(parents=True, exist_ok=True)
                for name in ("truth.npz", "field_reference.npz", "p.npz"):
                    (window / name).touch()
                store = SimpleNamespace(layout=layout)
                stream = StringIO(newline="")
                with patch("stage2_web.training_index.open_dataset",
                           return_value=nullcontext((dataset, manifest, {"source": source}))), \
                        patch("stage2_web.training_index.verify_member"):
                    write_training_index(stream, store, collection)
                stem = prefix + "/windows/0000/"
                channel = '"{""p"": ""' + stem + 'p.npz""}"'
                expected = (header + f"collection,TRAIN,group,dataset,0,epoch,0,80,41,{label},"
                            + stem + "truth.npz," + stem + "field_reference.npz," + channel + "," + channel
                            + ',t,f,"{""p"": ""s""}"\r\n')
                self.assertEqual(stream.getvalue().encode("utf-8-sig"), expected.encode("utf-8-sig"))

    def test_custom_shared_and_override(self):
        g, t = self.base / "G", self.base / "T"
        l = storage_layout(self.rt, dict(generation=str(g), training=str(t), analysis=str(g)), self.state)
        self.assertEqual((l.jobs, l.batches, l.collections, l.uploads), (g/"jobs", g/"batches", g/"collections", g/"uploads"))
        self.assertEqual((l.training_jobs, l.runs, l.experiments), (t/"stage9", t/"runs", g/"experiments.sqlite3"))
        self.assertEqual(l.cache("training_result"), t/"transfer-cache")
        for kind in ("dataset", "collection", "trajectory", "generation_result"):
            self.assertEqual(l.cache(kind), g/"transfer-cache")
        with patch.dict(os.environ, ORBIT_STUDIO_CLUSTER_CACHE_DIR=str(self.base/"cache")):
            l = storage_layout(self.rt, dict(generation=str(g), training=str(t)), self.state)
            self.assertEqual(l.cache("dataset"), self.base/"cache")
            self.assertEqual(l.cache("training_result"), self.base/"cache")
        self.assertEqual(len(self.manager.plan(dict.fromkeys(("generation","training","analysis"),str(g)))["items"]), 3)

    def test_defaults_normalized_and_plan_does_not_leave_files(self):
        self.manager.save(dict(generation=str(self.rt) + os.sep, training=str(self.state), analysis=str(self.rt)))
        doc = json.loads((self.state/"settings/storage.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["active"], dict.fromkeys(("generation","training","analysis")))
        self.assertFalse(doc.get("pending"))
        before = set(self.base.rglob("*"))
        target = self.base/"new"/"gen"
        item, = self.manager.plan(dict(generation=str(target)))["items"]
        self.assertTrue(item["create"])
        self.assertTrue(item["same_drive"])
        self.assertEqual(set(self.base.rglob("*")), before)
        target.mkdir(parents=True)
        before = set(self.base.rglob("*"))
        self.assertFalse(self.manager.plan(dict(generation=str(target)))["items"][0]["create"])
        self.assertEqual(set(self.base.rglob("*")), before)
        if os.name == "nt":
            self.manager.save(dict(generation=str(target).upper() + "\\"))
            self.assertEqual(self.manager.doc["pending"]["generation"], str(target.resolve()))

    def test_reject_conflicts_and_unwritable(self):
        install = self.base/"install"
        blocked = [r"\\server\share\orbit", "relative", str(self.rt/"cluster/other"), str(self.state/"settings"),
                   str(self.state/"config"), str(self.state/"cluster-keys"), str(self.state/"data/other"), str(self.base),
                   str(PROJECT/"srcs/configs")]
        for value in blocked:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.manager.plan(dict(generation=value))
        with patch.dict(os.environ, ORBIT_STUDIO_INSTALL_ROOT=str(install),
                        ORBIT_STUDIO_CLUSTER_CACHE_DIR=str(self.base/"cache"),
                        ORBIT_STUDIO_CLUSTER_KEY_DIR=str(self.base/"keys")):
            for folder in (install/"preflight-new", install/"versions/v1", install/"envs", self.base/"cache",
                           self.base/"keys"/"child"):
                with self.subTest(folder=folder), self.assertRaises(ValueError):
                    self.manager.plan(dict(analysis=str(folder)))
        root = self.base/"g"
        with self.assertRaises(ValueError):
            self.manager.plan(dict(generation=str(root), training=str(root/"jobs/inside")))
        (root/"jobs").mkdir(parents=True)
        with self.assertRaises(ValueError):
            self.manager.plan(dict(generation=str(root)))
        with patch("stage2_web.storage.os.open", side_effect=PermissionError):
            with self.assertRaisesRegex(ValueError, "쓸 수 없습니다"):
                self.manager.save(dict(training=str(self.base/"new/t")))
        self.assertFalse((self.base/"new").exists())
        self.assertFalse((self.state/"settings").exists())

    def _refuse_link(self, link):
        with self.assertRaises(ValueError):
            self.manager.plan(dict(analysis=str(link/"sub")))

    @unittest.skipUnless(os.name == "nt", "Windows 정션 및 드라이브 종류 검사")
    def test_junction_remote_and_subst(self):
        import ctypes
        actual, link = self.base/"actual", self.base/"link"
        actual.mkdir()
        subprocess.run(["cmd", "/d", "/c", "mklink", "/J", str(link), str(actual)], check=True,
                       stdout=subprocess.DEVNULL, cwd=self.base)
        self._refuse_link(link)
        with patch.object(ctypes.windll.kernel32, "GetDriveTypeW", return_value=4), self.assertRaises(ValueError):
            self.manager.plan(dict(analysis=str(actual)))

        def substituted(drive, result, length):
            result.value = "\\??\\C:\\somewhere"
            return 1

        with patch.object(ctypes.windll.kernel32, "QueryDosDeviceW", side_effect=substituted), self.assertRaises(ValueError):
            self.manager.plan(dict(analysis=str(actual)))

    @unittest.skipUnless(os.name == "nt", "Windows 짧은 파일 이름 검사")
    def test_short_path(self):
        import ctypes
        folder = self.base/"a folder with a long name"
        folder.mkdir()
        buffer = ctypes.create_unicode_buffer(32768)
        from contextlib import chdir
        with chdir(self.base):
            length = ctypes.windll.kernel32.GetShortPathNameW(folder.name, buffer, len(buffer))
        if not length or os.path.normcase(buffer.value) == os.path.normcase(folder.name):
            self.skipTest("이 볼륨에서 짧은 이름을 제공하지 않습니다.")
        with self.assertRaises(ValueError):
            self.manager.plan(dict(generation=str(self.base/buffer.value)))

    def test_usage_does_not_block_requests_or_duplicate_scans(self):
        from stage2_web import storage
        entered, release = Event(), Event()
        calls = set()
        measure = storage.measure
        cache = self.rt/"cluster/cache/objects"
        cache.mkdir(parents=True)
        (cache/"shared").write_bytes(b"payload")

        def slow(paths, **kw):
            calls.add(current_thread().ident)
            entered.set()
            if not release.wait(timeout=8):
                raise RuntimeError("사용량 응답이 계산 완료를 기다렸습니다.")
            return measure(paths, **kw)

        with patch.object(storage, "measure", slow):
            try:
                start = monotonic()
                self.assertIsNone(self.manager.status()["locations"]["generation"]["usage"])
                self.assertLess(monotonic()-start, 1)
                self.assertTrue(entered.wait(timeout=5))
                worker = self.manager._thread
                for _ in range(3):
                    self.assertIsNone(self.manager.status()["shared_cache"]["usage"])
                    self.assertIs(worker, self.manager._thread)
            finally:
                release.set()
            worker.join(5)
        self.assertEqual(len(calls), 1)
        status = self.manager.status()
        self.assertEqual(status["locations"]["generation"]["usage"]["bytes"], 0)
        self.assertEqual(status["locations"]["training"]["usage"]["bytes"], 0)
        self.assertEqual(status["shared_cache"]["usage"], dict(files=1, bytes=7))

    def test_symbolic_link(self):
        folder, link = self.base/"actual", self.base/"alias"
        folder.mkdir()
        try:
            link.symlink_to(folder, target_is_directory=True)
        except OSError as exc:
            self.skipTest("심볼릭 링크 생성 권한 없음" if os.name == "nt" else str(exc))
        self._refuse_link(link)
