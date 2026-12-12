"""보관한 기준 커밋 및 두 쓰기 경로의 실제 출력 바이트를 비교한다."""

from contextlib import ExitStack, closing
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np

from checks.stage0_runtime import safe_state
from srcs.datasets import write_dataset
from srcs.sensors.profiles import load_sensor_config


PROJECT = Path(__file__).resolve().parents[1]
BASE_COPIES = Path(os.environ.get("ORBIT_STUDIO_TEST_BASES") or PROJECT / ".tmp")
PROFILE = "MTI2_COMMON_SPEC"
# 이 비교에서 빼는 출처 기록: 생성 코드 파일 목록, 자산 의존 목록과 크기, 모든 VALID 창을 쓰게 되며 없앤 상한 칸.
PROVENANCE_KEYS = {"dependencies", "bytes", "validation_selection_limit"}
# 다른 파일들의 해시만 담은 파일.
HASH_ONLY_FILES = {"identity.json"}

HASHES = {
    "srcs/datasets/writer.py": "66f98928a8178553d13e3bfe6b3fd6f2fe40389ac650ffc83b5003bc2cf512d6",
    "srcs/datasets/stage2.py": "682dda385313a2dabc5866c6434de2a6b8e830ab926eb8783249bc65760270e9",
    "srcs/datasets/metadata.py": "30de5bd44176cc5bfa49ed36ff8eed7b126086ce6d4587ad3816a0bdce076b67",
    "srcs/sensors/simulation.py": "8fec2791d8a16ff8d69d723f818d4519f8c92041d2470f6969d7f209bbb09e24",
}


def truth(left, right):
    edges = np.arange(left * 10, right * 10 + 1) / 10
    t = np.arange(left + 1, right + 1, dtype=float)
    field = np.column_stack((24 + 8 * np.cos(t / 12), 19 * np.sin(t / 17), -14 + 8 * np.sin(t / 7)))
    return dict(t_gyro_edges_s=edges, q_true_wxyz=np.tile([1., 0., 0., 0.], (len(edges), 1)),
                omega_true_BI_B=np.zeros((len(edges) - 1, 3)), t_mag_s=t,
                mag_true_B_uT=field.copy(), B_I_uT=field, r_I_m=np.tile([7e6, 0., 0.], (len(t), 1)))


def same_generated_bytes(old, new):
    """생성 파일을 바이트로 비교한다. generation_source.json은 실제 소스 해시 기록이므로
    생성 결과와 무관하다고 확인한 변경의 대응표(equivalent_grid_hash)를 적용해 비교한다."""
    if old.name != "generation_source.json":
        return old.read_bytes() == new.read_bytes()
    from srcs.datasets.generation_source import equivalent_grid_hash

    def mapped(path):
        record = json.loads(path.read_bytes())
        record["files_sha256"] = {k: equivalent_grid_hash(k, v) for k, v in record["files_sha256"].items()}
        return record
    return mapped(old) == mapped(new)


def fixture(root, model, policy, kinds, settings=None, *, duration=12, width=2, seed=17):
    if model:
        config = load_sensor_config()
        config = {**config, "profiles": {PROFILE: config["profiles"][PROFILE]}}
    else:
        config = {"profiles": {PROFILE: {"rng_id": 8, "gyro_asd_deg_s_sqrt_hz": 0.09, "mag_output_rms_uT": 0.75}}}
    env = {"t_s": np.arange(duration + 1), "r_I_m": np.tile([7e6, 0., 0.], (duration + 1, 1)),
           "sun_I_m": np.tile([1.5e11, 0., 0.], (duration + 1, 1))}
    kwargs = dict(window_s=width, seed=seed, profiles=config, env=env, epoch_utc="2026-01-01T00:00:00Z",
                  window_policy=policy, sensor_profiles={kind: [PROFILE] for kind in kinds})
    if policy == "beacon":
        kwargs["receipt_s"] = [width + 0.5]
    if settings is None:
        return write_dataset(root, truth, duration, **kwargs)
    from srcs.disturbances.dataset import write_dataset as disturbed
    return disturbed(root, truth, duration, disturbances=settings, **kwargs)


def web_probe(output):
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from unittest.mock import patch
    from uuid import UUID

    from checks.batch_fixtures import serve
    from checks.stage2_artifact_cases import test_context as scanner_context
    from checks.stage0_runtime import generation_payload
    from srcs.configs.paths import RUNTIME_DIR
    from stage2_web.batch_plan import build_batch_plan
    from stage2_web.cluster import artifacts, jobs, submitter
    from stage2_web.collections import create_collection
    from stage2_web.runs import RunStore

    assert Path(submitter.__file__).resolve() == Path.cwd() / "stage2_web/cluster/submitter.py"
    doc = generation_payload(sample=True)
    doc.update(duration_s=8, truth={"gyro_rate_hz": 10, "mag_rate_hz": 1})
    doc = dict(sorted(doc.items()))
    doc["stage3"].update(window_s=4, include_in_zip=True)
    with closing(RunStore(RUNTIME_DIR)) as store:
        with serve(store) as api:
            # Local IDs and the collection publication clock are also part of a collection asset.
            with patch("stage2_web.runs.uuid4", return_value=UUID(int=17)):
                status, job = api.request("POST", "/api/jobs", doc)
            if status != 202:
                raise AssertionError(f"생성 요청이 거부되었습니다 ({status}): {job.get('error')}")
            api.wait("/api/jobs/" + job["id"], timeout=240)
        folder = store.jobs / job["id"]
        for filename in ("configuration.json", "request.json"):
            (output / filename).write_bytes((folder / filename).read_bytes())
        with ZipFile(folder / "results.zip") as archive:
            for entry in archive.namelist():
                if entry.startswith("stage3/"):
                    dest = output / entry
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(archive.read(entry))
        with patch("srcs.datasets.collection_store.datetime", wraps=datetime) as clock:
            clock.now.return_value = datetime(2026, 1, 1, tzinfo=timezone.utc)
            collection = create_collection(store, {"name": "동일성", "dataset_ids": [job["id"]],
                                                  "ratios": {"TRAIN": 0, "VALID": 100, "TEST": 0}})
        ctx = scanner_context(RUNTIME_DIR.parent)
        ctx.store = store
        items = artifacts.scan_item(ctx, "collection", collection["id"])
        identities = {i["kind"]: i["asset"]["asset_id"] for i in items}
        assert set(identities) == {"dataset", "collection"}
        for kind, asset_id in identities.items():
            data = (ctx.exports / "manifests" / (asset_id + ".json")).read_bytes()
            manifest = artifacts.read_asset_manifest(data, expected_asset_id=asset_id)
            if kind == "dataset":
                assert "orbit_export/provenance.json" in {row["path"] for row in manifest["files"]}
            (output / f"{kind}-asset.json").write_bytes(data)
        provenance = ctx.exports / "dataset" / job["id"] / "provenance.json"
        (output / "provenance.json").write_bytes(provenance.read_bytes())

        remote_batch = dict(base_config=doc, count=2, sensor_seed=17, ratios={"TRAIN": 100, "VALID": 0, "TEST": 0})
        identities["split"] = collection["preview_token"]
        for kind, payload in (("generate", {"document": doc}), ("generate_batch", {"request": remote_batch})):
            spec = submitter._snapshot(SimpleNamespace(store=store), {
                "kind": kind, "target_node_id": str(UUID(int=31)), "params": {"name": "동일성", **payload}})
            params = spec["params"]
            scenario = params["document"] if kind == "generate" else params["request"]["base_config"]
            assert "disturbances" not in scenario["stage3"]
            identities[kind] = {"request_digest": jobs.request_digest(spec)}
            key = "config_sha256" if kind == "generate" else "plan_token"
            identities[kind][key] = params[key]
            (output / f"{kind}-spec.json").write_bytes(jobs.canonical_bytes(spec))
        (output / "identity.json").write_text(json.dumps(identities, sort_keys=True), encoding="ascii")
        plan = build_batch_plan(store, dict(base_config=doc, count=2, sensor_seed=17), directory=output)
        (output / "plan-token").write_text(plan["preview_token"], encoding="ascii")


def probe(output, target):
    import srcs.datasets.writer
    assert Path(srcs.datasets.writer.__file__).resolve() == Path.cwd() / "srcs/datasets/writer.py"
    if target == "web":
        web_probe(output)
    else:
        fixture(output / "native", True, "beacon", ("gyro", "mag"))
        if target == "both":
            fixture(output / "flat", False, "scenario_group", ("mag",))


class WriterIdentity(unittest.TestCase):
    def setUp(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.temp = Path(self.stack.enter_context(TemporaryDirectory(dir=os.environ["TEMP"])))

    def test_original_source_hashes(self):
        for file, expected in HASHES.items():
            with self.subTest(file=file):
                self.assertEqual(sha256((PROJECT / file).read_bytes()).hexdigest(), expected,
                                 f"{file} 원본이 바뀌었습니다. srcs/disturbances의 대응 경로를 맞추고 해시를 갱신하세요.")

    def compare_trees(self, old, new):
        def files(root):
            return {p.relative_to(root) for p in root.rglob("*") if p.is_file()}
        self.assertEqual(files(old), files(new))
        for key in sorted(files(old)):
            self.assertTrue((old / key).read_bytes() == (new / key).read_bytes(), str(key))

    def run_probe(self, cwd, target):
        scratch = cwd / ".tmp"
        scratch.mkdir(exist_ok=True)
        tmp = Path(self.stack.enter_context(TemporaryDirectory(dir=scratch)))
        output = tmp / "output"
        output.mkdir()
        env = {**os.environ, "TEMP": str(tmp), "TMP": str(tmp), "TMPDIR": str(tmp),
               "PYTHONPATH": "", "ORBIT_STUDIO_STATE_DIR": str(tmp / "state")}
        # The probe keeps its scratch in its own tree. On hosted runners the guard would
        # otherwise demand RUNNER_TEMP for these folders.
        env.pop("RUNNER_ENVIRONMENT", None)
        script = ("import runpy,sys; from pathlib import Path; "
                  "runpy.run_path(sys.argv[1])['probe'](Path(sys.argv[2]), sys.argv[3])")
        result = subprocess.run([sys.executable, "-B", "-c", script, __file__, str(output), target],
                                cwd=cwd, env=env, capture_output=True, timeout=360)
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", "replace")[-3500:])
        return output

    def compare_data_trees(self, old, new):
        # 코드 해시·파일 해시 같은 출처 기록과 없앤 VALID 상한 칸을 빼고 나머지 값과 배열 파일을 대조한다.
        def files(root):
            return {p.relative_to(root) for p in root.rglob("*") if p.is_file() and p.name != "generation_source.json"}

        def strip(value):
            if isinstance(value, dict):
                return {k: strip(v) for k, v in value.items()
                        if "sha256" not in k and k not in PROVENANCE_KEYS}
            if isinstance(value, list):
                return [strip(v) for v in value]
            return value

        self.assertEqual(files(old), files(new))
        for key in sorted(files(old)):
            if key.name in HASH_ONLY_FILES:
                continue
            a, b = (old / key).read_bytes(), (new / key).read_bytes()
            if key.suffix == ".json":
                self.assertEqual(strip(json.loads(a)), strip(json.loads(b)), str(key))
            else:
                self.assertTrue(a == b, str(key))

    def compare_commits(self, target, *commits, candidate=PROJECT, data_only=False):
        current = None
        for commit in commits:
            with self.subTest(commit=commit):
                base = BASE_COPIES / f"base-{commit}"
                if not (base / "srcs/datasets/writer.py").is_file():
                    self.skipTest(f"{commit} 기준 사본이 필요합니다.")
                if current is None:
                    current = self.run_probe(candidate, target)
                compare = self.compare_data_trees if data_only else self.compare_trees
                compare(self.run_probe(base, target), current)

    def test_develop_writer(self):
        self.compare_commits("both", "0e1f2d8", candidate=BASE_COPIES / "base-166a9d9")

    def test_earlier_writer(self):
        self.compare_commits("native", "584ecf2", candidate=BASE_COPIES / "base-166a9d9")

    def test_web_generation_and_batch_token(self):
        self.compare_commits("web", "0e1f2d8", "274c176", candidate=BASE_COPIES / "base-166a9d9")

    def test_current_generation_against_integration(self):
        # Generator receipts include the sensor NN sources, which changed between the two releases.
        for target in ("both", "web"):
            with self.subTest(target=target):
                self.compare_commits(target, "d21b47d", data_only=True)

    def test_enabled_empty_realization(self):
        for model in (True, False):
            for kinds in (("gyro",), ("mag",), ("gyro", "mag")):
                for policy in ("beacon", "scenario_group"):
                    with self.subTest(model=model, kinds=kinds, policy=policy), TemporaryDirectory(dir=self.temp) as temp:
                        old, new = Path(temp) / "plain", Path(temp) / "changed"
                        sensor = kinds[0]
                        generator = dict(kind="bias_step", sensor=sensor, profile="*", axis="x",
                                         unit="deg/s" if sensor == "gyro" else "uT", magnitude=[1, 2],
                                         rate_per_hour=1e-8, duration_s=[1, 2])
                        settings = dict(version=1, init_window="allow", random=[generator])
                        a = fixture(old, model, policy, kinds)
                        b = fixture(new, model, policy, kinds, settings)
                        self.assertEqual(b.pop("disturbances")["count"], 0)
                        self.assertEqual(b.pop("source_prepare"), "dataset.py")
                        from srcs.datasets.generation_source import equivalent_grid_hash
                        prepare = "srcs/disturbances/dataset.py"
                        actual = sha256((PROJECT / prepare).read_bytes()).hexdigest()
                        self.assertEqual(b.pop("prepare_sha256"), equivalent_grid_hash(prepare, actual))
                        record = json.loads((new / "generation_source.json").read_bytes())
                        self.assertEqual(record["files_sha256"][prepare], actual)
                        for key in ("source_prepare", "prepare_sha256"):
                            a.pop(key)
                        for r in b["records"]:
                            self.assertEqual(r.pop("disturbance"), {"ids": [], "files": {}})
                        self.assertEqual(a, b)
                        paths = {p.relative_to(old) for p in old.rglob("*") if p.is_file()}
                        self.assertEqual({p.relative_to(new) for p in new.rglob("*") if p.is_file()},
                                         paths | {Path("disturbances.json")})
                        for p in paths:
                            if p.name == "receipt.json":
                                receipt = json.loads((new / p).read_bytes())
                                self.assertEqual(receipt.pop("disturbance"), {"ids": [], "files": {}})
                                self.assertEqual(receipt, json.loads((old / p).read_bytes()))
                            elif p.name == "generation_source.json":
                                before = json.loads((old / p).read_bytes())
                                before["files_sha256"].pop("srcs/datasets/writer.py")
                                record["files_sha256"].pop(prepare)
                                self.assertEqual(before, record)
                            elif p.name != "manifest.json":
                                self.assertTrue((old / p).read_bytes() == (new / p).read_bytes(), str(p))
