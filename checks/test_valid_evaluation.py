"""합성 학습에서 노드 평가의 배열, 원본 식별자와 기준 도구 호환성을 검사한다."""

from argparse import Namespace
from contextlib import contextmanager
import json
import os
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from checks.compare_options_eval import _evaluate
from checks.compare_options_fixture import PROFILE, make_dataset, make_runtime
from checks.compare_options_source import comparison_layout, evaluation_source
from checks.remote_eval_equivalence import PROJECT, _child, compare, run_equivalence
from checks.stage0_runtime import BASE_COPIES, LANE_ROOT, safe_state
from srcs.datasets.collection_split import fingerprint
from srcs.datasets.metadata import sha256_file, write_json
from srcs.training.data import TrainingData
from srcs.training.runner import pretrain, train
from stage2_web.experiments import _OfflineSources
from stage2_web.stage9_sources import training_source
from stage2_web.valid_evaluation import _identity, selection_digest


BASE = BASE_COPIES / "base-584ecf2"


def test_directory(prefix):
    safe_state(LANE_ROOT / "evaluation")
    LANE_ROOT.mkdir(parents=True, exist_ok=True)
    return TemporaryDirectory(dir=LANE_ROOT, prefix=prefix)


def fixture(directory, count, *, starts=None):
    base = Path(directory)
    safe_state(base)
    runtime = base / "runtime"
    key = make_runtime(runtime, duration=80)
    root, members, _, source = evaluation_source(runtime, base / "training", collection=key)
    ds = TrainingData(root, PROFILE, member_roots=members)
    ds.training_source = source
    runs = [base / "runs" / "web_stage9" / name for name in ("sensor", "split", "rolled")][:count]
    selected = pretrain(ds, runs[0], batch=2, pretrain_updates=1, threads=1)
    for i, run in enumerate(runs[1:], 1):
        options = dict(feature_control="batch_roll") if i == 2 else {}
        if starts:
            options["start"] = starts[run.name]
        train(ds, run, sensor_nn=True, features=i == 2, pretrained=selected, rounds=1, batch=3, warmup=0,
              threads=1, options=options)
    for run in runs:
        write_json(run / "web_result.json", {"state": "done"})
    return Namespace(runtime=runtime, runs=runs, base=BASE, out=base / "comparison", compare=None,
                     max_windows=2, threads=1, mekf_processes=1, dataset=None, collection=key)


class ValidEvaluationTest(unittest.TestCase):
    def test_fixed_dataset_original_hashes_and_asset_identity(self):
        with test_directory("valid-fixed-") as directory:
            base = safe_state(directory)
            dataset = make_dataset(base / "dataset", duration=80)
            lock_file = dataset / "split_lock.json"
            manifest_file = dataset / "manifest.json"
            lock = json.loads(lock_file.read_bytes())
            manifest = json.loads(manifest_file.read_bytes())
            for split in ("TEST", "GUARD"):
                excluded = len(manifest["records"])
                lock[split.lower()].append(excluded)
                manifest["records"].append(dict(id=excluded, split=split))
            write_json(lock_file, lock)
            write_json(manifest_file, dict(manifest, split_sha256=sha256_file(lock_file)))
            hashes = dict(manifest_sha256=sha256_file(manifest_file), split_sha256=sha256_file(lock_file))
            source = dict(kind="dataset", id="asset:" + "7" * 64, fingerprint=fingerprint(list(hashes.values())),
                          **hashes)
            projected = base / "report-source"
            root, members, windows, coordinator = evaluation_source(
                base / "runtime", projected, dataset=dataset, config=dict(training_source=source, dataset=hashes))
            self.assertIsNone(members)
            self.assertEqual(root, dataset)
            ds = TrainingData(root, PROFILE, cache_mib=128)
            self.assertEqual((ds.manifest_sha256, ds.split_sha256), tuple(hashes.values()))
            for path in (manifest_file, lock_file):
                self.assertNotEqual(sha256_file(projected / "input" / path.name), sha256_file(path))
            ids = ds.ids("VALID")
            local = dict(source, id="project-600s")
            rows = _identity(dataset, {}, local, source)
            expected = {w["window_id"]: w for w in windows}
            self.assertEqual(set(rows), set(expected))
            self.assertEqual([rows[i]["dataset_id"] for i in ids], [source["id"]] * len(ids))
            self.assertEqual([rows[i]["epoch_utc"] for i in ids], [expected[i]["epoch_utc"] for i in ids])
            self.assertEqual(selection_digest(ids, rows, source), selection_digest(ids, expected, coordinator))
            replay = _identity(dataset, {}, source, local)
            self.assertEqual([replay[i]["dataset_id"] for i in ids], [local["id"]] * len(ids))
            self.assertEqual(selection_digest(ids, replay, source), selection_digest(ids, expected, coordinator))
            with self.assertRaisesRegex(ValueError, "지문"):
                _identity(dataset, {}, source, dict(local, fingerprint="0" * 64))

    def test_existing_prefix_and_read_only_destination(self):
        with test_directory("valid-compare-") as directory:
            root = safe_state(directory)
            for name, count in (("node", 2), ("existing", 3)):
                folder = root / name
                folder.mkdir()
                ids = list(range(count))
                errors = np.arange(count * 2, dtype=np.float64).reshape(count, 2)
                fields = dict(window_ids=ids, epochs=[str(i) for i in ids], dataset_ids=["member"] * count,
                              split_err_deg=errors)
                if name == "existing":
                    fields["err_deg"] = errors
                path = folder / "attitude.npz"
                np.savez_compressed(path, **fields)
                write_json(folder / "result.json", dict(state="complete", method="raw", window_ids=ids,
                           output_sha256={path.name: sha256_file(path)}))
            self.assertTrue(compare(root / "node", root / "existing", prefix=True)["bit_identical"])
            self.assertFalse(compare(root / "node", root / "existing")["bit_identical"])
            args = Namespace(runtime=root / "runtime", base=BASE, compare=root / "existing",
                             runs=[root / "node"], out=root / "node" / "output", max_windows=2,
                             threads=1, mekf_processes=1)
            for target in (args.out, PROJECT / ".tmp" / "http-sample" / "evaluation"):
                args.out = target
                with self.assertRaisesRegex(ValueError, "원본과 겹치지"):
                    run_equivalence(args)
                self.assertFalse(args.out.exists())

    @unittest.skipUnless((BASE / "checks/compare_options_eval.py").is_file(), "584ecf2 기준 사본 없음")
    def test_all_methods_and_parallel_mekf(self):
        with test_directory("valid-models-") as directory:
            args = fixture(directory, 3)
            original = {p: (sha256_file(p), p.stat().st_mtime_ns)
                        for source in (args.runtime, *args.runs) for p in source.rglob("*") if p.is_file()}
            result = run_equivalence(args)
            self.assertEqual(len(result), 3)
            for row in result.values():
                for pair in row.values():
                    self.assertTrue(pair["bit_identical"], pair)
                    self.assertTrue(pair["window_identifiers_identical"])
            for index in range(3):
                folder = args.out / str(index) / "node"
                record = json.loads((folder / "result.json").read_bytes())
                self.assertEqual(record["state"], "complete")
                self.assertEqual(set(record["output_sha256"]), {"attitude.npz", "sensor.npz"})
                self.assertEqual(record["evaluated_by"]["mekf_processes"], 1)
                self.assertEqual(record["evaluated_by"]["node_id"], None)
                self.assertEqual(record["evaluator_sha256"], sha256_file(PROJECT / "stage2_web/valid_evaluation.py"))
                self.assertNotIn(str(Path(directory)), json.dumps(record, ensure_ascii=False).replace("\\\\", "\\"))
                self.assertFalse({"input", "run_path", "segments_sha256", "missing_contact_metadata"} & record.keys())
                for name, digest in record["output_sha256"].items():
                    self.assertEqual(sha256_file(folder / name), digest)
                self.assertEqual(record["rms_deg"], record["mekf_rms_deg" if not index else "split_rms_deg"])
            job = args.out / "1" / "job"
            settings = json.loads((job / "evaluation.json").read_bytes())
            other = args.out / "parallel"
            # 두 측정의 Split 스레드는 같게 두고 MEKF 프로세스 수만 바꾼다.
            for count in (1, 4):
                target = other / str(count)
                write_json(job / "evaluation.json", dict(settings, threads=4, mekf_processes=count, output=str(target)))
                env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
                _child(PROJECT, ["stage2_web.valid_evaluation_worker", job], env)
                info = json.loads((target / "result.json").read_bytes())["evaluated_by"]
                self.assertEqual(info["mekf_processes"], count)
            pair = compare(other / "1", other / "4")
            self.assertTrue(pair["bit_identical"], pair)
            self.assertEqual(original, {p: (sha256_file(p), p.stat().st_mtime_ns) for p in original})

    def test_evaluation_arrays_at_one_and_four_threads(self):
        with test_directory("valid-thread-count-") as directory:
            starts = dict(split="direct", rolled="calibrated60")
            args = fixture(directory, 3, starts=starts)
            args.max_windows = None
            job = Path(directory) / "worker"
            job.mkdir()
            epochs = {}
            store = _OfflineSources(args.runtime)
            with training_source(store, "collection", args.collection, stage=job, member_epochs=epochs) as prepared:
                source, root, members = prepared
                for run in args.runs:
                    with self.subTest(model=run.name):
                        model = run / ("pretrain_selected.pt" if run.name == "sensor" else "best.pt")
                        outputs = []
                        for threads in (1, 4):
                            target = job / run.name / str(threads)
                            outputs.append(target)
                            write_json(job / "evaluation.json", dict(dataset=str(root), member_roots=members,
                                       member_epochs=epochs, source=source, run=str(run), model=str(model),
                                       output=str(target), node_id=None, threads=threads))
                            env = dict(os.environ, **{k: str(threads) for k in
                                       ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})
                            _child(PROJECT, ["stage2_web.valid_evaluation_worker", job], env)
                            record = json.loads((target / "result.json").read_bytes())
                            self.assertEqual(record["state"], "complete")
                            self.assertEqual(set(record["output_sha256"]), {"attitude.npz", "sensor.npz"})
                            info = record["evaluated_by"]
                            self.assertEqual((info["threads"], info["mekf_processes"]), (threads, threads))
                        for filename in ("attitude.npz", "sensor.npz"):
                            with np.load(outputs[0] / filename) as one, np.load(outputs[1] / filename) as four:
                                self.assertEqual(set(one.files), set(four.files))
                        if run.name in starts:
                            self.assertEqual(record["options"]["start"], starts[run.name])
                            local = _evaluate(args, run)
                            folder = args.out / (run.name + "-" + local["checkpoint_sha256"][:12])
                            self.assertTrue(compare(outputs[0], folder)["bit_identical"])
                        pair = compare(*outputs)
                        differences = {k: v for k, v in pair["arrays"].items() if not v["bit_identical"]}
                        self.assertTrue(pair["bit_identical"], differences)

    def test_cached_projection(self):
        with test_directory("valid-assets-") as directory:
            base = safe_state(directory)
            runtime = base / "runtime"
            key = make_runtime(runtime)
            layout = comparison_layout(runtime)
            store = _OfflineSources(runtime, layout)
            original, roots, windows, source = evaluation_source(layout, base / "original", collection=key)
            dependencies = {k: sha256_file(Path(p) / "manifest.json") for k, p in roots.items()}
            cache = base / "cache"
            collection_asset = sha256_file(layout.collections / key / "manifest.json")
            copytree(layout.collections / key, cache / collection_asset)
            for local, path in roots.items():
                copytree(path, cache / dependencies[local])

            class Resolver:
                @contextmanager
                def lease(self, asset, kind):
                    yield (cache / asset, dict(id="asset:" + asset, source="cluster_cache", asset_id=asset,
                           label=kind, origin={"local_id": key} if kind == "collection" else {}), dependencies)

            store.asset_resolver = Resolver()
            job = base / "node-job"
            job.mkdir()
            epochs = {}
            with training_source(store, "collection", "asset:" + collection_asset, stage=job,
                                 member_epochs=epochs) as (received, root, copied):
                self.assertNotEqual(set(roots.values()), set(copied.values()))
                rows = _identity(root, epochs, received)
                ds = TrainingData(root, PROFILE, member_roots=copied)
                ids = ds.ids("VALID")
                original_rows = {r["window_id"]: r for r in windows}
                expected = [r["window_id"] for r in windows if r["split"] == "VALID"]
                self.assertEqual(ids, expected)
                for field in ("epoch_utc", "dataset_id"):
                    self.assertEqual([rows[i][field] for i in ids], [original_rows[i][field] for i in expected])
                self.assertEqual(selection_digest(ids, rows, received), selection_digest(expected, original_rows, source))
                self.assertEqual(ds.manifest_sha256, sha256_file(original / "manifest.json"))
                self.assertEqual(ds.split_sha256, sha256_file(original / "split_lock.json"))


if __name__ == "__main__":
    unittest.main()
