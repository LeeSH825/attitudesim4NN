"""평가의 시간 경계, 추론 일치 검사와 시작 시각별 짝비교를 검증한다."""

from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from checks.compare_options_eval import _agreement, _evaluate, main, sensor_metrics
from checks.compare_options_fixture import PROFILE, make_runtime
from checks.compare_options_report import _reference, main as report_main, make_report, markdown, summarize
from checks.compare_options_segments import roll_lanes, segment_bounds, selection_digest
from checks.compare_options_source import evaluation_source
from srcs.attitude.quaternion import qexp, qmul, qnormalize
from srcs.datasets.collection_split import fingerprint
from srcs.datasets.metadata import sha256_file, write_json
from srcs.training.data import TrainingData
from srcs.training.runner import pretrain, train


class MetricsTest(unittest.TestCase):
    def test_segments(self):
        def bounds(contacts, slew=10, skipped=()):
            return segment_bounds(dict(intervals_s=contacts, skipped_intervals_s=skipped, slew_s=slew), 600)
        self.assertEqual(bounds([], skipped=[[75, 78]]), {"initial": [1, 61], "no_contact": [61, 601]})
        self.assertEqual(bounds([[0, 120]]), dict(initial=[1, 61], tracking=[61, 110], **{
            "return": [110, 120], "after": [120, 420], "later": [420, 601]}))
        clipped = bounds([[521, 600]])
        self.assertEqual(clipped["entry"], [521, 531])
        self.assertEqual(clipped["tracking"], [531, 600])
        self.assertNotIn("return", clipped)
        short = bounds([[90, 97]])
        self.assertEqual(short["entry"], [90, 93.5])
        self.assertEqual(short["return"], [93.5, 97])
        self.assertNotIn("tracking", short)
        self.assertEqual(bounds([[0, 600]])["tracking"], [61, 600])
        self.assertEqual(bounds([[90, 97], [112, 115]]), {})

    def test_physical_metrics_and_agreement(self):
        rng = np.random.default_rng(909)
        omega = rng.normal(0, 0.15, (1280, 3))
        q = np.array([1., 0., 0., 0.])
        truth = [q]
        for i, step in enumerate(qexp(omega * 0.1), 1):
            q = qnormalize(qmul(q, step))
            if i % 10 == 0:
                truth.append(q)
        field = np.tile([1., 0., 0.], (128, 1))
        data = dict(gyro_raw_rad_s=omega + [1, 0, 0], gyro_true_rad_s=omega, mag_true_B_uT=field,
                    q_true_wxyz=np.array(truth))
        measured = sensor_metrics(data, omega, np.tile([0., 2., 0.], (128, 1)), {"gyro_cap_rad_s": 1.})
        for n in (1, 10, 60):
            errors = measured[f"gyro_integral_{n}s_deg"]
            self.assertTrue(np.isnan(errors[:59 + n]).all())
            np.testing.assert_allclose(errors[59 + n:], 0., atol=1e-11)
        np.testing.assert_allclose(measured["cap_fraction"], 1 / 3)
        np.testing.assert_allclose(measured["mag_angle_deg"], 90.)
        np.testing.assert_allclose(measured["mag_size_uT"], 1.)
        perturbed = np.array(truth)
        perturbed[32] = qmul(perturbed[32], qexp([0, 0, 2e-9]))
        with self.assertRaisesRegex(ValueError, "웹 추론"):
            _agreement(perturbed, np.array(truth))

    def test_paired_bootstrap(self):
        cond = {2: {"x": 12., "y": 22.}, 3: {"x": 4., "y": 8.}, 5: {"x": 100., "y": 200.}}
        ref = {1: {"x": 1., "y": 2.}, 2: {"x": 3., "y": 4.}, 3: {"x": 5., "y": 6.}}
        stat = summarize(cond, ref)
        self.assertEqual(stat["epoch_values"], {"x": 8., "y": 15.})
        self.assertEqual(stat["delta"], 7.)
        self.assertEqual(stat["ci95"], [4., 10.])
        self.assertEqual(stat["seed_deltas"], {"2": 13.5, "3": 0.5})
        self.assertEqual(stat["common_seeds"], [2, 3])
        self.assertNotIn("5", stat["per_seed"])
        self.assertEqual(summarize({7: {"x": 1.}}, ref)["mean"], None)

    def test_roll_lanes(self):
        rows = {i: {"epoch_utc": str(i // 2)} for i in range(9)}
        lanes = roll_lanes(list(reversed(rows)), rows)
        self.assertEqual(lanes, [[0, 2, 4, 6], [8, 1, 3, 5, 7]])
        for lane in lanes:
            for i, donor in zip(lane, lane[1:] + lane[:1]):
                self.assertNotEqual(rows[i]["epoch_utc"], rows[donor]["epoch_utc"])
        with self.assertRaisesRegex(ValueError, "batch_roll"):
            roll_lanes([1], rows)


class ReportTest(unittest.TestCase):
    def test_realizations_before_paired_epochs(self):
        tmp = Path(__file__).resolve().parents[1] / ".tmp"
        tmp.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=tmp, prefix="report-check-") as temp:
            root = Path(temp)
            inputs = root / "sources" / "input"
            inputs.mkdir(parents=True)
            ids = [10, 11, 12]
            epochs = ["same", "same", "other"]
            rows = {i: dict(window_id=i, epoch_utc=t, dataset_id=str(i), intervals_s=[], slew_s=0)
                    for i, t in zip(ids, epochs)}
            bounds = {str(i): segment_bounds(row, 120) for i, row in rows.items()}
            write_json(inputs / "segments.json", bounds)
            write_json(inputs / "windows.json", list(rows.values()))
            source = dict(fingerprint="test-source", kind="collection")
            shared = dict(profile=PROFILE, method="sensor", state="complete", source_kind=source["kind"],
                          fingerprint=source["fingerprint"], manifest_sha256="manifest", split_sha256="lock",
                          input="sources/input", window_ids=ids, missing_contact_metadata=[],
                          segments_sha256=fingerprint(list(bounds.values())),
                          selection_sha256=selection_digest(ids, rows, source))
            fields = dict(window_ids=ids, dataset_ids=[str(i) for i in ids], epochs=epochs)
            for mode, scale in (("legacy", 1), ("affine", 2)):
                for seed in (11, 12):
                    folder = root / f"{mode}-{seed}"
                    folder.mkdir()
                    errors = np.broadcast_to(np.array([1., 9., 3.])[:, None], (3, 120)) * scale
                    np.savez(folder / "attitude.npz", **fields, err_deg=errors, mekf_err_deg=errors)
                    zero = np.zeros((3, 120))
                    vec = np.zeros((3, 120, 3))
                    np.savez(folder / "sensor.npz", **fields, gyro_error_deg_s=vec, gyro_truth_deg_s=vec,
                             gyro_integral_1s_deg=zero, gyro_integral_10s_deg=zero, gyro_integral_60s_deg=zero,
                             cap_fraction=np.full_like(zero, np.nan), mag_angle_deg=errors, mag_size_uT=zero)
                    hashes = {f.name: sha256_file(f) for f in folder.glob("*.npz")}
                    write_json(folder / "result.json", dict(shared, checkpoint_sha256=folder.name,
                               options=dict(gyro_nn=mode, seed=seed), output_sha256=hashes))
            with patch("sys.argv", ["report", "--eval", str(root)]):
                report_main()
            table = json.loads((root / "report.json").read_bytes())["groups"][0]["tables"]["mekf_err_deg"]
            cell = table["gyro_nn=affine, mag_nn=legacy"]["no_contact"]
            self.assertEqual(cell["epoch_values"], {"same": 10., "other": 6.})
            self.assertEqual((cell["mean"], cell["delta"], cell["n_epochs"]), (8., 4., 2))
            self.assertEqual(cell["seed_deltas"], {"11": 4., "12": 4.})
            self.assertIn("접촉 없는 창", (root / "report.md").read_text(encoding="utf-8"))

            for features, scale in ((False, 2), (True, 3)):
                folder = root / f"split-{features}"
                folder.mkdir()
                mode = "frozen" + ("+FiLM" if features else "")
                extra = dict(partner_window_ids=[11, 12, 10]) if features else {}
                errors = np.full((3, 120), scale)
                np.savez(folder / "attitude.npz", **fields, **extra, err_deg=errors, split_err_deg=errors)
                (folder / "sensor.npz").write_bytes((root / "legacy-11" / "sensor.npz").read_bytes())
                opts = dict(seed=11)
                if features:
                    opts.update(feature_sources=["hidden", "calibrator"], feature_control="batch_roll")
                    extra["agreement_skip_reason"] = "batch_roll 대조군"
                else:
                    old_bounds = [{("sun" if k == "no_contact" else k): v for k, v in b.items()} for b in bounds.values()]
                    extra["segments_sha256"] = fingerprint(old_bounds)
                write_json(folder / "result.json", dict(shared, method=mode, checkpoint_sha256=folder.name,
                           options=opts, output_sha256={p.name: sha256_file(p) for p in folder.glob("*.npz")}, **extra))
            condition = "feature_sources=hidden+calibrator, feature_control=batch_roll"
            for ref, delta in (("", 1), ("features=false", 1), (condition, 0)):
                report = make_report(root, _reference(ref))
                groups = [g for g in report["groups"] if g["method"] == "frozen"]
                self.assertEqual(len(groups), 1)
                split = groups[0]["tables"]["split_err_deg"]
                self.assertIn("특징 없음", split)
                self.assertEqual(split[condition]["no_contact"]["delta"], delta)
                self.assertIn("10←11", markdown(report))
                self.assertIn("웹 경로 일치 확인 해당 없음", markdown(report))

            # 시작 방식을 저장하지 않던 결과도 같은 기준 문자열로 짝비교한다.
            marker = root / "split-False" / "result.json"
            old = json.loads(marker.read_bytes())
            old["options"]["gyro_nn"] = "legacy_uncapped"
            write_json(marker, old)
            report = make_report(root, "gyro_nn=legacy_uncapped,features=false")
            group = next(g for g in report["groups"] if g["method"] == "frozen")
            name = group["reference"]
            self.assertEqual(group["conditions"][name], dict(
                start="raw60", start_label="원시 60초 초기화 (기존 방식)", gyro_nn="legacy_uncapped"))
            self.assertEqual(group["tables"]["split_err_deg"][name]["no_contact"]["delta"], 0)
            self.assertIn(f"| {name} | 원시 60초 초기화 (기존 방식) | legacy_uncapped |", markdown(report))


class EvaluationTest(unittest.TestCase):
    def test_read_only_app_results(self):
        tmp = Path(__file__).resolve().parents[1] / ".tmp"
        tmp.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=tmp, prefix="eval-check-") as directory:
            base = Path(directory)
            runtime, out = base / "runtime", base / "eval"
            key = make_runtime(runtime)
            root, members, _, source = evaluation_source(runtime, base / "train", collection=key)
            ds = TrainingData(root, PROFILE, member_roots=members)
            ds.training_source = dict(source, id="asset:" + "b" * 64)
            runs = [base / name for name in ("sensor", "frozen")]
            pre = pretrain(ds, runs[0], batch=2, pretrain_updates=1, threads=1,
                           options={"start": "raw60"}, record_web_options=True)
            train(ds, runs[1], sensor_nn=True, pretrained=pre, rounds=1, batch=2, warmup=0, threads=1)

            def signature():
                return {p: (p.stat().st_size, p.stat().st_mtime_ns)
                        for directory in (runtime, *runs) for p in directory.rglob("*") if p.is_file()}
            original = signature()
            args = Namespace(out=out, runtime=runtime, collection=None, dataset=None, max_windows=None, threads=1)
            sensor, split = (_evaluate(args, run) for run in runs)
            self.assertEqual(sensor["options"]["start"], "raw60")
            self.assertNotIn("start", split["options"])
            for record in (sensor, split):
                self.assertEqual(record["window_ids"], ds.ids("VALID"))
                self.assertEqual(len(record["agreement_window_ids"]), 2)
                self.assertLessEqual(record["agreement_max_rad"], 1e-9)
            self.assertEqual(set(split["agreement_by_method_rad"]), {"mekf", "split"})
            args.collection, args.profile = key, PROFILE
            baseline = _evaluate(args, None)
            self.assertIsNotNone(baseline["train_mean_wxyz"])
            self.assertEqual(baseline["missing_contact_metadata"], [])
            marker = out / (runs[0].name + "-" + sha256_file(pre)[:12]) / "result.json"
            stamp = marker.stat().st_mtime_ns
            _evaluate(args, runs[0])
            self.assertEqual(stamp, marker.stat().st_mtime_ns)
            self.assertEqual(original, signature())
            report = make_report(out, _reference(""))
            self.assertFalse(report["omitted"])
            self.assertEqual({g["method"] for g in report["groups"]}, {"sensor", "frozen"})
            for group in report["groups"]:
                self.assertEqual(len(group["contact_epochs"]), 1)
                rows = group["tables"]["mekf_err_deg"]
                self.assertEqual(rows["TRAIN 평균 자세"]["no_contact"]["n_epochs"], 1)
                self.assertIsNone(rows["TRAIN 평균 자세"]["tracking"]["mean"])
            self.assertIn("gyro_nn=legacy, mag_nn=legacy", markdown(report))
            with (marker.parent / "sensor.npz").open("ab") as stream:
                stream.write(b"changed")
            self.assertIn("SHA-256", make_report(out, _reference(""))["omitted"][0]["reason"])
            broken = base / "unreadable-config"
            broken.mkdir()
            (broken / "best.pt").write_bytes(b"partial")
            (broken / "config.json").write_text("???", encoding="utf-8")
            args.runs = [broken]
            with redirect_stdout(StringIO()):
                self.assertEqual(main(args), 1)
            self.assertTrue(any(row["run"].startswith(broken.name) for row in make_report(out, "")["omitted"]))


if __name__ == "__main__":
    unittest.main()
