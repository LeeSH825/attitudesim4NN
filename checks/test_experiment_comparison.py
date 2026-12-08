import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from stage2_web import experiment_comparison as compare
from stage2_web.experiments import _implementation_hash


def span(start, end):
    return dict(start_s=start, end_s=end)


class ExperimentComparisonTest(unittest.TestCase):
    def test_comparison_modules_stay_out_of_the_experiment_fingerprint(self):
        # Opening the comparison view must never invalidate stored experiments.
        from stage2_web import experiments

        hashed = []
        original = experiments.sha256_file

        def record(path):
            hashed.append(Path(path).name)
            return original(path)

        with patch.object(experiments, "sha256_file", record):
            _implementation_hash()
        self.assertIn("filter_analysis.py", hashed)
        for name in ("experiment_comparison.py", "comparison_curves.py", "experiment_view.py", "disturbance_views.py"):
            self.assertNotIn(name, hashed)

    def test_summary_per_window_rms_and_clean_pair(self):
        t = np.arange(1, 321)
        wins = [
            dict(key="quiet", window_s=320, disturbances=[], passes=[span(120, 199)]),
            dict(key="late", window_s=320, disturbances=[span(140, 144), span(143, 147)], passes=[]),
            dict(key="init", window_s=320, disturbances=[span(60, 63)], passes=[span(1, 30)]),
        ]
        quiet = np.where((t >= 120) & (t <= 199), 4., 2.)
        late = np.where((t >= 140) & (t <= 147), 6., 3.)
        early = np.where(t <= 60, 99., 5.)
        clean_windows = {w["key"]: dict(w, disturbances=[]) for w in wins}
        saved = dict(quiet=quiet, late=late, init=early)
        read = lambda w: (t, saved[w["key"]])
        read_clean = lambda w: (t, np.full(t.shape, 7.))
        condition = dict(id="a", label="A")
        row = compare.summary_row(condition, wins, clean_windows, 120, read, read_clean)
        values = dict(clean_all=((80*16 + 180*4) / 260)**0.5,
                      clean_half=((39*16 + 121*4) / 160)**0.5,
                      event=6, clean_event=7, post=((3*36 + 120*9) / 123)**0.5, early=5,
                      pass_in=4, pass_out=2, pass_diff=2, init_pass=7)
        for k, expected in values.items():
            with self.subTest(column=k):
                self.assertEqual(row[k]["n"], 1)
                self.assertAlmostEqual(row[k]["value"], expected)
        self.assertEqual(row["pass_ci"], dict(n=1, value=[2., 2.]))
        self.assertEqual(row, compare.summary_row(condition, wins, clean_windows, 120, read, read_clean))
        later = compare.summary_row(condition, wins, {}, 180, read, None)
        for k in ("event", "post", "clean_event", "pass_in", "pass_ci", "init_pass"):
            self.assertEqual(later[k], dict(n=0, value=None))
        without_pair = compare.summary_row(condition, wins, {}, 120, read, None)
        self.assertEqual(without_pair["event"]["n"], 1)
        self.assertEqual(without_pair["clean_event"], dict(n=0, value=None))

    def test_rms_before_window_mean_and_paired_bootstrap(self):
        t = np.arange(1, 181)
        windows = [dict(key=i, window_s=180, disturbances=[], passes=[span(61, 120)])
                   for i in (1, 3)]
        read = lambda w: (t, np.where((t >= 61) & (t <= 120), w["key"], 0.))
        row = compare.summary_row(dict(id="f", label="F"), windows, {}, 61, read, None)
        self.assertAlmostEqual(row["clean_all"]["value"], np.sqrt(.5) * 2)
        self.assertEqual(row["clean_all"]["n"], 2)
        self.assertEqual(row["pass_ci"], {"n": 2, "value": [1., 3.]})
        stream = StringIO()
        compare.write_summary_csv(stream, dict(rows=[row], settled_s=61, pair_name="=unsafe", seed=13))
        records = list(csv.DictReader(StringIO(stream.getvalue())))
        ci = next(r for r in records if r["column"] == "pass_ci")
        self.assertEqual((ci["ci_low_deg"], ci["ci_high_deg"], ci["n"]), ("1.0", "3.0", "2"))
        self.assertEqual((ci["settled_s"], ci["pair_name"], ci["seed"]), ("61", "'=unsafe", "13"))

    def test_receipt_digest_then_cached_bytes(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "truth.npz").write_bytes(b"original")
            (folder / "receipt.json").write_text(json.dumps({"truth_sha256": "from-receipt"}))
            with patch.object(compare, "sha256_file", wraps=compare.sha256_file) as digest:
                self.assertEqual(compare.truth_hash(folder, {}), "from-receipt")
                (folder / "receipt.json").write_text("{}")
                first = compare.truth_hash(folder, {})
                self.assertEqual(first, compare.truth_hash(folder, {}))
                self.assertEqual(digest.call_count, 1)
                (folder / "truth.npz").write_bytes(b"replaced-truth")
                self.assertNotEqual(first, compare.truth_hash(folder, {}))

    def test_pair_requires_all_truth_and_conditions(self):
        cfg = dict(gyro_profile="a", mag_profile="b")
        context = dict(config=cfg, id="ref", label="A")
        spec = dict(id="run", name="run", collection_id="disturbed", split="VALID",
                    window_count=2, conditions=[context], status="done", **cfg)
        pair = dict(spec, id="control", name="clean", collection_id="clean", conditions=[dict(context, id="other", label="B")])
        changed = dict(pair, id="changed", name="changed", collection_id="other")
        different = dict(pair, id="different", name="different",
                         conditions=[dict(context, config=dict(cfg, initial="direct"))])
        specs = [spec, pair, changed, different]
        manager = Mock()
        manager.list.return_value = specs
        manager.get.side_effect = {s["id"]: s for s in specs}.__getitem__
        store = SimpleNamespace(experiments=manager)
        keys = [{"key": "epoch-window-digest-1"}, {"key": "epoch-window-digest-2"}]
        sets = dict(run=(keys, "교란"), control=(list(reversed(keys)), "교란 없음"),
                    changed=([keys[0], {"key": "changed-digest"}], "교란 없음"))
        with patch.object(compare, "_window_set", side_effect=lambda store, s: sets[s["id"]]):
            data, clean = compare._comparison(store, spec)
        self.assertEqual([v["id"] for v in data["versions"]], ["run", "control"])
        self.assertEqual(clean[0]["id"], "control")
        self.assertEqual(set(clean[1]), {w["key"] for w in keys})

    def test_families_from_checkpoint_configuration_and_visible_default(self):
        configs = {}
        def trained(identifier, seed, initial="raw60", injection="gain_sigmoid", rounds=5):
            configs[identifier] = dict(rounds=rounds, seed=seed, selected_step=seed + 1)
            return dict(id=identifier, label="identical display name",
                        config=dict(stage9_run=identifier, stage9_sha256=identifier, initial=initial),
                        stage9=dict(id=identifier, checkpoint_sha256=identifier, kind="split", features=True,
                                    options=dict(seed=seed, injection=injection)))
        conditions = [trained("a", 11), trained("b", 13), trained("c", 13, initial="direct"),
                      trained("d", 13, injection="film"), trained("e", 11, rounds=10),
                      dict(id="raw", label="seed 13", config={"initial": "direct"})]
        with patch.object(compare, "_training_config", side_effect=lambda run: configs[run["id"]]):
            meta = compare.seed_families(conditions)
            tie = compare.seed_families(conditions[:2])
        self.assertEqual(tie["default_seed"], 11)
        self.assertEqual(meta["seeds"], [11, 13])
        self.assertEqual(meta["default_seed"], 13)
        self.assertEqual([[m["condition_id"] for m in f["members"]] for f in meta["families"]],
                         [["a", "b"], ["c"], ["d"], ["e"], ["raw"]])
        self.assertIsNone(meta["families"][-1]["members"][0]["seed"])
        self.assertFalse(meta["families"][2]["members"][0]["gain_sigmoid"])

    def test_gate_families_group_matching_methods_across_seeds(self):
        conditions, configs = [], {}
        for name, method, seed in (("first", "frozen", 11), ("second", "frozen", 13), ("third", "finetune", 11)):
            options = dict(mag_gate="log_linear", mag_gate_training=method, seed=seed)
            run = dict(id=name, checkpoint_sha256=name, kind="split", features=False, options=options)
            conditions.append(dict(id=name, config=dict(stage9_run=name, stage9_sha256=name), stage9=run))
            configs[name] = dict(options, mag_gate_file="mag_gate_pretrained.pt", mag_gate_source={"best_cycle": seed},
                                 mag_gate_scales={"s1": seed, "s3": seed}, mag_gate_sha256=name)
        with patch.object(compare, "_training_config", side_effect=lambda run: configs[run["id"]]):
            families = compare.seed_families(conditions)["families"]
        self.assertEqual([[m["condition_id"] for m in f["members"]] for f in families], [["first", "second"], ["third"]])
        for family in families:
            for member in family["members"]:
                self.assertEqual(member["mag_gate"], "log_linear")
                self.assertFalse(member["gain_sigmoid"])

    def test_verified_omitted_seed_and_unavailable_checkpoint_are_distinct(self):
        conditions = [dict(id=i, label="seed 900", config=dict(stage9_run=i, stage9_sha256=i),
                           stage9=dict(id=i, checkpoint_sha256=i, kind="split", features=False, options=options))
                      for i, options in (("old", {}), ("gone", {}), ("recorded", {"seed": 13}))]
        with patch.object(compare, "_training_config", side_effect=[{}, None, None]):
            meta = compare.seed_families(conditions)
        self.assertEqual([f["members"][0]["seed"] for f in meta["families"]], [11, None, 13])
        self.assertEqual(meta["seeds"], [11, 13])


if __name__ == "__main__":
    unittest.main()
