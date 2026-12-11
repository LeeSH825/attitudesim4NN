"""Independent format vectors and the on-disk source formats used by inventory scans."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from zipfile import ZipFile
from unittest.mock import patch

from checks.stage0_runtime import PROJECT, safe_state
from stage2_web.cluster import artifacts
from stage2_web.cluster.ledger import canonical_json


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def json_file(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(doc).encode())


def dataset(ctx, key, source_parent="p", legacy=False, policy="beacon"):
    import numpy as np

    directory = ctx.store.jobs / key
    root = directory / "data" / "stage3"
    job = {"id": key, "status": "done", "name": "A", "created_at": "2026-01-01T00:00:00Z"}
    json_file(directory / "job.json", job)
    json_file(directory / "request.json", {"orbit_source": "elements", "stage3": {"include_in_zip": False}})
    config = {"spacecraft": {"model_tag": "Cube"}, "orbit_source": "tle", "tle": {"satellite_id": 25544},
              "attitude": {"model": "nadir"}, "magnetic_field": {"model": "igrf"}}
    json_file(directory / "configuration.json", config)
    json_file(directory / "summary.json", {})
    with ZipFile(directory / "results.zip", "w") as archive:
        archive.writestr("summary.json", "{}")
        archive.comment = b"first!"
    lock = {"train": [0], "validation_selection_ids": [2], "epoch_utc": "2026-10-09T02:03:38Z",
            "physical_parent_id": source_parent, "window_policy": policy}
    if policy != "scenario_group":
        lock.update(valid=[2], guard=[1], test=[3])
    json_file(root / "split_lock.json", lock)
    json_file(root / "profiles.json", {})
    json_file(root / "protocol.json", {})
    doc = {"status": "READY", "schema": "bee-profile-data-v1", "source_parent_id": source_parent,
           "window_policy": policy, "duration_s": 240 if policy == "scenario_group" else 320, "window_s": 80, "profile_sigmas": {"common": {}},
           "records": []}
    if not legacy:
        for field, name in (("split_sha256", "split_lock"), ("protocol_sha256", "protocol"),
                            ("source_profiles_sha256", "profiles")):
            doc[field] = digest(root / (name + ".json"))
    roles = ("TRAIN", "GUARD", "VALID") if policy == "scenario_group" else ("TRAIN", "GUARD", "VALID", "TEST")
    for idx, role in enumerate(roles):
        folder = root / "windows" / f"{idx:04d}"
        row = dict(id=idx, split="UNASSIGNED" if policy == "scenario_group" and role != "GUARD" else role,
                   start_s=80 * idx, end_s=(idx + 1) * 80)
        doc["records"].append(row)
        if role == "GUARD":
            continue
        folder.mkdir(parents=True, exist_ok=True)
        for entry in ("truth", "field", "common"):
            name = folder / (entry + ".npz")
            np.savez(name, x=np.array([idx]))
            rel = name.relative_to(root).as_posix()
            if entry == "common":
                row["profiles"] = {"common": dict(path=rel)}
                if not legacy:
                    row["profiles"]["common"]["sha256"] = digest(name)
            else:
                row[entry] = rel
                if not legacy:
                    row[entry + "_sha256"] = digest(name)
        json_file(folder / "receipt.json", row)
    json_file(root / "manifest.json", doc)
    return root


def test_context(root):
    safe_state(root)
    store = SimpleNamespace(folder=root / "runtime", jobs=root / "runtime/jobs", uploads=root / "runtime/uploads")
    return SimpleNamespace(store=store, state_root=root, exports=store.folder / "cluster" / "exports",
                           hash_file=digest, lookup_item=lambda *_: None)


class ArtifactCases(unittest.TestCase):
    def setUp(self):
        safe_state(os.environ["ORBIT_STUDIO_STATE_DIR"])
        if os.environ.get("ORBIT_STUDIO_CLUSTER_KEY_DIR"):
            safe_state(os.environ["ORBIT_STUDIO_CLUSTER_KEY_DIR"])
        scratch = TemporaryDirectory(dir=os.environ["TEMP"])
        self.addCleanup(scratch.cleanup)
        self.root = safe_state(Path(scratch.name) / "one")
        self.ctx = test_context(self.root)
        self.key = "a" * 32

    def scan_dataset(self, key=None, ctx=None):
        return next(i for i in artifacts.scan_item(ctx or self.ctx, "generation", key or self.key)
                    if i["kind"] == "dataset")

    def test_fixed_vectors_and_order(self):
        vectors = json.loads((PROJECT / "checks/fixtures/stage2_asset_manifest_v1.json").read_bytes())
        for vector in vectors["manifests"]:
            inp = vector["input"]
            data = artifacts.asset_manifest(**inp)
            self.assertEqual(data, vector["canonical"].encode())
            self.assertEqual(sha256(data).hexdigest(), vector["asset_id"])
            self.assertEqual(artifacts.read_asset_manifest(data, vector["asset_id"]), json.loads(data))
            self.assertEqual(artifacts.asset_manifest(**dict(inp, files=list(reversed(inp["files"])),
                dependencies=dict(reversed(list(inp["dependencies"].items()))))), data)
            if inp["dependencies"]:
                self.assertNotEqual(artifacts.asset_manifest(**dict(inp, dependencies={"z": "0" * 64})), data)
            with self.assertRaises(ValueError):
                artifacts.read_asset_manifest(data + b" ")
            with self.assertRaises(ValueError):
                artifacts.read_asset_manifest(data, "f" * 64)
        for case in vectors["provenance"]:
            data = canonical_json(case["input"])
            self.assertEqual(data, case["canonical"].encode())
            self.assertEqual(sha256(data).hexdigest(), case["sha256"])
            self.assertEqual(artifacts.read_provenance(data), case["input"])
            for bad in (data + b"\n", data.replace(b'"norad:25544"', b'"norad:25545"'),
                        data.replace(b'"80.5"', b'80.5')):
                with self.assertRaises(ValueError):
                    artifacts.read_provenance(bad)

    def test_paths(self):
        def make(paths):
            rows = [{"path": p, "sha256": "0" * 64, "bytes": 1} for p in paths]
            return artifacts.asset_manifest("dataset", "bee-profile-data-v1", rows)
        self.assertTrue(make(["safe/A-12.npz", "safe/B_2.json"]))
        for paths in ([".."], ["a/../b"], ["a\\b"], ["C:/data"], ["CON.txt"], ["a."], ["한"],
                      ["a", "A"], ["a" * 129], ["a/" * 16 + "a"], ["a//b"]):
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                make(paths)

    def test_dataset_evidence_and_missing_file(self):
        root = dataset(self.ctx, self.key)
        doc = json.loads((root / "manifest.json").read_bytes())
        entry = self.scan_dataset()
        self.assertEqual(entry["source_verification"], "verified")
        self.assertTrue(entry["usable_for_training"])
        self.assertEqual(entry["summary"]["mag_gate_no_disturbance_profiles"], ["common"])
        self.assertFalse((root / "windows/0001").exists())
        self.assertTrue(entry["asset"])
        for k, value in (("status", "WRITING"), ("schema", "old")):
            json_file(root / "manifest.json", dict(doc, **{k: value}))
            self.assertEqual(self.scan_dataset()["reason"], "not_ready")
        json_file(root / "manifest.json", doc)
        npz = root / doc["records"][0]["truth"]
        content = npz.read_bytes()
        npz.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
        mismatch = self.scan_dataset()
        self.assertEqual((mismatch["reason"], mismatch["files"]), ("source_mismatch", [doc["records"][0]["truth"]]))
        npz.unlink()
        absent = self.scan_dataset()
        self.assertEqual((absent["reason"], absent["asset"]), ("missing_input", None))
        npz.write_bytes(content)
        rcp = root / "windows/0000/receipt.json"
        json_file(rcp, dict(doc["records"][0], truth_sha256="0" * 64))
        self.assertEqual(self.scan_dataset()["reason"], "source_mismatch")
        doc["records"][0]["truth"] = "CON.txt"
        json_file(root / "manifest.json", doc)
        self.assertEqual(self.scan_dataset()["reason"], "unsupported_path")

    def test_legacy_hashes_and_training_eligibility(self):
        root = dataset(self.ctx, self.key, legacy=True, policy="scenario_group")
        entry = self.scan_dataset()
        self.assertTrue(entry["legacy_format"])
        self.assertEqual(entry["source_verification"], "partial")
        self.assertIn("windows/0000/truth.npz", entry["unverified_files"])
        self.assertFalse(entry["usable_for_training"])
        self.assertEqual(entry["reason"], "collection_only")
        aid = entry["asset"]["asset_id"]
        for path in ("manifest.json", "split_lock.json"):
            target = root / path
            data = target.read_bytes()
            target.write_bytes(data + b" ")
            self.assertNotEqual(self.scan_dataset()["asset"]["asset_id"], aid)
            target.write_bytes(data)
        target = root / "windows/0000/truth.npz"
        target.write_bytes(target.read_bytes() + b"x")
        self.assertNotEqual(self.scan_dataset()["asset"]["asset_id"], aid)

    def test_provenance_fields_equal_copy_and_original_untouched(self):
        import numpy as np
        from stage2_web.collections import _read_member

        root = dataset(self.ctx, self.key)
        cfg = json.loads((root.parent.parent / "configuration.json").read_bytes())
        json_file(root.parent / "environment/run.json", dict(config=cfg, environment_npz_sha256="123"))
        np.savez(root.parent / "attitude.npz", q=np.array([1, 0, 0, 0]))
        (root / "orbit_export").mkdir()
        (root / "orbit_export/provenance.json").write_bytes(b"ignore")
        before = {p.relative_to(root): digest(p) for p in root.rglob("*") if p.is_file()}
        entry = self.scan_dataset()
        data = (self.ctx.exports / "dataset" / self.key / "provenance.json").read_bytes()
        prov = artifacts.read_provenance(data)
        fields = artifacts.provenance_member_fields(prov)
        expected = _read_member(root, json.loads((root / "manifest.json").read_bytes()), {"source": "workbench"})
        for key in ("source_parent_id", "scenario_id", "spacecraft", "satellite_id", "epoch_utc", "end_utc",
                    "duration_s", "_orbit_keys"):
            self.assertEqual(fields[key], expected[key])
        self.assertEqual(fields["_origins"], [o for o in expected["_origins"] if isinstance(o, str)])
        self.assertTrue(prov["output_fingerprint"].startswith("output:"))
        self.assertEqual(before, {p.relative_to(root): digest(p) for p in root.rglob("*") if p.is_file()})
        other = test_context(self.root.parent / "two")
        key2 = "b" * 32
        shutil.copytree(root.parent.parent, other.store.jobs / key2)
        jp = other.store.jobs / key2 / "job.json"
        json_file(jp, dict(json.loads(jp.read_bytes()), id=key2, name="copy"))
        self.assertEqual(self.scan_dataset(key2, other)["asset"], entry["asset"])
        self.assertEqual((other.exports / "dataset" / key2 / "provenance.json").read_bytes(), data)
        jp = other.store.jobs / key2 / "data/stage3/manifest.json"
        doc = json.loads(jp.read_bytes())
        json_file(jp, dict(doc, source_parent_id="other"))
        conflict = self.scan_dataset(key2, other)
        self.assertTrue(conflict["asset"])
        self.assertEqual(conflict["restrictions"], ["provenance_conflict"])
        self.assertNotEqual(conflict["asset"], entry["asset"])
        key3 = "c" * 32
        dataset(self.ctx, key3, source_parent=None)
        missing = self.scan_dataset(key3)
        self.assertTrue(missing["asset"])
        self.assertEqual(missing["restrictions"], ["provenance_missing"])

    def test_collection_dependencies_and_original_bytes(self):
        keys = [self.key, "b" * 32, "e" * 32]
        children = {}
        for key in keys:
            dataset(self.ctx, key, source_parent=key)
            children[key] = self.scan_dataset(key)
        key = "c" * 32
        path = self.ctx.store.folder / "collections" / key / "manifest.json"
        doc = {"schema": "scenario-collection-v1", "id": key, "name": "Pair", "preview_token": "fixed",
               "members": [dict(id=k, windows=[{"id": 0}], window_s=80, split=s,
                                manifest_sha256=children[k]["summary"]["manifest_sha256"])
                           for k,s in zip(keys, ("TRAIN", "VALID", "TEST"))]}
        def scan(value):
            json_file(path, value)
            rows = artifacts.scan_item(self.ctx, "collection", key)
            self.assertTrue(all(r["via"] == "collection" for r in rows if r["kind"] == "dataset"))
            return next(r for r in rows if r["kind"] == "collection")
        entry = scan(doc)
        self.assertEqual(entry["asset"]["dependencies"], {k: children[k]["asset"]["asset_id"] for k in keys[:2]})
        self.assertTrue(entry["usable_for_training"])
        self.assertEqual(entry["summary"]["mag_gate_no_disturbance_profiles"], ["common"])
        for changed in (dict(doc, preview_token="new"), dict(doc, members=list(reversed(doc["members"]))),
                        dict(doc, members=[dict(doc["members"][0], split="TEST"), doc["members"][1]])):
            self.assertNotEqual(scan(changed)["asset"]["asset_id"], entry["asset"]["asset_id"])
        wrong = dict(doc, members=[dict(doc["members"][0], manifest_sha256="0"*64), doc["members"][1]])
        broken = scan(wrong)
        self.assertIsNone(broken["asset"])
        self.assertEqual(broken["members"][0]["reason"], "source_mismatch")

    def test_generation_trajectory_and_incomplete_jobs(self):
        import numpy as np

        root = dataset(self.ctx, self.key)
        directory = root.parent.parent
        key = "b" * 32
        json_file(directory / "request.json", dict(orbit_source="external", upload_id=key, stage3={"include_in_zip":False}))
        self.assertEqual(artifacts.scan_item(self.ctx, "generation", self.key)[0]["reason"], "missing_dependency")
        self.ctx.store.uploads.mkdir()
        np.save(self.ctx.store.uploads / (key+".npy"), np.zeros((2, 6)))
        items = {i["kind"]: i for i in artifacts.scan_item(self.ctx, "generation", self.key)}
        gen, trajectory = items["generation"], items["trajectory"]
        self.assertEqual(gen["asset"]["dependencies"], {"trajectory": trajectory["asset"]["asset_id"]})
        self.assertTrue(gen["history"]["stage3_published"])
        self.assertFalse(gen["history"]["include_in_zip"])
        for status in ("queued", "running", "failed"):
            json_file(directory / "job.json", dict(id=self.key, name="A", status=status))
            rows = artifacts.scan_item(self.ctx, "generation", self.key)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["status"], status)
            self.assertIsNone(rows[0]["asset"])

    def test_training_models_groups_and_complete_log_rows(self):
        import torch
        from stage2_web import stage9_checkpoints
        from stage2_web.stage9_jobs import TrainingJobs

        root = self.root / "runs"
        jobs_root = self.ctx.store.folder / "stage9"
        web = root / "web_stage9"
        src = {"kind": "dataset", "id": self.key, "label": "A", "profile": "common",
               "manifest_sha256": "a" * 64, "split_sha256": "b"*64, "fingerprint": "c"*64,
               "train_windows": 5, "validation_windows": 2}
        self.ctx.lookup_item = lambda *_: dict(asset=dict(asset_id="d"*64), summary=src)
        cfg_data = {k: src[k] for k in ("profile", "manifest_sha256", "split_sha256")}
        def model(folder, sensor, is_web):
            cfg = dict(dataset=cfg_data, pretrain_updates=1, window_s=80)
            if sensor:
                cfg.update(selected_step=1)
                fn = "pretrain_selected.pt"
                saved = dict(kind="stage9_pretrained_sensor", sensor={"b":torch.ones(1)}, config=cfg,
                             selected_step=1)
            else:
                cfg.update(sensor_nn=False, features=False, joint=False, rounds=1)
                fn = "best.pt"
                saved = dict(sensor=None, gain={"b":torch.zeros(1)}, round=1)
            json_file(folder / "config.json", cfg)
            torch.save(saved, folder / fn)
            if is_web:
                json_file(folder / "web_result.json", dict(best_rms_deg=0.1, best_round=1))
        def job(key, status, **fields):
            data = dict(id=key, name=key, status=status, created_at="2026-01-01T00:00:00Z",
                        request={}, **fields)
            json_file(jobs_root / key / "job.json", data)
            return data
        a,b,group,child,failed,cancelled,active = [str(i)*32 for i in range(1,8)]
        model(web / a, False, True)
        model(web / b, True, True)
        model(root / "archive/sensor", True, False)
        legacy_cfg = root / "archive/sensor/config.json"
        values = json.loads(legacy_cfg.read_bytes())
        values.pop("window_s")
        values["training_source"] = src
        json_file(legacy_cfg, values)
        # Older Split checkpoints sometimes have no selected step; a scoped scan may not read parent summaries.
        legacy_split = root / "archive/old split"
        model(legacy_split, False, False)
        c = json.loads((legacy_split / "config.json").read_bytes())
        c.pop("window_s")
        json_file(legacy_split / "config.json", dict(c, sensor_nn=True))
        torch.save(dict(sensor={}, gain={}, round=1), legacy_split / "best.pt")
        for key, mode in ((a,"raw"),(b,"sensor")):
            job(key, "done", source=src)
            path = jobs_root / key / "job.json"
            json_file(path, dict(json.loads(path.read_bytes()), request=dict(mode=mode, profile="common", features=False)))
        job(failed, "failed", error="학습 중단")
        job(cancelled, "cancelled")
        job(active, "done")
        group_job = dict(id=child, name="child", status="cancelled", group_id=group, method="c2",
                         created_at="2026-01-01T00:00:00Z")
        json_file(jobs_root / "groups" / (group+".json"),
                  dict(id=group, name="group", jobs=[group_job], methods=["c2"], created_at=group_job["created_at"]))
        jobs = TrainingJobs(self.ctx.store, output_root=web)
        self.addCleanup(jobs.close)
        self.ctx.training = jobs
        self.ctx.validate_model = lambda identifier: stage9_checkpoints.get_stage9_run(identifier, recover_width=False).public()
        with patch.object(stage9_checkpoints, "RUNS", root):
            first = artifacts.scan_item(self.ctx, "training", a)[0]
            second = artifacts.scan_item(self.ctx, "training", b)[0]
            self.assertEqual(first["asset"]["schema"], "stage9-split/1")
            self.assertFalse(first["usable_for_training"])
            self.assertEqual(first["history"]["input"]["asset_id"], "d"*64)
            self.assertEqual(first["history"]["selected_round"], 1)
            self.assertEqual(first["history"]["metrics"], {"best_rms_deg":0.1})
            self.assertEqual(second["asset"]["schema"], "stage9-sensor/1")
            self.assertTrue(second["usable_for_training"])
            self.assertEqual(second["history"]["selected_step"], 1)
            self.assertFalse(second["asset"]["dependencies"])
            (web / a / "web_result.json").write_bytes(b"{")
            with self.assertRaises(json.JSONDecodeError):
                artifacts.scan_item(self.ctx, "training", a)
            summary, detail = artifacts.scan_item(self.ctx, "training", group)
            self.assertEqual((summary["history"]["children"], detail["history"]["group_id"]), ([child],group))
            self.assertEqual(detail["history"]["method"], "c2")
            for key, state in ((failed,"failed"), (cancelled,"cancelled")):
                entry = artifacts.scan_item(self.ctx, "training", key)[0]
                self.assertEqual(entry["history"]["status"], state)
                self.assertIsNone(entry["history"]["selected_round"])
                self.assertIsNone(entry["history"]["input"])
            with patch.object(stage9_checkpoints, "_archived_selection", side_effect=AssertionError), \
                    patch.object(stage9_checkpoints, "_training_width", side_effect=AssertionError):
                old = artifacts.scan_item(self.ctx, "stage9_model", "archive/sensor")[0]
                split = artifacts.scan_item(self.ctx, "stage9_model", "archive/old split")[0]
            self.assertIsNone(split["history"]["selected_step"])
            self.assertEqual(old["history"]["split"], {"train_windows":5, "validation_windows":2})
            self.assertEqual(old["history"]["input"]["asset_id"], "d"*64)
            self.assertIsNone(old["history"]["features"])
            self.assertEqual(old["local_id"], "archive/sensor")
            self.assertTrue(old["usable_for_training"])
            self.assertIsNone(old["history"]["created_at"])
            jobs._update(active, status="running")
            (web / active).mkdir()
            (web / active / "training.jsonl").write_bytes(b'{"round":1}\n{"round":2}\n{"round":3')
            ongoing = artifacts.scan_item(self.ctx, "training", active)[0]
            self.assertEqual(ongoing["history"]["last_record"], {"round":2})
