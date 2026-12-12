from contextlib import nullcontext
from hashlib import sha256
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from checks.batch_fixtures import isolated_layout
from stage2_web import heldout_evaluation as heldout, test_arrays
from stage2_web.cluster import imports
from stage2_web.runs import read_json, write_json


class RemoteTestArrays(unittest.TestCase):
    def setUp(self):
        self.layout = self.enterContext(isolated_layout())
        self.store = SimpleNamespace(layout=self.layout)
        self.ident = "a" * 32
        self.folder = self.layout.runtime / "test-evaluations" / self.ident
        self.folder.mkdir(parents=True)
        run_id = "cluster/" + "b" * 32
        self.marker = self.layout.runs / run_id / "test-evaluation.json"
        self.marker.parent.mkdir(parents=True)
        self.remote = self.layout.state / "arrays"
        self.remote.mkdir()
        payload = b"verified-output"
        (self.remote / "attitude.npz").write_bytes(payload)
        self.deps = {"test_evaluation_result": "e" * 64}
        self.result = dict(id=self.ident, state="complete", split="TEST", source_kind="dataset",
                           local_run_id=run_id, summary_asset_id=self.deps["test_evaluation_result"],
                           checkpoint_sha256="f" * 64, evaluated_by={"node_id": "worker"},
                           members=[dict(directory=".", output_sha256={"attitude.npz": sha256(payload).hexdigest()})],
                           arrays=dict(state="remote", node_id="worker"))
        write_json(self.folder / "result.json", self.result)
        write_json(self.marker, self.result)
        lease = lambda *_, **kwargs: nullcontext((self.remote, {"source": "cluster_cache"}, self.deps))
        self.runtime = SimpleNamespace(store=self.store, cache=SimpleNamespace(lease=lease),
            action=lambda *_: dict(nodes=[dict(node_id="worker", label="합성 노드")]))
        self.lookup = self.enterContext(patch.object(imports, "_latest_evaluation", return_value="d" * 64))
        self.bring = self.enterContext(patch.object(imports, "_bring", return_value=dict(state="imported")))

    def check_state(self, state):
        doc = read_json(self.folder / "result.json")
        marker = read_json(self.marker)
        self.assertEqual(doc["state"], "complete")
        self.assertEqual(marker["state"], "complete")
        self.assertEqual(doc["arrays"], marker["arrays"])
        self.assertEqual(doc["arrays"]["state"], state)
        self.assertEqual(dict(doc, arrays=self.result["arrays"]), self.result)
        return doc["arrays"]

    def test_fetch_and_skip_local(self):
        with self.assertRaisesRegex(ValueError, "먼저 가져오세요"):
            heldout.test_arrays_folder(self.store, self.ident)
        fetched = test_arrays.fetch_arrays(self.runtime, {"all": True})
        self.assertEqual(fetched["items"], [dict(id=self.ident, state="available", arrays={"state": "local"})])
        self.assertEqual(heldout.test_arrays_folder(self.store, self.ident), self.folder)
        self.assertEqual((self.folder / "attitude.npz").read_bytes(), (self.remote / "attitude.npz").read_bytes())
        self.check_state("local")
        self.lookup.assert_called_once_with(self.runtime, self.deps["test_evaluation_result"], "test_evaluation_arrays")
        self.bring.reset_mock()
        self.lookup.reset_mock()
        self.assertEqual(test_arrays.fetch_arrays(self.runtime, {"all": True})["items"], [])
        self.assertEqual(test_arrays.fetch_arrays(self.runtime, {"id": self.ident})["state"], "available")
        self.bring.assert_not_called()
        self.lookup.assert_not_called()

    def test_array_hash_and_file_set_rejection(self):
        for problem in ("extra", "changed", "missing"):
            with self.subTest(problem=problem):
                extra = self.remote / "sensor.npz"
                if problem == "extra":
                    extra.write_bytes(b"extra")
                elif problem == "changed":
                    (self.remote / "attitude.npz").write_bytes(b"changed")
                else:
                    (self.remote / "attitude.npz").unlink()
                fetched = test_arrays.fetch_arrays(self.runtime, {"id": self.ident})
                self.assertEqual(fetched["state"], "rejected")
                self.assertIn("SHA-256", self.check_state("rejected")["detail"])
                self.assertEqual(list(self.folder.iterdir()), [self.folder / "result.json"])
                extra.unlink(missing_ok=True)

    def test_offline_then_progress(self):
        for reason in ("no_provider", "provider_unreachable"):
            self.bring.return_value = dict(state="transferring", reason=reason)
            fetched = test_arrays.fetch_arrays(self.runtime, {"id": self.ident})
            self.assertEqual(fetched["state"], "unavailable")
            self.assertEqual(self.check_state("remote")["detail"], "그래프 자료가 있는 노드(합성 노드)가 꺼져 있습니다")
        self.bring.return_value = dict(state="transferring", received_bytes=4, total_bytes=15)
        self.assertEqual(test_arrays.fetch_arrays(self.runtime, {"id": self.ident})["received_bytes"], 4)
        self.bring.return_value = dict(state="imported")
        self.assertEqual(test_arrays.fetch_arrays(self.runtime, {"id": self.ident})["state"], "available")
        self.check_state("local")

    def test_publication_failure_restores_summary_for_retry(self):
        publish = test_arrays._publish_output

        def interrupted(source, target):
            if target == self.folder:
                raise PermissionError
            publish(source, target)

        with patch.object(test_arrays, "_publish_output", side_effect=interrupted):
            fetched = test_arrays.fetch_arrays(self.runtime, {"id": self.ident})
        self.assertEqual(fetched["state"], "unavailable")
        self.check_state("remote")
        self.assertEqual(list(self.folder.iterdir()), [self.folder / "result.json"])
        fetched = test_arrays.fetch_arrays(self.runtime, {"id": self.ident})
        self.assertEqual(fetched["state"], "available")
        self.check_state("local")
