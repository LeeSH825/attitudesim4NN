"""Exercise the same result routes as the browser on independent node servers."""
from contextlib import closing
from hashlib import sha256
from http.client import HTTPConnection
import json

from checks.cluster_harness import CHECK, wait_for
from checks.test_stage1_cluster_e2e import LOCAL
from checks.test_stage3_transfer_e2e import meter
from stage2_web.cluster.errors import MESSAGES
from stage2_web.cluster.result_views import public


def _download(node, path):
    with closing(HTTPConnection(LOCAL, node.port, timeout=15)) as connection:
        connection.request("GET", "/api/cluster/" + path, headers={"Cookie": node.cookie})
        response = connection.getresponse()
        if response.status != 200:
            try:
                return response.status, json.loads(response.read(4096))
            except (ValueError, UnicodeError):
                return response.status, {}
        data = response.read()
        CHECK.assertEqual(len(data), int(response.headers["Content-Length"]))
        CHECK.assertRegex(response.headers["Content-Disposition"], r'^attachment; filename="stage[29]-[0-9a-f]{12}\.(zip|pt)"$')
        return response.status, data


def read_part(node, path, timeout=45):
    binary = path.endswith(("/model", "/download"))
    def fetch():
        status, value = _download(node, path) if binary else node.raw(path)
        if status == 200:
            return (value,)
        error = value if isinstance(value, dict) else {}
        if (status == 409 and error.get("reason") == "result_unavailable"
                and error.get("supply_reason") in ("provider_offline", "no_replica")):
            return None
        reasons = [code for field in ("reason", "supply_reason") if isinstance(code := error.get(field), str)
                   and (code in MESSAGES or code == "protocol_error")]
        CHECK.fail(f"결과 본문 HTTP {status} {' '.join(reasons)}")
    return wait_for("결과 본문 공급", fetch, timeout)[0]


def verify_generation(net, done):
    first, second, third = (net.nodes[i] for i in (1, 2, 3))
    local = done["result"]["local_id"]
    root = second.state / "runtime" / "jobs" / local
    path = "jobs/" + done["job_id"] + "/result"
    zip_bytes = (root / "results.zip").read_bytes()
    expected = public(dict(configuration=json.loads((root / "configuration.json").read_bytes()),
                           request=json.loads((root / "request.json").read_bytes()), configuration_source="configuration.json"))
    for node in (first, third):
        doc = wait_for("결과 공급 등록", lambda: (s if (s := node.ok(path))["assets"][0]["available"] else None), 45)
        CHECK.assertEqual(doc["job"]["events"], done["events"])
        CHECK.assertEqual(read_part(node, path + "/settings"), expected)
        CHECK.assertEqual(read_part(node, path + "/summary"), public(json.loads((root / "summary.json").read_bytes())))
        CHECK.assertEqual(sha256(read_part(node, path + "/download")).digest(), sha256(zip_bytes).digest())

    marker = first.root / "block-port"
    marker.write_text(str(second.ok("provider")["port"]), encoding="ascii")
    try:
        code, error = first.raw(path + "/settings")
        CHECK.assertEqual((code, error["reason"], error["supply_reason"]), (409, "result_unavailable", "provider_unreachable"))
        view = first.ok(path)
        CHECK.assertEqual(view["job"]["events"], done["events"])
        CHECK.assertEqual(view["assets"][0]["reason"], "provider_unreachable")
        CHECK.assertEqual(read_part(third, path + "/download"), zip_bytes)
    finally:
        marker.unlink()
    net.report.setdefault("generation_result_views", []).append(dict(job_id=done["job_id"],
        asset_id=done["result"]["assets"]["generation_result"], zip_sha256=sha256(zip_bytes).hexdigest(),
        readers=[1, 3], blocked_reader=1, block_reason="provider_unreachable", unaffected_reader=3))


def verify_group(net, done):
    first, third = net.nodes[1], net.nodes[3]
    path = "jobs/" + done["job_id"] + "/result"
    children = done["result"]["children"]
    def published():
        assets = first.ok(path)["assets"]
        return assets if len(assets) == 2 * len(children) and all(a["available"] for a in assets) else None
    assets = wait_for("그룹 자식 모델과 곡선", published, 60)
    observations = []
    for child in children:
        key = child["local_id"]
        model = next(a for a in assets if a["local_id"] == key and a["kind"] == "training_result")
        curve = next(a for a in assets if a["local_id"] == key and a["kind"] == "training_curve")
        CHECK.assertEqual(model["asset_id"], child["result_asset_id"])
        CHECK.assertEqual(sha256(read_part(first, path + "/" + key + "/model", timeout=60)).hexdigest(), child["checkpoint_sha256"])
        exported = json.loads((third.cluster / "exports/training_curve" / key / "curve.json").read_bytes())
        CHECK.assertTrue(exported["validation"] or exported["pretrain"])
        CHECK.assertEqual(read_part(first, path + "/" + key + "/curve", timeout=60), exported)
        observations.append(dict(local_id=key, method=child["method"], model=model["asset_id"],
                                 curve=curve["asset_id"], sha256=child["checkpoint_sha256"]))
    net.report.setdefault("training_result_views", []).append(dict(job_id=done["job_id"], children=observations))


def verify_training(net, done):
    first, third = net.nodes[1], net.nodes[3]
    local = done["result"]["local_id"]
    path = "jobs/" + done["job_id"] + "/result"
    assets = wait_for("모델과 곡선 게시", lambda: (a if len(a := first.ok(path)["assets"]) == 2
                                                and all(s["available"] for s in a) else None), 60)
    result_dir = third.state / "runs" / "web_stage9" / local
    checkpoint = result_dir / "best.pt"
    CHECK.assertEqual(sha256(read_part(first, path + "/model")).hexdigest(), sha256(checkpoint.read_bytes()).hexdigest())
    CHECK.assertEqual(read_part(first, path + "/config"), public({
        k: json.loads((result_dir / (k + ".json")).read_bytes()) for k in ("config", "web_result")}))
    curve = json.loads((third.cluster / "exports" / "training_curve" / local / "curve.json").read_bytes())
    CHECK.assertTrue(curve["training"] and curve["validation"])
    CHECK.assertEqual(read_part(first, path + "/curve"), curve)
    before = meter(third, "received", "view")
    CHECK.assertEqual(read_part(third, path + "/model"), checkpoint.read_bytes())
    CHECK.assertEqual(read_part(third, path + "/curve"), curve)
    CHECK.assertEqual(meter(third, "received", "view"), before)
    CHECK.assertEqual({s["kind"] for s in assets}, {"training_result", "training_curve"})
