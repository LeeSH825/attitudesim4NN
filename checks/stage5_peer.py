"""Independent file, split and numerical oracles used by both harness modes."""
from hashlib import sha256
import json
import math
from pathlib import Path
from collections import Counter, defaultdict
from types import SimpleNamespace
import re
import secrets
import shutil
import struct

from checks.cluster_harness import BUDGET, CHECK, PROFILE, PROJECT, canonical, completed, lines, meter, network, read, wait_for
from checks.stage0_runtime import safe_state
from checks.stage5_fault_e2e import starts as training_starts
from checks.test_stage4_jobs_e2e import short_generation, starts


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def observed_dataset_oracle(net, node, member):
    """Save the original window-to-file mapping and count the oracle's actual file reads."""
    from checks.test_stage2_inventory_e2e import dataset_oracle
    directory = node.state / "runtime/jobs" / member / "data/stage3"
    provenance = node.cluster / "exports/dataset" / member / "provenance.json"
    reads = Counter()
    windows = {}
    def observe(path, data):
        if path.is_relative_to(directory):
            name = path.relative_to(directory).as_posix()
        elif path == provenance:
            name = "orbit_export/provenance.json"
        else:
            return
        reads[name] += 1
        if name == "manifest.json" and not windows:
            for row in json.loads(data)["records"]:
                idx = row["id"]
                for field in ("truth", "field"):
                    if field in row:
                        windows[row[field]] = idx
                for profile in row.get("profiles", {}).values():
                    windows[profile if isinstance(profile, str) else profile["path"]] = idx
                windows[row.get("receipt", f"windows/{idx:04d}/receipt.json")] = idx

    class ObservedPath(type(node.state)):
        def read_bytes(self):
            data = super().read_bytes()
            observe(self, data)
            return data

    observed = SimpleNamespace(state=ObservedPath(node.state), cluster=ObservedPath(node.cluster))
    aid, wire = dataset_oracle(observed, member)
    net.file_origins[aid] = (member, windows, reads)
    return aid, wire


def test_windows_oracle(node, kind, key, splits):
    """Build the fixture's expected transfer bytes from its original TEST windows."""
    paths = {}
    selected = defaultdict(list)
    for (member, window), split in splits.items():
        if split == "TEST":
            selected[member or key].append(window)
    if kind == "collection":
        paths["collection.json"] = node.state / "runtime/collections" / key / "manifest.json"
    for member, windows in selected.items():
        root = node.state / "runtime/jobs" / member / "data/stage3"
        prefix = f"members/{member}/" if kind == "collection" else ""
        for name in ("manifest.json", "split_lock.json", "profiles.json", "protocol.json"):
            if (root / name).is_file():
                paths[prefix + name] = root / name
        for index in windows:
            for file in (root / "windows" / f"{index:04d}").iterdir():
                if file.is_file():
                    paths[prefix + file.relative_to(root).as_posix()] = file
    files = [dict(path=name, bytes=file.stat().st_size, sha256=digest(file)) for name, file in sorted(paths.items())]
    manifest = dict(format="orbit-studio-asset/1", kind="test_windows", schema=f"orbit-studio-test-windows-{kind}/1",
                    files=files, dependencies={})
    return sha256(canonical(manifest)).hexdigest(), files


def report_test_reads(net, aid, copy_reads):
    """Join operation observations to the pre-transfer split using the original member and window."""
    phases = ("provider_payload", "received_hash", "cache_validation", "source_oracle", "copy_oracle")
    totals = {phase: Counter(file_reads=0, read_calls=0) for phase in phases}
    records = defaultdict(lambda: Counter(file_reads=0, read_calls=0))
    original = net.splits[aid]
    for asset in net.oracles[aid]:
        if asset not in net.file_origins:
            continue
        member, windows, source_reads = net.file_origins[asset]
        split_member = None if net.fixture == "single" else member
        forbidden = {name for name, window in windows.items()
                     if original.get((split_member, window)) == "TEST"}
        advertised = {entry["path"] for entry in net.oracles[aid][asset]}
        CHECK.assertFalse(forbidden & advertised, "전송 자산에 TEST 창 파일이 있습니다.")
        for name in forbidden:
            for phase, count in (("source_oracle", source_reads[name]),
                                 ("copy_oracle", copy_reads[asset, name])):
                if count:
                    records[phase, asset, member, windows[name], name].update(file_reads=count, read_calls=count)
        for number in (3, 5):
            for event in lines(net.nodes[number].root / "copy-reads.jsonl"):
                name = event["path"]
                if event["asset_id"] == asset and name in forbidden:
                    records[event["phase"], asset, member, windows[name], name].update(
                        file_reads=1, read_calls=event["reads"])
    rows = []
    for (phase, asset, member, window, name), counts in records.items():
        totals[phase].update(counts)
        rows.append(dict(phase=phase, asset_id=asset, source_dataset=member, source_window_id=window,
                         file=name, **counts))
    CHECK.assertFalse(rows, rows)
    return dict(totals=totals, files=rows)


def view_history(net, node, kind, keys):
    rows = [row for row in net.catalog(node,kind) if row["local_id"] in keys]
    return sorted([(r["origin_node_id"],r["local_id"],r["status"],r.get("selected_round"),r.get("result_asset_id"))
                   for r in rows], key=lambda x:x[1])


def remote_generation(net):
    first, second, third = (net.nodes[i] for i in (1,2,3))
    body = dict(kind="generate",request_id=secrets.token_hex(16),target_node_id=net.ids[2],
                params=dict(name="생성 이력",document=short_generation()))
    job = first.ok("jobs",body)["job_id"]
    CHECK.assertEqual(first.ok("jobs",body)["job_id"],job)
    done = net.finish(first,job)
    local = done["result"]["local_id"]
    generated = starts(second)
    CHECK.assertEqual(generated,[local])
    CHECK.assertEqual(len(done["attempts"]),1)
    net.report.setdefault("submission_replay",[]).append(dict(kind="generate",submitted=2,
                          request_id=done["request_id"],job_id=job,attempts=len(done["attempts"]),starts=generated))
    for node in (first,third):
        CHECK.assertEqual(node.ok("jobs/"+job)["result"],done["result"])
        history = wait_for("생성 이력 게시", lambda:view_history(net,node,"generation",{local}),60)
        CHECK.assertEqual(history[0][-1],done["result"]["assets"]["generation_result"])
    from checks.stage6_results import verify_generation
    verify_generation(net, done)
    return done


def snapshot(net, node, run_id):
    directory = node.state / "runs/web_stage9" / run_id
    cfg = read(directory / "config.json")
    result = read(directory / "web_result.json")
    numbers = {k:result.get(k) for k in ("selected_step","rounds","best_round","best_rms_deg")}
    numbers["validation"] = [(r["round"],r["mean_rms_deg"]) for r in lines(directory/"validation.jsonl")]
    numbers["pretrain"] = [r["validation"] for r in lines(directory/"pretrain.jsonl") if "validation" in r]
    file = "best.pt" if "sensor_nn" in cfg else "pretrain_selected.pt"
    sha = digest(directory/file)
    if file == "best.pt":
        CHECK.assertIn(numbers["best_round"], [index for index, _ in numbers["validation"]])
        CHECK.assertTrue(math.isfinite(numbers["best_rms_deg"]))
        CHECK.assertTrue(all(math.isfinite(rms) for _, rms in numbers["validation"]))
    else:
        CHECK.assertIn(numbers["selected_step"], [row["step"] for row in numbers["pretrain"]])
        CHECK.assertTrue(all(math.isfinite(row["value"]) for row in numbers["pretrain"]))
    if result.get("checkpoint_sha256"):
        CHECK.assertEqual(result["checkpoint_sha256"],sha)
    net.report.setdefault("models",[]).append(dict(node=node.number,local_id=run_id,config_sha256=digest(directory/"config.json"),
        selected_sha256=sha,web_result_sha256=digest(directory/"web_result.json"),inputs=cfg["dataset"],threads=cfg.get("threads"),
        thread_environment=cfg.get("blas_thread_env"),numbers=numbers))
    return cfg, numbers, sha


def compare(actual, expected):
    if isinstance(expected,float):
        CHECK.assertTrue(math.isfinite(actual))
        CHECK.assertEqual(struct.pack(">d",actual),struct.pack(">d",expected))
    elif isinstance(expected,dict):
        CHECK.assertEqual(actual.keys(),expected.keys())
        for key in actual:
            compare(actual[key],expected[key])
    elif isinstance(expected,(list,tuple)):
        CHECK.assertEqual(len(actual),len(expected))
        for a,e in zip(actual,expected):
            compare(a,e)
    else:
        CHECK.assertEqual(actual,expected)


def check_splits(net, aid, control=False):
    node = net.nodes[3]
    access = lines(node.root / "access.jsonl")
    denied = lines(node.root / "denied.jsonl")
    consumed = lines(node.root / "consumed.jsonl")
    original = net.splits[aid]
    CHECK.assertTrue(lines(node.root/"projection.jsonl"))
    violations = []
    for row in access:
        CHECK.assertEqual(row["asset_id"],aid)
        key = row["member"],row["window"]
        expected = "VALID" if row["purpose"]=="validation" else "TRAIN"
        if original.get(key) != expected:
            violations.append(dict(member=key[0],window=key[1],original=original.get(key),entry=row["entry"]))
    if control and net.fixture=="single":
        attempted = [v for v in violations if v["entry"]=="window"]
        CHECK.assertEqual([(v["original"],v["window"]) for v in attempted],[("GUARD",5)])
        CHECK.assertEqual(len([e for e in denied if e["entry"]=="window" and e["window"]==5]),1)
    elif control:
        projected = lines(node.root / "projection.jsonl")
        CHECK.assertTrue(any(r.get("split") == "TEST" for r in projected))
        CHECK.assertFalse(access)
        CHECK.assertFalse(consumed)
    else:
        CHECK.assertEqual(violations,[])
        CHECK.assertTrue(any(original.get((r["member"],r["window"]))=="TRAIN" for r in consumed))
        CHECK.assertTrue(any(r["purpose"]=="validation" and original.get((r["member"],r["window"]))=="VALID"
                             for r in consumed))
        CHECK.assertTrue(any(r["purpose"]=="optimization" for r in access))
    net.report.setdefault("split_checks",[]).append(dict(fixture=net.fixture, control=control,
               loader_entries=len(access),actual_reads=len(consumed),violations=violations,denied=len(denied)))


def control_run(mode, fixture, seed, report):
    with network(mode,fixture,seed,report) as net:
        aid = net.prepare_input()
        third = net.nodes[3]
        (third.root / ("call-guard" if fixture=="single" else "remap-test")).touch()
        job = third.ok("jobs", net.body("train_single", aid))["job_id"]
        net.finish(third, job, expected="failed" if fixture == "collection" else "succeeded")
        check_splits(net, aid, True)


def local_reference(net, aid):
    fifth = net.nodes[5]
    kind,key = net.sources[aid]
    common = dict(BUDGET,source_kind=kind,source_id=key,profile=PROFILE)
    ids = {}
    for path, params in (("jobs",dict(common,mode="raw",features=False)),("groups",dict(common,methods=["c4","c5"]))):
        path = "/api/stage9/" + path
        local = fifth.ok(path,params)["id"]
        try:
            entry = completed(fifth,path+"/"+local)
        except AssertionError as exc:
            if not path.endswith("/groups"):
                raise
            from checks.test_stage2_inventory_e2e import failure_evidence
            failures = []
            for child in fifth.ok(path+"/"+local).get("jobs",[]):
                if child["status"]=="failed":
                    log = fifth.state/"runtime/stage9"/child["id"]/"worker.log"
                    tail = log.read_bytes()[-16384:].decode("utf-8","replace") if log.exists() else ""
                    failures.append((child["method"],failure_evidence(child.get("error",""),tail)))
            raise AssertionError(f"{exc} · 자식 {failures}") from None
        if "jobs" in entry:
            ids.update({j["method"]:j["id"] for j in entry["jobs"]})
        else:
            ids["single"] = local
    return {role:snapshot(net,fifth,local)[1] for role,local in ids.items()}, ids


def check_copy(net, aid):
    first,third,fifth = (net.nodes[i] for i in (1,3,5))
    files = net.oracles[aid]
    total = sum(r["bytes"] for entries in files.values() for r in entries)
    sent, received = meter(fifth,"sent"),meter(third,"received")
    CHECK.assertEqual((sent,received,meter(first,"sent"),meter(first,"received")),(total,total,0,0))
    cache = Path(third.ok("status")["cache_dir"]) / "objects"
    oracle_reads = Counter()
    for asset,entries in files.items():
        for row in entries:
            CHECK.assertEqual(digest(cache/asset/row["path"]),row["sha256"])
            oracle_reads[asset, row["path"]] += 1
    report = dict(direction="5→3",sent=sent,received=received,expected=total,coordinator_payload=0)
    if net.fixture=="collection":
        saved = read(cache/aid/"manifest.json")
        CHECK.assertTrue(any(m["split"]=="TEST" for m in saved["members"]))
    report["test_file_reads"] = report_test_reads(net, aid, oracle_reads)
    net.report.setdefault("transfers",[]).append(report)


def peer_train(mode, fixture, seed, report):
    with network(mode,fixture,seed,report) as net:
        first, second, third, fifth = (net.nodes[i] for i in (1,2,3,5))
        aid = net.prepare_input()
        baseline, source_jobs = local_reference(net,aid)
        # Share exactly one of the existing training records. The others are negative controls.
        local = source_jobs["c2"]
        net.shares.append(dict(scope="training",local_id=local))
        fifth.ok("shares",{"selected":net.shares})
        fifth.ok("rescan",{})
        for node in (first,second,third):
            history = wait_for("선택한 학습 이력",lambda:view_history(net,node,"training",set(source_jobs.values())),90)
            CHECK.assertEqual([(r[0],r[1]) for r in history],[(net.ids[5],local)])
            item = next(a for a in net.catalog(node,net.sources[aid][0]) if a["asset_id"]==aid)
            CHECK.assertTrue(any(a["origin_node_id"]==net.ids[5] for a in item["aliases"]))
        CHECK.assertEqual(meter(third,"received"),0)
        remote_generation(net)
        body = net.body("train_group",aid)
        gate = third.root/"hold-training-input"
        gate.touch()
        accepted = third.ok("jobs",body)
        jid = accepted["job_id"]
        CHECK.assertEqual(third.ok("jobs",body)["job_id"],jid)
        try:
            wait_for("입력 전송 대기",lambda:any(e.get("phase")=="input_transfer" for e in third.ok("jobs/"+jid)["events"]),120)
            CHECK.assertEqual(training_starts(third),[])
            CHECK.assertFalse((Path(third.ok("status")["cache_dir"])/"objects"/aid).exists())
        finally:
            gate.unlink(missing_ok=True)
        detail = net.finish(third,jid)
        states = ["queued"]
        for e in detail["events"]:
            state = "preparing" if e["state"]=="accepted" else e["state"]
            if state != states[-1]:
                states.append(state)
        CHECK.assertEqual(states,["queued","preparing","running","publishing","succeeded"])
        group = detail["result"]
        rows = {r["method"]:r for r in group["children"]}
        CHECK.assertEqual(list(rows),["c2","c4","c5"])
        CHECK.assertEqual([r["local_id"] for r in training_starts(third)],[r["local_id"] for r in rows.values()])
        for tag,r in rows.items():
            cfg,numbers,sha = snapshot(net,third,r["local_id"])
            CHECK.assertEqual(sha,r["checkpoint_sha256"])
            CHECK.assertTrue(r["result_asset_id"])
            compare(numbers,baseline[tag])
            if tag!="c2":
                CHECK.assertEqual((r["depends_on"],cfg["pretrained_sha256"]),(rows["c2"]["local_id"],rows["c2"]["checkpoint_sha256"]))
                CHECK.assertEqual((cfg["joint"],cfg["features"],cfg["sensor_nn"]),(False,tag=="c5",True))
        CHECK.assertTrue(rows["c2"]["dependency_only"])
        from checks.stage6_results import verify_group
        verify_group(net, detail)
        groups = [g["id"] for g in third.ok("/api/stage9/groups")["groups"]]
        CHECK.assertEqual(groups,[group["local_id"]])
        CHECK.assertEqual(len(detail["attempts"]),1)
        report["submission_replay"].append(dict(kind="train_group",submitted=2,request_id=body["request_id"],
                                  job_id=jid,attempts=len(detail["attempts"]),groups=groups,
                                  starts=[r["local_id"] for r in training_starts(third)]))
        check_copy(net,aid)
        check_splits(net,aid)
        for node in (first,second,third,fifth):
            CHECK.assertEqual(node.ok("jobs/"+jid)["result"],group)
        keys = {group["local_id"], *(r["local_id"] for r in rows.values())}
        histories = []
        for node in (first,second,third,fifth):
            histories.append(wait_for("그룹·자식 이력",lambda: (r if len(r:=view_history(net,node,"training",keys))==4 else None),90))
        CHECK.assertEqual(histories,[histories[0]]*4)
        before = meter(fifth,"sent")
        again = third.ok("jobs",dict(body,request_id=secrets.token_hex(16)))["job_id"]
        other = net.finish(third,again)
        CHECK.assertNotEqual(other["result"]["local_id"],group["local_id"])
        CHECK.assertEqual(meter(fifth,"sent"),before)
        CHECK.assertTrue(any(r["state"]=="local" and r["asset_id"]==aid for r in third.ok("transfers")["requests"]))
        before_raw = meter(fifth,"sent"), meter(third,"sent"), meter(second,"received")
        raw = first.ok("jobs",net.body("train_single",aid,target=2))["job_id"]
        raw_id = net.finish(first,raw)["result"]["local_id"]
        expected_bytes = sum(r["bytes"] for entries in net.oracles[aid].values() for r in entries)
        CHECK.assertEqual((meter(fifth,"sent")-before_raw[0], meter(third,"sent")-before_raw[1],
                           meter(second,"received")-before_raw[2]), (expected_bytes, 0, expected_bytes))
        report.setdefault("transfers",[]).append(dict(direction="5→2",sent=expected_bytes,received=expected_bytes))
        _, numbers, _ = snapshot(net,second,raw_id)
        compare(numbers,baseline["single"])
        if fixture=="single" and mode=="real":
            old = read(PROJECT/"checks/fixtures/stage0_local_baseline.json")["snapshot"]
            src = next(a for a in net.catalog(fifth,"dataset") if a["asset_id"]==aid)["aliases"][0]["summary"]
            hashes = ("manifest_sha256","split_sha256")
            matches = all(src[k] == old["dataset"][k] for k in hashes)
            report["stage0_comparison"] = dict(
                compared=matches, actual={k:src[k] for k in hashes},
                expected={k:old["dataset"][k] for k in hashes},
                reason=None if matches else "input_digest_mismatch")
            if matches:
                for tag, observed in baseline.items():
                    marker = old["training"][tag]["web_result"]["content"]
                    compare({k:observed[k] for k in ("selected_step","rounds","best_round","best_rms_deg")},
                            {k:marker.get(k) for k in ("selected_step","rounds","best_round","best_rms_deg")})
        # Receive the split result independently, then use the source node's sensor
        # on a node with a deliberately colliding, locally produced run directory.
        model = rows["c4"]
        start_model = meter(third,"sent"), meter(first,"received")
        req = first.ok("transfers",{"asset_id":model["result_asset_id"]})["request_id"]
        def transferred():
            row = next(r for r in first.ok("transfers")["requests"] if r["request_id"]==req)
            CHECK.assertNotEqual(row["state"],"failed",row.get("reason"))
            return row["state"]=="verified"
        wait_for("선택 Split 전송",transferred,120)
        observation = wait_for("캐시 체크포인트 검사",lambda:next((e for e in lines(first.root/"model-inspection.jsonl")
                               if e["asset_id"]==model["result_asset_id"]),None),60)
        CHECK.assertEqual((observation.get("kind"),observation.get("cache_file"),observation.get("checkpoint_sha256")),
                          ("split", True, model["checkpoint_sha256"]))
        report.setdefault("model_inspections",[]).append(observation)
        cache = Path(first.ok("status")["cache_dir"])/"objects"/model["result_asset_id"]
        CHECK.assertEqual({p.name for p in cache.iterdir()}, {"config.json","best.pt","web_result.json"})
        CHECK.assertFalse(list((first.state/"runtime/stage9").glob("*/job.json")))
        CHECK.assertFalse(list((first.state/"runs/web_stage9").glob("*/config.json")))
        def model_copy(ref, recipient, destination):
            files = []
            for p in sorted(destination.iterdir()):
                original = third.state/"runs/web_stage9"/ref["local_id"]/p.name
                size = original.stat().st_size
                expected, actual = digest(original), digest(p)
                CHECK.assertEqual((p.stat().st_size,actual),(size,expected))
                files.append(dict(path=p.name,bytes=size,expected_sha256=expected,sha256=actual))
            return dict(direction=f"3→{recipient}",asset_id=ref["result_asset_id"],files=files)
        split_copy = model_copy(model,1,cache)
        split_copy.update(sent=meter(third,"sent")-start_model[0],received=meter(first,"received")-start_model[1])
        expected_size = sum(f["bytes"] for f in split_copy["files"])
        CHECK.assertEqual((split_copy["sent"],split_copy["received"]),(expected_size,expected_size))
        report["transfers"].append(split_copy)
        sensor = rows["c2"]
        local_sensor = second.ok("/api/stage9/jobs",dict(BUDGET,pretrain_updates=2,source_kind=net.sources[aid][0],source_id="asset:"+aid,
                                 mode="sensor",features=False,profile=PROFILE))["id"]
        completed(second,"/api/stage9/jobs/"+local_sensor)
        out = safe_state(second.state/"runs/web_stage9")
        for run in (local_sensor, sensor["local_id"]):
            CHECK.assertIsNotNone(re.fullmatch("[0-9a-f]{32}",run))
            CHECK.assertEqual(safe_state(out/run).parent,out)
        shutil.copytree(out/local_sensor,out/sensor["local_id"])
        CHECK.assertNotEqual(digest(out/sensor["local_id"]/"pretrain_selected.pt"),sensor["checkpoint_sha256"])
        model_ref = dict(asset_id=sensor["result_asset_id"],sha256=sensor["checkpoint_sha256"])
        start_sensor = meter(third,"sent"), meter(second,"received")
        frozen = first.ok("jobs",net.body("train_single",aid,target=2,mode="frozen",pretrained=model_ref))["job_id"]
        final = net.finish(first,frozen)["result"]
        worker = read(second.state/"runtime/stage9"/final["local_id"]/"worker.json")
        expected_file = Path(second.ok("status")["cache_dir"])/"objects"/model_ref["asset_id"]/"pretrain_selected.pt"
        CHECK.assertEqual(Path(worker["pretrained_path"]),expected_file)
        CHECK.assertEqual(digest(expected_file),model_ref["sha256"])
        sensor_copy = model_copy(sensor,2,expected_file.parent)
        sensor_copy.update(sent=meter(third,"sent")-start_sensor[0],received=meter(second,"received")-start_sensor[1])
        expected_size = sum(f["bytes"] for f in sensor_copy["files"])
        CHECK.assertEqual((sensor_copy["sent"],sensor_copy["received"]),(expected_size,expected_size))
        report["transfers"].append(sensor_copy)
        CHECK.assertEqual(read(out/final["local_id"]/"config.json")["pretrained_sha256"],model_ref["sha256"])
        CHECK.assertEqual(digest(out/final["local_id"]/"best.pt"),final["run"]["checkpoint_sha256"])
