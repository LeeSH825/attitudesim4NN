"""실제 로컬 워커의 기준선을 기록하고 구조·파일 관계 또는 같은 PC의 수치를 비교한다."""

import argparse
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
from time import monotonic
from zipfile import ZipFile

from .stage0_runtime import live_server, new_state, safe_state, training_generation_payload


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "checks" / "fixtures" / "stage0_local_baseline.json"
PROFILE = "MTI2_COMMON_SPEC"
REQUEST_ID = "041c4c5a" * 4
SPLITS = dict(train=list(range(5)), guard=[5, 8], valid=[6, 7], validation_selection_ids=[6, 7], test=[9])


def equal(label, actual, expected):
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"{label} 값이 기대값과 다릅니다.")


def pick(value, *names):
    return {key: value[key] for key in names}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def source_fingerprint(manifest_sha, split_sha):
    canonical = json.dumps([manifest_sha, split_sha], separators=(",", ":"))
    return sha256(canonical.encode()).hexdigest()


def normalized(value, aliases, state):
    """동적 ID와 로컬 경로만 바꾼다. 시나리오 입력 UTC는 비교 대상이다."""
    if isinstance(value, dict):
        return {key: normalized(item, aliases, state) for key, item in value.items()}
    if isinstance(value, list):
        return [normalized(item, aliases, state) for item in value]
    if isinstance(value, str):
        if PureWindowsPath(value).is_absolute() or Path(value).is_absolute():
            path = Path(value).resolve()
            for base, label in ((state, "<STATE>"), (ROOT, "<PROJECT>")):
                if path.is_relative_to(base):
                    value = label + "/" + path.relative_to(base).as_posix()
                    break
            else:
                raise ValueError("기준선에 예상하지 않은 절대 경로가 있습니다.")
        for original, role in aliases.items():
            value = value.replace(original, role)
    return value


def dataset_record(directory):
    from srcs.configs.stage3 import RECEIPTS_PATH

    root = directory / "data" / "stage3"
    manifest = read(root / "manifest.json")
    lock = read(root / "split_lock.json")
    protocol = read(root / "protocol.json")
    split_sha = digest(root / "split_lock.json")
    equal("manifest READY", manifest["status"], "READY")
    equal("manifest split SHA", manifest["split_sha256"], split_sha)
    equal("manifest protocol SHA", manifest["protocol_sha256"], digest(root / "protocol.json"))
    equal("비콘 CSV SHA", lock["timestamp_file_sha256"], digest(RECEIPTS_PATH))
    equal("창 ID 분할", pick(lock, *SPLITS), SPLITS)
    ids = []
    for row in manifest["records"]:
        ids.append(row["id"])
        for field in ("truth", "field"):
            equal(field + " SHA", row[field + "_sha256"], digest(root / row[field]))
        sensor = row["profiles"][PROFILE]
        equal("센서 SHA", sensor["sha256"], digest(root / sensor["path"]))
    equal("실제 창 ID", ids, SPLITS["train"] + SPLITS["valid"] + SPLITS["test"])
    equal("gyro 표본율", protocol["gyro_rate_hz"], 10)
    equal("mag 표본율", protocol["mag_rate_hz"], 1)
    return dict(manifest_sha256=digest(root / "manifest.json"), split_sha256=split_sha,
                splits=pick(lock, *SPLITS), saved_windows=ids, receipts_sha256=lock["timestamp_file_sha256"],
                **pick(protocol, "gyro_rate_hz", "mag_rate_hz"))


def training_record(state, role, job, source):
    key = job["id"]
    directory = state / "runs" / "web_stage9" / key
    worker = read(state / "runtime" / "stage9" / key / "worker.json")
    marker = read(directory / "web_result.json")
    config = read(directory / "config.json")
    equal(f"{role} 완료", job["status"], "done")
    equal(f"{role} 완료 표식", marker, job["result"])
    equal(f"{role} 실행 요청", worker["request"], job["request"])
    for location in (job["source"], worker["source"], config["training_source"]):
        equal(f"{role} 학습 소스", location, source)
    equal(f"{role} config dataset", config["dataset"],
          dict(profile=PROFILE, **pick(source, "manifest_sha256", "split_sha256")))
    equal(f"{role} 선택 단계", config["selected_step"], marker["selected_step"])
    equal(f"{role} 사전학습 횟수", config["pretrain_updates"], marker["pretrain_updates"])
    if role != "c2":
        # best_round와 best_rms_deg는 config가 아니라 검증 로그 및 완료 표식에 저장된다.
        rows = [json.loads(line) for line in (directory / "validation.jsonl").read_bytes().splitlines()]
        best = min((row for row in rows if row["eligible"]), key=lambda row: row["mean_rms_deg"])
        equal(f"{role} 선택 라운드", marker["best_round"], best["round"])
        equal(f"{role} 검증 RMS", marker["best_rms_deg"], best["mean_rms_deg"])
        equal(f"{role} 검증 창", best["ids"], SPLITS["validation_selection_ids"])
    filename = "pretrain_selected.pt" if role == "c2" else "best.pt"
    record = dict(id=key, run_id=job["run_id"], status=job["status"], request=worker["request"],
                  web_result=dict(exists=True, content=marker),
                  selected_weight=dict(filename=filename, sha256=digest(directory / filename)),
                  config=pick(config, "threads", "batch", "seed", "start", "gyro_nn", "cache_mib", "selected_step", "pretrain_updates"))
    for field in ("rounds", "passes", "warmup", "validate_every", "features", "joint", "sensor_nn", "pretrained_sha256"):
        if field in config:
            record["config"][field] = config[field]
    if role != "single":
        record.update(pick(job, "method", "depends_on", "group_id", "dependency_only"))
    return record, pick(config, "threads", "blas_thread_env", "torch_version")


def capture():
    state = safe_state(new_state())
    codes = {}
    with live_server(state) as api:
        def submit(label, path, payload, expected=202):
            code, result = api.request("POST", path, payload)
            codes[label] = code
            equal(label + " HTTP", code, expected)
            return result

        generate = training_generation_payload()
        accepted = submit("generate", "/api/jobs", generate)
        dataset_id = accepted["id"]
        generation = api.wait("/api/jobs/" + dataset_id)
        directory = state / "runtime" / "jobs" / dataset_id
        equal("생성 원본 요청", read(directory / "request.json"), generate)
        equal("생성 완료 상태", generation["status"], "done")
        disk_record = read(directory / "job.json")
        equal("생성 완료 단계", disk_record["stage"], generation["stage"])
        summary = read(directory / "summary.json")
        with ZipFile(directory / "results.zip") as archive:
            equal("ZIP 무결성", archive.testzip(), None)
            if any(name.startswith(("data/stage3/", "stage3/")) for name in archive.namelist()):
                raise ValueError("센서 데이터가 ZIP에 들어 있습니다.")
        dataset = dataset_record(directory)
        settings = read(directory / "configuration.json")
        common = dict(start="raw60", source_kind="dataset", source_id=dataset_id, profile=PROFILE, batch=1, passes=1,
                      threads=1, cache_mib=16, rounds=1, validate_every=1)
        one = dict(common, name="단일 학습", mode="raw", features=False)
        accepted_one = submit("single", "/api/stage9/jobs", one)
        single = api.wait("/api/stage9/jobs/" + accepted_one["id"])
        # 기준선은 기존 자이로 방식(legacy)으로 기록했다. 생략하면 서버가 새 기본값(brossard)을 넣는다.
        group_request = dict(common, name="공통 센서", methods=["c4", "c5"], pretrain_updates=1, request_id=REQUEST_ID,
                             gyro_nn="legacy")
        path = "/api/stage9/groups"
        submitted = submit("group", path, group_request)
        replay = submit("replay", path, group_request)
        equal("재전송 그룹 ID", replay["id"], submitted["id"])
        equal("재전송 작업 ID", [j["id"] for j in replay["jobs"]], [j["id"] for j in submitted["jobs"]])
        submit("conflict", path, dict(group_request, name="다른 요청"), 409)
        group = api.wait(path + "/" + submitted["id"])
        equal("그룹 완료", group["status"], "done")
        equal("그룹 ID", group["id"], REQUEST_ID)
        equal("그룹 구성", [j["method"] for j in group["jobs"]], ["c2", "c4", "c5"])
        source = single["source"]
        equal("그룹 소스", group["source"], source)
        aliases = {dataset_id: "<dataset>", single["id"]: "<single>"}
        jobs = {"single": single, **{j["method"]: j for j in group["jobs"]}}
        aliases.update({jobs[m]["id"]: "<" + m + ">" for m in ("c2", "c4", "c5")})
        records = {}
        runtime = None
        for role, job in jobs.items():
            records[role], build = training_record(state, role, job, source)
            if runtime is not None:
                equal(role + " 학습 환경", build, runtime)
            runtime = build
        versions = read(directory / "data" / "environment" / "run.json")["versions"]
        result = dict(
            requests=dict(generate=generate, single=one, group=group_request), http=codes,
            generation=dict(submitted=pick(accepted, "status", "stage", "progress"),
                            completed=pick(disk_record, "status", "stage", "progress"),
                            request=read(directory / "request.json"), configuration=settings,
                            summary_exists=True, zip_exists=True, summary_stage3=summary["stage3"]),
            dataset=dataset, source=source, group=pick(group, "id", "methods", "status", "total", "completed"),
            training=records, build=dict(**versions, **runtime),
        )
        return normalized(result, aliases, state)


def check_snapshot(snapshot):
    """저장한 fixture와 새 관측치 모두에서 해시와 부모 참조의 일관성을 독립적으로 검사한다."""
    ds, source = snapshot["dataset"], snapshot["source"]
    for key in ("manifest_sha256", "split_sha256"):
        equal("소스 " + key, source[key], ds[key])
    equal("소스 fingerprint", source["fingerprint"], source_fingerprint(ds["manifest_sha256"], ds["split_sha256"]))
    records = snapshot["training"]
    parent = records["c2"]
    for role, job in records.items():
        marker, weight = job["web_result"]["content"], job["selected_weight"]
        if not re.fullmatch("[a-f0-9]{64}", weight["sha256"]):
            raise ValueError(f"{role} 가중치 SHA-256 형식이 잘못되었습니다.")
        if role != "single":
            equal(role + " 완료 SHA", marker["checkpoint_sha256"], weight["sha256"])
            equal(role + " 그룹 ID", job["group_id"], snapshot["group"]["id"])
            equal(role + " 의존 전용", job["dependency_only"], role == "c2")
        if role in ("c4", "c5"):
            equal(role + " 의존", job["depends_on"], parent["id"])
            equal(role + " 사전학습 ID", job["request"]["pretrained"], parent["run_id"])
            for obj in (job["request"], job["config"]):
                equal(role + " 사전학습 SHA", obj["pretrained_sha256"], parent["selected_weight"]["sha256"])
            equal(role + " 방식", job["request"]["mode"], "frozen")
            equal(role + " FiLM", job["request"]["features"], role == "c5")
        if role != "c2" and not math.isfinite(marker["best_rms_deg"]):
            raise ValueError(f"{role} 검증 지표가 유한하지 않습니다.")


def leaves(value, path=""):
    if isinstance(value, dict) and value:
        for k, child in value.items():
            yield from leaves(child, path + "/" + k)
    else:
        yield path, value


def portability(path):
    # 정확히 지정한 계산 결과와 빌드 정보만 PC 간에 달라질 수 있다.
    if path in ("/dataset/manifest_sha256", "/dataset/split_sha256", "/source/fingerprint",
                "/source/manifest_sha256", "/source/split_sha256"):
        return "hash"
    if re.fullmatch(r"/training/(single|c[245])/(selected_weight/sha256|web_result/content/checkpoint_sha256|"
                    r"(request|config)/pretrained_sha256)", path):
        return "hash"
    if path.endswith("/web_result/content/best_rms_deg"):
        return "metric"
    if path.startswith("/build/") and path.split("/")[-1] in {"Basilisk", "numpy", "sgp4", "python", "torch_version"}:
        return "version"
    return "exact"


def compare(expected, actual, *, strict, variations=None, measure=False):
    check_snapshot(expected)
    check_snapshot(actual)
    variations = {} if variations is None else variations
    left, right = dict(leaves(expected)), dict(leaves(actual))
    if "start" not in expected["requests"]["single"] and "start" in actual["requests"]["single"]:
        # 옛 기준선의 암묵적인 학습 옵션을 명시한 값과 비교한다.
        for role in ("single", "group"):
            left[f"/requests/{role}/start"] = "raw60"
        for role in expected["training"]:
            for part in ("request", "config", "web_result/content"):
                left[f"/training/{role}/{part}/start"] = "raw60"
                left[f"/training/{role}/{part}/gyro_nn"] = "legacy"
    if "gyro_nn" not in expected["requests"]["group"] and "gyro_nn" in actual["requests"]["group"]:
        # 옛 기준선의 그룹 요청은 자이로 방식을 생략했고 서버가 legacy로 기록했다.
        left["/requests/group/gyro_nn"] = "legacy"
    equal("기준선 필드", sorted(right), sorted(left))
    measured = {}
    for path, before in left.items():
        after = right[path]
        kind = portability(path)
        if kind == "hash" and not all(isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v) for v in (before, after)):
            raise ValueError(path + " SHA-256 형식 오류")
        if before == after and type(before) is type(after):
            continue
        if kind == "exact" or measure and kind == "version":
            equal(path, after, before)
        if measure:
            measured[path] = abs(before - after) if kind == "metric" else "internal_consistency"
        elif strict:
            if kind == "hash" and variations.get(path) == "internal_consistency":
                continue
            if kind == "metric" and abs(before - after) <= variations.get(path, 0):
                continue
            equal(path, after, before)
    return measured


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--compare", action="store_true")
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--previous", type=Path, help="첫 --record 결과로 두 번째 기록의 같은 PC 허용 오차를 측정")
    parser.add_argument("--strict-local", action="store_true")
    args = parser.parse_args(argv)
    safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
    if (args.record and args.strict_local) or (args.compare and args.previous):
        parser.error("허용 오차 측정은 --record, 같은 PC 수치 비교는 --compare에서 지정하세요.")
    fixture = args.fixture.resolve()
    if args.record and fixture != FIXTURE and not fixture.is_relative_to((ROOT / ".tmp").resolve()):
        parser.error("기준선 출력은 고정 fixture 또는 작업 트리 .tmp 아래여야 합니다.")
    start = monotonic()
    previous = read(args.previous) if args.previous else None
    expected = read(fixture) if args.compare else None
    if expected:
        check_snapshot(expected["snapshot"])
    actual = capture()
    check_snapshot(actual)
    if args.record:
        variations = compare(previous["snapshot"], actual, strict=True, measure=True) if previous else {}
        varying_by_build = {path: portability(path) for path, _ in leaves(actual) if portability(path) != "exact"}
        report = dict(schema=1, snapshot=actual, local_variations=variations,
                      build_dependent_fields=varying_by_build,
                      comparison=dict(portable="Computed hashes are verified against files and references. Metrics must be finite.",
                                      strict_local="Exact except for observed hash variation and measured absolute metric tolerances."))
        fixture.parent.mkdir(parents=True, exist_ok=True)
        fixture.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8", newline="\n")
        print(f"record: {len(variations)} varying fields, {monotonic() - start:.2f}s")
    else:
        compare(expected["snapshot"], actual, strict=args.strict_local, variations=expected["local_variations"])
        print(f"compare: passed ({monotonic() - start:.2f}s)")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, TimeoutError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
