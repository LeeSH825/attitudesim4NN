"""Compare harness repetitions and HTTP sample fingerprints as Markdown (D-4)."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import struct


MISSING = object()
HASHES = ("manifest_sha256", "split_sha256")
MODEL_HASHES = ("config_sha256", "selected_sha256", "web_result_sha256")


def input_rows(inputs, rows, prefix):
    sequence = Counter()
    for item in inputs:
        fixture = item["fixture"]
        sequence[fixture] += 1
        label = f"{prefix} · {fixture} 입력 {sequence[fixture]}"
        source = item["expected_asset_id"]
        files = item.get("files", {})
        for name, field in zip(("manifest.json", "split_lock.json"), HASHES):
            for file in files.get(source, []):
                if file["path"] == name:
                    rows[label + " · " + field] = file["sha256"]
        if fixture == "collection":
            # Member IDs and their order can change between independently generated collections.
            # Compare the multiset of paired hashes, retaining multiplicity and the split association.
            members = []
            for aid in item["member_assets"].values():
                hashes = {f["path"]: f["sha256"] for f in files.get(aid, [])}
                members.append([hashes.get("manifest.json"), hashes.get("split_lock.json")])
            rows[label + " · 멤버 [manifest_sha256, split_sha256]"] = sorted(members, key=json.dumps)


def model_rows(report, rows, prefix):
    fixtures = {i["expected_asset_id"]: i["fixture"] for i in report.get("inputs", [])}
    roles = {}
    for attempt in report.get("attempts", []):
        result = attempt.get("result") or {}
        fixture = fixtures.get((result.get("assets") or {}).get("source"))
        if attempt["kind"] == "train_single":
            roles[result.get("local_id")] = (fixture, "single")
        for child in result.get("children", []):
            roles[child["local_id"]] = (fixture, child["method"])

    def input_key(model):
        return tuple(model.get("inputs", {}).get(k) for k in HASHES)

    models = report.get("models", [])
    fixture_by_input = {input_key(m): roles[m["local_id"]][0] for m in models
                        if m["local_id"] in roles and roles[m["local_id"]][0]}
    local_groups = defaultdict(list)
    for model in models:
        if model["node"] == 5:
            local_groups[input_key(model)].append(model)
    # local_reference() records the raw single, then c2/c4/c5 in the group's declared order.
    # A partial group has no reliable method labels for its local-only records.
    for group in local_groups.values():
        if len(group) == 4:
            for model, method in zip(group, ("single", "c2", "c4", "c5")):
                roles[model["local_id"]] = (fixture_by_input.get(input_key(model)), method)

    counts = Counter()
    for model in models:
        fixture, method = roles.get(model["local_id"], (None, "방법 미기록"))
        fixture = fixture or fixture_by_input.get(input_key(model)) or report.get("settings", {}).get("fixture")
        label = f"{prefix} · {fixture or '입력 종류 미기록'} · {model['node']}번 {method}"
        counts[label] += 1
        if counts[label] > 1:
            label += f" ({counts[label]})"
        for field in HASHES:
            rows[label + " · 입력 " + field] = model.get("inputs", {}).get(field, MISSING)
        for field in MODEL_HASHES:
            rows[label + " · " + field] = model.get(field, MISSING)
        for field in ("best_rms_deg", "validation"):
            rows[label + " · " + field] = model.get("numbers", {}).get(field, MISSING)


def measurements(report):
    if "groups" in report:
        return {"기존 회귀 2 예제 · " + k: report.get("http_sample", {}).get(k, MISSING) for k in HASHES}
    rows = {}
    prefix = f"{report.get('settings', {}).get('mode', '?')} · seed {report.get('seed', '?')}"
    input_rows(report.get("inputs", []), rows, prefix)
    model_rows(report, rows, prefix)
    return rows


def bit_equal(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, float):
        return struct.pack(">d", left) == struct.pack(">d", right)
    if isinstance(left, list):
        return len(left) == len(right) and all(bit_equal(a, b) for a, b in zip(left, right))
    return left == right


def delta(a, b):
    absolute = abs(b - a)
    relative = f"{absolute / abs(a):.12g}" if a else ("0" if not absolute else "정의 불가(기준 0)")
    return f"절대 {absolute:.12g}, 상대 {relative}"


def difference(field, a, b, same_platform):
    if a is MISSING or b is MISSING:
        return "측정 누락"
    if a is None or b is None:
        return "해당 없음" if a is None and b is None else "한쪽 값 없음"
    if same_platform is None:
        return "플랫폼 미기록"
    if same_platform:
        return "비트 일치" if bit_equal(a, b) else "비트 불일치"
    if field.endswith("validation"):
        by_a, by_b = dict(a), dict(b)
        rounds = sorted(by_a.keys() | by_b.keys())
        return " / ".join(f"{r}회 " + (delta(by_a[r], by_b[r]) if r in by_a and r in by_b else "한쪽 라운드 없음")
                          for r in rounds) or "양쪽 빈 목록"
    if field.endswith("best_rms_deg"):
        return delta(a, b)
    return "SHA 동일" if a == b else "SHA 다름"


def cell(value):
    if value is MISSING:
        return "측정 누락"
    if value is None:
        return "해당 없음"
    if isinstance(value, list):
        value = json.dumps(value, ensure_ascii=False)
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def table(headings, entries):
    def line(items):
        return "| " + " | ".join(cell(item) for item in items) + " |"
    return "\n".join([line(headings), line(["---"] * len(headings)), *(line(row) for row in entries)])


def render(reports):
    """reports is an ordered sequence of (display name, decoded report) pairs."""
    metadata, values, names = [], [], []
    name_counts = Counter(name for name, _ in reports)
    for index, (name, report) in enumerate(reports, 1):
        if name_counts[name] > 1:
            name = f"[{index}] {name}"
        info = report.get("platform") or {}
        status = {True: "성공", False: "실패 또는 미완료"}.get(report.get("passed"), "미기록")
        metadata.append([name, info.get("platform", MISSING), info.get("python", report.get("python", MISSING)),
                         info.get("torch", report.get("torch", MISSING)), info.get("cpu_capability", MISSING), status])
        values.append(measurements(report))
        names.append(name)
    fields = list(dict.fromkeys(field for mapping in values for field in mapping))
    output = ["# 실행 환경", table(["보고서 이름", "플랫폼", "Python", "torch", "CPU 기능", "실행 결과"], metadata),
              "## 측정값", table(["항목", *names], ([field, *[m.get(field, MISSING) for m in values]] for field in fields))]
    for i, j in combinations(range(len(reports)), 2):
        # Lane and harness report different measurements. Compare like with like.
        if ("groups" in reports[i][1]) != ("groups" in reports[j][1]):
            continue
        os_a, os_b = metadata[i][1], metadata[j][1]
        same = None if MISSING in (os_a, os_b) else os_a == os_b
        common = [field for field in fields if field in values[i] or field in values[j]]
        results = ([field, difference(field, values[i].get(field, MISSING), values[j].get(field, MISSING), same)]
                   for field in common)
        output.extend([f"## {cell(names[i])} → {cell(names[j])}", table(["항목", "비교 결과"], results)])
    output.append("플랫폼 문자열이 같은 실행은 각 값의 비트를 비교합니다. 상대 차이의 분모는 왼쪽 보고서 값의 절댓값입니다.")
    return "\n\n".join(output) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path, help="하네스 보고서 2개 이상과 시험 줄 보고서 1개 이상")
    args = parser.parse_args(argv)
    try:
        reports = [(p.name, json.loads(p.read_text(encoding="utf-8-sig"))) for p in args.reports]
        lanes = sum("groups" in r and "set" in r for _, r in reports)
        harnesses = sum("settings" in r and "seed" in r for _, r in reports)
        if not lanes or harnesses < 2 or lanes + harnesses != len(reports):
            parser.error("하네스 보고서 두 개 이상과 시험 줄 보고서 한 개 이상을 지정하세요.")
        print(render(reports), end="")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"보고서 형식을 읽을 수 없습니다 ({type(exc).__name__}).")


if __name__ == "__main__":
    main()
