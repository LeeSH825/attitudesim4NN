"""관측 창의 초 표본을 접촉 경계에 따라 나눈다."""

from collections import defaultdict
import json
import math
from pathlib import Path

from srcs.datasets.collection_split import fingerprint
from srcs.datasets.metadata import write_json


SEGMENTS = {
    "initial": "초기화", "no_contact": "접촉 없는 창", "before": "접촉 전", "entry": "진입 기동",
    "tracking": "추적", "return": "복귀 기동", "after": "복귀 직후", "later": "그 뒤",
}


def segment_bounds(row, window_s):
    """반열린 구간 [시작, 끝)을 사용한다. 마지막 초를 포함하는 끝은 window_s+1이다."""
    contacts = row["intervals_s"]
    if len(contacts) > 1:
        return {}
    bounds = {"initial": [1, min(61, window_s + 1)]}

    def add(name, left, right):
        left, right = max(61, left), min(window_s + 1, right)
        if left < right:
            bounds[name] = [left, right]

    if not contacts:
        add("no_contact", 61, window_s + 1)
        return bounds
    a, b = map(float, contacts[0])
    slew = float(row["slew_s"])
    if not all(map(math.isfinite, (a, b, slew))) or b <= a or slew < 0:
        raise ValueError("접촉 경계와 기동 길이를 확인하세요.")
    enters, exits = a > 0, b < window_s
    n = int(enters) + int(exits)
    ramp = min(slew, (b - a) / n) if n else 0
    entry_end = a + ramp if enters else a
    return_start = b - ramp if exits else b
    add("before", 61, a)
    add("entry", a, entry_end)
    add("tracking", entry_end, return_start)
    add("return", return_start, b)
    add("after", b, b + 300)
    add("later", b + 300, window_s + 1)
    return bounds


def roll_lanes(ids, rows):
    """동일 시각의 실현을 한 개씩 순회하고 마지막 외톨이 창은 앞 묶음에 붙인다."""
    if len(ids) < 2:
        raise ValueError("batch_roll 평가에는 VALID 창이 두 개 이상 필요합니다.")
    by_epoch = defaultdict(list)
    for i in sorted(ids):
        by_epoch[rows[i]["epoch_utc"]].append(i)
    ordered = sorted((rank, epoch.removesuffix("Z"), i) for epoch, members in by_epoch.items()
                     for rank, i in enumerate(members))
    lanes = [[i for _, _, i in ordered[start:start + 4]] for start in range(0, len(ids), 4)]
    if len(lanes[-1]) == 1:
        last = lanes.pop()
        lanes[-1].extend(last)
    return lanes


def partner_ids(ids, lanes):
    donors = {i: lane[(j + 1) % len(lane)] for lane in lanes for j, i in enumerate(lane)}
    return [donors[i] for i in ids]


def selection_digest(ids, rows, source):
    # 고정 분할의 원격 ID와 로컬 폴더 이름은 같은 데이터에도 다를 수 있다.
    return fingerprint([[i, source["fingerprint"] if source["kind"] == "dataset" else rows[i]["dataset_id"],
                         rows[i]["epoch_utc"]] for i in ids])


def current_bounds(bounds):
    """기존 평가에 저장된 무접촉 구간 키를 현재 표기로 읽는다."""
    if "sun" in bounds and "no_contact" in bounds:
        raise ValueError("무접촉 구간 경계가 중복되었습니다.")
    return {("no_contact" if key == "sun" else key): value for key, value in bounds.items()}


def prepare_segments(input_folder):
    folder = Path(input_folder)
    width = json.loads((folder / "manifest.json").read_bytes())["window_s"]
    rows = json.loads((folder / "windows.json").read_bytes())
    segments = {str(row["window_id"]): segment_bounds(row, width) for row in rows}
    target = folder / "segments.json"
    if target.exists():
        existing = json.loads(target.read_bytes())
        if existing == segments:
            return segments
        if {i: current_bounds(v) for i, v in existing.items()} != segments:
            raise ValueError("저장된 구간 경계가 입력 메타데이터와 다릅니다.")
    write_json(target, segments)
    return segments
