"""관측 창의 초 표본을 접촉 경계에 따라 나눈다."""

import json
import math
from pathlib import Path

from srcs.datasets.collection_split import fingerprint
from srcs.datasets.metadata import write_json


SEGMENTS = {
    "initial": "초기화", "sun": "태양지향 창", "before": "접촉 전", "entry": "진입 기동",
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
        add("sun", 61, window_s + 1)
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


def selection_digest(ids, rows, source):
    # 고정 분할의 원격 ID와 로컬 폴더 이름은 같은 데이터에도 다를 수 있다.
    return fingerprint([[i, source["fingerprint"] if source["kind"] == "dataset" else rows[i]["dataset_id"],
                         rows[i]["epoch_utc"]] for i in ids])


def prepare_segments(input_folder):
    folder = Path(input_folder)
    width = json.loads((folder / "manifest.json").read_bytes())["window_s"]
    rows = json.loads((folder / "windows.json").read_bytes())
    segments = {str(row["window_id"]): segment_bounds(row, width) for row in rows}
    target = folder / "segments.json"
    if target.exists():
        if json.loads(target.read_bytes()) != segments:
            raise ValueError("저장된 구간 경계가 입력 메타데이터와 다릅니다.")
    else:
        write_json(target, segments)
    return segments
