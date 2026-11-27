"""여러 센서 데이터셋을 물리 시나리오 단위로 묶어 재현 가능한 분할을 만든다."""

from collections import defaultdict
from hashlib import sha256
import json
import math

from .split import as_utc


SPLITS = ("TRAIN", "VALID", "TEST")


def fingerprint(value):
    content = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(content.encode("utf-8")).hexdigest()


def split_options(payload):
    ratios = payload.get("ratios", dict(zip(SPLITS, (70, 15, 15))))
    if not isinstance(ratios, dict) or set(ratios) != set(SPLITS):
        raise ValueError("TRAIN, VALID, TEST 비율을 모두 지정하세요.")
    if any(type(value) not in (float, int) or not 0 <= value <= 100 for value in ratios.values()):
        raise ValueError("분할 비율은 각각 0~100 범위의 수여야 합니다.")
    if not math.isclose(sum(ratios.values()), 100, rel_tol=0, abs_tol=1e-8):
        raise ValueError("세 분할 비율의 합은 100이어야 합니다.")
    seed = payload.get("seed", 42)
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("분할 시드는 0~4294967295 범위의 정수여야 합니다.")
    overlaps = payload.get("group_overlaps", True)
    if type(overlaps) is not bool:
        raise ValueError("UTC 중첩 그룹화 설정을 확인하세요.")
    return {key: ratios[key] for key in SPLITS}, seed, overlaps


def group_scenarios(members, group_overlaps):
    """동일 참값과 연결된 UTC 중첩 구간에 전이적으로 하나의 그룹을 부여한다."""
    parents = {member["id"]: member["id"] for member in members}

    def representative(item):
        while item != parents[item]:
            parents[item] = parents[parents[item]]
            item = parents[item]
        return item

    def join(left, right):
        parents[representative(left)] = representative(right)

    seen = {}
    intervals = defaultdict(list)
    missing_overlap = []
    for member in members:
        dataset = member["id"]
        for key in member["_origins"]:
            if key in seen:
                join(dataset, seen[key])
            else:
                seen[key] = dataset
        if member["epoch_utc"] and member["_orbit_keys"]:
            start = as_utc(member["epoch_utc"]).timestamp()
            for key in member["_orbit_keys"]:
                intervals[key].append((start, start + member["duration_s"], dataset))
        else:
            missing_overlap.append(member["label"])

    overlapping = set()
    for timeline in intervals.values():
        # 이전 구간 중 가장 늦게 끝나는 구간과 연결하면 모든 연쇄 중첩을 찾을 수 있다.
        previous = None
        end = -math.inf
        for start, stop, dataset in sorted(timeline):
            if start < end and representative(dataset) != representative(previous):
                overlapping.add(tuple(sorted((previous, dataset))))
                if group_overlaps:
                    join(previous, dataset)
            if stop > end:
                previous, end = dataset, stop
    warnings = []
    if overlapping:
        names = {member["id"]: member["label"] for member in members}
        pairs = ", ".join(f"{names[left]} / {names[right]}" for left, right in sorted(overlapping))
        action = "같은 그룹으로 묶었습니다" if group_overlaps else "같은 그룹으로 묶는 옵션이 꺼져 있습니다"
        warnings.append(f"같은 위성의 UTC 운용 구간이 겹칩니다 ({pairs}). {action}.")
    if missing_overlap:
        warnings.append("위성 또는 UTC 기록이 없어 구간 중첩을 확인할 수 없는 데이터: " + ", ".join(missing_overlap))

    grouped = defaultdict(list)
    for member in members:
        grouped[representative(member["id"])].append(member)
    groups = []
    for related in grouped.values():
        # 센서/창 파생본을 추가해도 물리 시나리오와 분할 순서가 유지되게 한다.
        group_id = fingerprint(sorted({m["scenario_id"] for m in related}))
        starts = [as_utc(m["epoch_utc"]) for m in related if m.get("epoch_utc")]
        first = min(starts).isoformat().replace("+00:00", "Z") if len(starts) == len(related) else None
        groups.append({"id": group_id, "dataset_ids": sorted(m["id"] for m in related), "first_utc": first})
    return groups, warnings


def assign_splits(groups, ratios, seed, *, split_order="seeded"):
    """그룹 수를 비율에 맞춰 정수화하고 가능한 경우 양의 비율마다 한 그룹을 보장한다."""
    active = [key for key in SPLITS if ratios[key] > 0]
    targets = {key: ratios[key] * len(groups) / 100 for key in active}
    minimum = int(len(groups) >= len(active))
    sizes = {key: minimum for key in active}
    for _ in range(len(groups) - sum(sizes.values())):
        key = max(active, key=lambda split: targets[split] - sizes[split])
        sizes[key] += 1
    if split_order == "chronological":
        if any(not group.get("first_utc") for group in groups):
            raise ValueError("시간순 분할에는 포함된 모든 시나리오의 시작 UTC가 필요합니다.")
        order = sorted(groups, key=lambda group: (as_utc(group["first_utc"]), group["id"]))
    elif split_order == "seeded":
        order = sorted(groups, key=lambda group: fingerprint([seed, group["id"]]))
    else:
        raise ValueError("분할 순서는 seeded 또는 chronological 중에서 선택하세요.")
    offset = 0
    for split in active:
        for group in order[offset:offset + sizes[split]]:
            group["split"] = split
        offset += sizes[split]
    return order, all(sizes.values())
