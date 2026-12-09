"""비콘 수신 시각으로 고정 길이 창의 TEST, GUARD, TRAIN, VAL을 정한다."""

import csv
from datetime import datetime, timezone
from math import isfinite
from numbers import Integral, Real
from pathlib import Path

import numpy as np


if "." in __package__:
    from ..configs.stage3 import (GUARD_TRAIN_VAL_BOUNDARY, GUARD_WINDOWS, RECEIPTS_PATH,
                                  TAIL_POLICY, TRAIN_FRACTION, VALIDATION_SELECTION_LIMIT, WINDOW_S)
else:
    from configs.stage3 import (GUARD_TRAIN_VAL_BOUNDARY, GUARD_WINDOWS, RECEIPTS_PATH,
                                TAIL_POLICY, TRAIN_FRACTION, VALIDATION_SELECTION_LIMIT, WINDOW_S)

# 이전에 split에서 이 경로를 가져오던 호출자도 같은 설정값을 사용한다.
DEFAULT_RECEIPTS_PATH = RECEIPTS_PATH


def collection_validation_indices(members):
    """원래 순서를 유지하며 v2의 VALID 전부와 기존 자료의 균등 선택 창을 합친다."""
    full, limited = [], []
    offset = 0
    for use_all, count in members:
        (full if use_all else limited).extend(range(offset, offset + count))
        offset += count
    picks = np.linspace(0, len(limited) - 1, min(len(limited), VALIDATION_SELECTION_LIMIT), dtype=int)
    return sorted(full + [limited[i] for i in picks])


def as_utc(value):
    """시간대가 명시된 ISO 시각 또는 datetime을 UTC로 통일한다."""
    try:
        instant = datetime.fromisoformat(value) if isinstance(value, str) else value
    except ValueError as exc:
        raise ValueError("ISO 시각은 날짜, 시각, UTC 오프셋을 포함해야 합니다.") from exc
    if not isinstance(instant, datetime) or instant.utcoffset() is None:
        raise ValueError("시간대가 명시된 datetime 또는 UTC 오프셋을 포함한 ISO 시각이 필요합니다.")
    return instant.astimezone(timezone.utc)


def read_receipt_seconds(path, epoch_utc):
    """CSV의 received_utc를 임무 시작 기준 초로 반환한다. 중복·기간 밖 행도 보존한다."""
    epoch = as_utc(epoch_utc)
    seconds = []
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if "received_utc" not in (reader.fieldnames or ()):
            raise ValueError(f"{path}에 received_utc 열이 없습니다.")
        for row in reader:
            try:
                instant = as_utc(row["received_utc"])
            except ValueError as exc:
                raise ValueError(f"{path}의 {reader.line_num}행에서 received_utc를 읽을 수 없습니다.") from exc
            seconds.append((instant - epoch).total_seconds())
    return seconds


def _whole_seconds(value, name, minimum):
    """창 경계를 정수 초로 표현할 수 있는지 확인한다."""
    if (isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value)
            or value < minimum or int(value) != value):
        raise ValueError(f"{name}에는 {minimum} 이상의 정수 초를 지정해야 합니다.")
    return int(value)


def scenario_windows(duration_s, window_s):
    """묶음에서 물리 시나리오 전체를 배정할 때 쓸 겹치지 않는 완전한 창."""
    duration = _whole_seconds(duration_s, "duration_s", 0)
    width = _whole_seconds(window_s, "window_s", 1)
    count, tail = divmod(duration, width)
    return {
        "window_policy": "scenario_group", "window_s": width, "receipt_rows": 0,
        "tail_policy": {"mode": "discard", "full_windows": count, "discarded_s": tail,
                        "grid_end_s": count * width, "overlap_s": 0},
        "records": [{"id": i, "start_s": i * width, "end_s": (i + 1) * width, "split": "UNASSIGNED"}
                    for i in range(count)],
    }


def split_windows(receipt_s, duration_s, window_s=WINDOW_S):
    """비콘 수신이 있는 창을 TEST로 고정하고 나머지 창의 용도를 시간순으로 정한다.

    receipt_s는 UTC epoch 기준 초이며 표본 순서와 중복은 분할에 영향을 주지 않는다.
    수신 구간은 [시작, 끝)이다. 완전한 창만 사용하며 버린 마지막 구간의 길이와
    수신 행 수를 tail_policy에 기록한다. records는 GUARD를 포함한 모든 격자 창이다.
    """
    duration = _whole_seconds(duration_s, "duration_s", 0)
    width = _whole_seconds(window_s, "window_s", 1)
    if TAIL_POLICY != "discard":
        raise ValueError("현재 v1 창 형식에서 TAIL_POLICY는 'discard'여야 합니다.")
    if (isinstance(TRAIN_FRACTION, bool) or not isinstance(TRAIN_FRACTION, Real)
            or not 0 <= TRAIN_FRACTION <= 1):
        raise ValueError("TRAIN_FRACTION은 0 이상 1 이하의 수여야 합니다.")
    for name, value in (("GUARD_WINDOWS", GUARD_WINDOWS), ("VALIDATION_SELECTION_LIMIT", VALIDATION_SELECTION_LIMIT)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError(f"{name}은 0 이상의 정수여야 합니다.")
    if not isinstance(GUARD_TRAIN_VAL_BOUNDARY, bool):
        raise ValueError("GUARD_TRAIN_VAL_BOUNDARY에는 True 또는 False를 지정해야 합니다.")
    count, discarded = divmod(duration, width)
    grid_end = count * width
    test = set()
    receipt_rows = 0
    tail_rows = 0
    for instant in receipt_s:
        if isinstance(instant, bool) or not isinstance(instant, Real) or not isfinite(instant):
            raise ValueError("receipt_s에는 임무 시작 기준의 유한한 경과 초를 넣어야 합니다.")
        receipt_rows += 1
        if 0 <= instant < grid_end:
            # 경계 k·W의 수신은 창 k에 속한다. 중복 수신은 같은 창 하나에 모인다.
            test.add(int(instant // width))
        elif grid_end <= instant <= duration:
            # 마지막 격자 끝과 임무 끝을 포함해 센다. 이 행들은 TEST를 만들지 않는다.
            tail_rows += 1

    # 각 TEST 양쪽에 설정한 개수만큼 완충 창을 두되, 다른 TEST 창은 그대로 둔다.
    guard = set()
    for window_id in test:
        guard.update(range(max(0, window_id - GUARD_WINDOWS), min(count, window_id + GUARD_WINDOWS + 1)))
    guard.difference_update(test)
    eligible = [i for i in range(count) if i not in test and i not in guard]
    cut = int(TRAIN_FRACTION * len(eligible))
    train, valid = eligible[:cut], eligible[cut:]
    if GUARD_TRAIN_VAL_BOUNDARY and train and valid:
        # TRAIN과 VAL이 모두 있을 때 두 집합 사이의 마지막 TRAIN 창을 완충 구간으로 둔다.
        guard.add(train.pop())
    # 한도보다 VAL이 많으면 시간순으로 등간격인 인덱스를 고른다.
    selected = [valid[j] for j in np.linspace(0, len(valid) - 1, min(VALIDATION_SELECTION_LIMIT, len(valid)), dtype=int)]

    labels = ["VAL"] * count
    for group, label in ((test, "TEST"), (guard, "GUARD"), (train, "TRAIN")):
        for i in group:
            labels[i] = label
    records = [
        {"id": i, "start_s": i * width, "end_s": (i + 1) * width, "split": label}
        for i, label in enumerate(labels)
    ]
    return {
        "window_s": width,
        "train_fraction": TRAIN_FRACTION,
        "validation_selection_limit": VALIDATION_SELECTION_LIMIT,
        "guard_windows": GUARD_WINDOWS,
        "guard_train_val_boundary": GUARD_TRAIN_VAL_BOUNDARY,
        "receipt_rows": receipt_rows,
        "test": sorted(test),
        "train": train,
        "valid": valid,
        "guard": sorted(guard),
        "validation_selection_ids": selected,
        "tail_policy": {
            "mode": TAIL_POLICY,
            "full_windows": count,
            # 원본의 full600s/full3600s는 꼬리로도 전체 길이의 창을 만드는지 나타낸다.
            # discard는 그런 창을 만들지 않는다. 완전한 격자 창의 개수는 full_windows에 적는다.
            **({f"full{width}s": False} if width in (600, 3600) else {}),
            "grid_end_s": grid_end,
            "discarded_s": discarded,
            "overlap_s": 0,
            "pool_dedup": False,
            "receipt_rows": tail_rows,
        },
        "records": records,
    }
