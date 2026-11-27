"""Plan causal TLE resets from dated deliveries to a single spacecraft's catalog."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import groupby
import json
from operator import attrgetter

from .tle import PROJECT_ROOT, _element_epoch, _grid, _history_pairs, _utc_text


@dataclass(frozen=True)
class _Delivery:
    lines: tuple[str, str]
    index: int
    epoch: datetime
    available: datetime
    source: str


def _utc(value, field):
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError(f"{field} requires an ISO 8601 timestamp with a UTC offset")
    return value.astimezone(timezone.utc)


def _availability(path, pairs, received_at_utc):
    if received_at_utc is not None:
        if not isinstance(received_at_utc, (list, tuple)) or len(received_at_utc) != len(pairs):
            raise ValueError("Provide one received_at_utc timestamp per TLE pair in original file order")
        return [(_utc(value, f"received_at_utc[{i}]"), "received_at_utc") for i, value in enumerate(received_at_utc)]

    sidecar = path.with_suffix(".json")
    if not sidecar.is_file():
        raise ValueError(f"Supply tle.received_at_utc for this history; no availability catalog at {sidecar}")
    catalog = json.loads(sidecar.read_text(encoding="utf-8-sig"))
    if not isinstance(catalog, dict) or not isinstance(catalog.get("records"), list):
        raise ValueError(f"Expected a TLE availability catalog with a records array in {sidecar}")
    # The JSON and the two-line file can have different orders. Repeated identical
    # lines denote the same orbital solution; its first known delivery is enough.
    by_lines = {}
    for record in catalog["records"]:
        lines = tuple(record["tle"])
        for source in ("received_at_utc", "fetched_utc", "published_utc"):
            if record.get(source):
                available = _utc(record[source], source)
                if lines not in by_lines or available < by_lines[lines][0]:
                    by_lines[lines] = available, source
                break
    result = []
    for i, pair in enumerate(pairs):
        if pair not in by_lines:
            raise ValueError(f"No availability timestamp for TLE #{i}; supply tle.received_at_utc")
        result.append(by_lines[pair])
    return result


def received_tle_plan(path, *, start_utc, duration_s, received_at_utc=None, _records=None):
    """Resolve accepted deliveries to reset instants and inclusive 1 Hz output ranges.

    Use the freshest element epoch received so far. A late older solution or a
    retransmission cannot reset the state; a distinct revision at the same
    epoch can. Simultaneous deliveries prefer newest epoch then first file index.
    """
    start, duration = _grid(start_utc, duration_s)
    path = (PROJECT_ROOT / path).resolve()
    with _history_pairs(path, _records) as history:
        pairs = list(history)
    if not pairs:
        raise ValueError(f"No TLE records in {path}")
    satellite_id = pairs[0][0][2:7]
    if any(pair[0][2:7] != satellite_id for pair in pairs):
        raise ValueError("A TLE delivery history must describe a single satellite")
    availability = _availability(path, pairs, received_at_utc)
    unique = {}
    for i, (pair, (available, source)) in enumerate(zip(pairs, availability, strict=True)):
        if pair not in unique or available < unique[pair].available:
            unique[pair] = _Delivery(pair, i, _element_epoch(pair), available, source)

    deliveries = sorted(unique.values(), key=attrgetter("available"))
    if start < deliveries[0].available:
        earliest = _utc_text(deliveries[0].available)
        raise ValueError(f"시작 시각에 수신된 TLE가 없습니다. 첫 사용 가능 시각 {earliest} 이후로 시작하거나 이전 TLE를 추가하세요.")

    end = start + timedelta(seconds=duration)
    segments = []
    latest_epoch = None
    for available, group in groupby(deliveries, key=attrgetter("available")):
        if available > end:
            break
        record = max(group, key=lambda delivery: (delivery.epoch, -delivery.index))
        if latest_epoch is not None and record.epoch < latest_epoch:
            continue
        latest_epoch = record.epoch
        elapsed = max(available - start, timedelta(0))
        elapsed_us = elapsed // timedelta(microseconds=1)
        first_row = (elapsed_us + 999_999) // 1_000_000
        # Begin the run with a single available seed. Once started, keep every
        # reset, even when there is no whole-second output before the next one
        # (start_s > end_s). Native dynamics still observes that short arc.
        if segments and elapsed_us == 0:
            segments.pop()
        if segments:
            segments[-1]["end_s"] = first_row - 1
        segments.append({
            "index": record.index, "lines": list(record.lines), "epoch_utc": _utc_text(record.epoch),
            "received_at_utc": _utc_text(available), "availability_source": record.source,
            "reset_s": elapsed.total_seconds(), "start_s": first_row, "end_s": duration,
        })
    return {
        "selection": "on_tle_arrival", "plan_version": 1, "path": str(path),
        "start_utc_iso": _utc_text(start), "duration_s": duration,
        "satellite_id": satellite_id.strip(), "catalog_size": len(pairs),
        "segments": segments,
    }
