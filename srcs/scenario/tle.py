"""Spacecraft initial conditions from a two-line element set, including Alpha-5 IDs."""

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from itertools import islice
from operator import index as integer_index, itemgetter
from pathlib import Path

import numpy as np
from Basilisk.utilities import tleHandling
from sgp4.api import SGP4_ERRORS, Satrec
from sgp4.conveniences import jday_datetime


if "." in __package__:
    from ..configs.orbit import BEE1012_TLE_PATH, PROJECT_ROOT, TLE_CONFIG
else:
    from configs.orbit import BEE1012_TLE_PATH, PROJECT_ROOT, TLE_CONFIG


def _tle_pairs(stream):
    lines = (row.rstrip("\r\n") for row in stream if row.strip())
    for record_index, line1 in enumerate(lines):
        line2 = next(lines, "")
        if not line1.startswith("1 ") or not line2.startswith("2 "):
            raise ValueError(f"Expected a pair of TLE lines at record {record_index}")
        if line1[2:7] != line2[2:7]:
            raise ValueError(f"Satellite identifiers differ in TLE record {record_index}")
        yield line1, line2


@contextmanager
def _history_pairs(path, records):
    if records is not None:
        yield iter(records)
    else:
        with path.open(encoding="ascii") as stream:
            yield _tle_pairs(stream)


def _element_epoch(lines):
    satellite = Satrec.twoline2rv(*lines)
    year = satellite.epochyr + (2000 if satellite.epochyr < 57 else 1900)
    return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=satellite.epochdays - 1)


def _grid(start_utc, duration_s):
    if start_utc.utcoffset() is None:
        raise ValueError("The TLE plan requires a timezone-aware scenario epoch")
    if isinstance(duration_s, bool) or duration_s != int(duration_s) or duration_s < 0:
        raise ValueError("A TLE plan requires a nonnegative whole number of seconds")
    return start_utc.astimezone(timezone.utc), int(duration_s)


def _utc_text(epoch):
    return epoch.isoformat().replace("+00:00", "Z")


def select_tle(path, *, selection, index=0, start_utc, received_at_utc=None, _records=None):
    """Return fixed-column TLE lines and the selected record's provenance.

    latest_before_start uses the element epoch, inclusive of start_utc. With
    nearest_each_sample this single-instant API returns the nearest record at
    start_utc. on_tle_arrival returns the newest elements already available.
    The scenario builder resolves the full timeline separately.
    """
    path = (PROJECT_ROOT / path).resolve()
    if start_utc.utcoffset() is None:
        raise ValueError("start_utc must specify UTC or a UTC offset")
    if selection == "on_tle_arrival":
        from .received_tle import received_tle_plan
        plan = received_tle_plan(path, start_utc=start_utc, duration_s=0, received_at_utc=received_at_utc,
                                 _records=_records)
        record = plan["segments"][0]
        return tuple(record["lines"]), {
            "path": str(path), "selection": selection, "index": record["index"], "epoch_utc": record["epoch_utc"],
            "received_at_utc": record["received_at_utc"], "availability_source": record["availability_source"],
        }
    if received_at_utc is not None:
        raise ValueError("received_at_utc requires selection='on_tle_arrival'")
    if selection == "nearest_each_sample":
        from .nearest_tle import nearest_tle_plan
        plan = nearest_tle_plan(path, start_utc=start_utc, duration_s=0, _records=_records)
        record = plan["segments"][0]
        return tuple(record["lines"]), {"path": str(path), "selection": selection,
                                        "index": record["index"], "epoch_utc": record["epoch_utc"]}
    with _history_pairs(path, _records) as pairs:
        if selection == "latest_before_start":
            records = ((i, _element_epoch(pair), pair) for i, pair in enumerate(pairs))
            eligible = (record for record in records if record[1] <= start_utc)
            selected = max(eligible, key=itemgetter(1), default=None)
            if selected is None:
                raise ValueError(f"No TLE in {path} has epoch at or before {start_utc.isoformat()}")
            record_index, epoch, lines = selected
        elif selection in ("first", "index"):
            record_index = 0 if selection == "first" else integer_index(index)
            if record_index < 0:
                raise ValueError("TLE index must be nonnegative")
            lines = next(islice(pairs, record_index, None), None)
            if lines is None:
                raise ValueError(f"No TLE record {record_index} in {path}")
            epoch = _element_epoch(lines)
        else:
            raise ValueError("Unknown TLE selection. Choose first, index, latest_before_start, nearest_each_sample or on_tle_arrival")
    metadata = {
        "path": str(path),
        "selection": selection,
        "index": record_index,
        "epoch_utc": epoch.isoformat().replace("+00:00", "Z"),
    }
    return lines, metadata


def read_first_tle(path=None):
    """Read element set #0 from the two-line history, preserving fixed columns."""
    if path is None:
        path = PROJECT_ROOT / TLE_CONFIG["path"]
    with Path(path).open(encoding="ascii") as stream:
        pair = next(_tle_pairs(stream), None)
    if pair is None:
        raise ValueError(f"Expected two TLE lines at the start of {path}")
    return pair


def tle_initial_state(line1, line2, start_utc: datetime):
    """Return J2000 position [m] and velocity [m/s] at the given instant.

    An aware datetime is converted to UTC. A naive datetime denotes UTC.
    """
    if line1[2:7] != line2[2:7]:
        raise ValueError("Both TLE lines must name the same satellite")
    if start_utc.tzinfo is None:
        start_utc = start_utc.replace(tzinfo=timezone.utc)
    utc = start_utc.astimezone(timezone.utc)
    satellite = Satrec.twoline2rv(line1, line2)
    jd, fraction = jday_datetime(utc)
    error, r_km, v_km_s = satellite.sgp4(jd, fraction)
    if error:
        raise ValueError(f"SGP4 failed at {utc.isoformat()}: {SGP4_ERRORS[error]}")

    r_teme_m = 1000.0 * np.asarray(r_km)
    v_teme_m_s = 1000.0 * np.asarray(v_km_s)
    # 좌표 변환에도 SGP4로 위치와 속도를 계산한 시각을 쓴다.
    return tleHandling._teme2j2000(r_teme_m, v_teme_m_s, utc)
