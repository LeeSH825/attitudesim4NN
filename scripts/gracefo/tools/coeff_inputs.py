"""Window manifest selection and bounded reads of the survey's numeric NPZ caches."""
from __future__ import annotations

from collections import OrderedDict
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

from coeff_common import require_train
from gracefo_survey import CACHE_FORMAT, GPS_EPOCH, PRODUCTS, US, gps_midnight


def _nonspace(stream):
    c = stream.read(1)
    while c and c in b" \t\r\n":
        c = stream.read(1)
    return c


def _skip_string(stream):
    """Starting just after an opening quote, skip its escaped UTF-8 bytes."""
    while True:
        c = stream.read(1)
        if c == b'"':
            return
        if not c or c < b" ":
            raise ValueError("Invalid string in window manifest")
        if c == b"\\" and not stream.read(1):
            raise ValueError("Incomplete escape in window manifest")


def _small_label(stream):
    """Only 'split' and 'TRAIN' are compared. Even fully escaped they fit in 32 bytes."""
    start = stream.tell() - 1
    _skip_string(stream)
    end = stream.tell()
    if end - start > 32:
        return None
    stream.seek(start)
    return json.loads(stream.read(end - start))


def _skip_member(stream, first):
    if first == b'"':
        _skip_string(stream)
        return
    if first not in (b"{", b"["):
        if not first or first not in b"-0123456789tfn":
            raise ValueError("Missing value in window manifest")
        c = stream.read(1)
        while c and c not in b" \t\r\n,}]":
            c = stream.read(1)
        if c:
            stream.seek(-1, os.SEEK_CUR)
        return
    closing = [b"}" if first == b"{" else b"]"]
    while closing:
        c = stream.read(1)
        if c == b'"':
            _skip_string(stream)
        elif c in (b"{", b"["):
            if len(closing) >= 1024:
                raise ValueError("Window metadata exceeds JSON nesting allowance")
            closing.append(b"}" if c == b"{" else b"]")
        elif c in (b"}", b"]"):
            if c != closing.pop():
                raise ValueError("Mismatched containers in window manifest")
        elif not c:
            raise ValueError("Unclosed container in window manifest")


def _train_object(stream):
    """Inspect direct member names and the split label, irrespective of key order."""
    is_train = None
    while True:
        if _nonspace(stream) != b'"':
            raise ValueError("Expected a window metadata key")
        key = _small_label(stream)
        if _nonspace(stream) != b":":
            raise ValueError("Expected a colon after a window metadata key")
        first = _nonspace(stream)
        if key == "split":
            if is_train is not None or first != b'"':
                raise ValueError("Duplicate or invalid top-level split")
            is_train = _small_label(stream) == "TRAIN"
        else:
            _skip_member(stream, first)
        sep = _nonspace(stream)
        if sep == b"}":
            if is_train is None:
                raise ValueError("Missing top-level split")
            return is_train
        if sep != b",":
            raise ValueError("Invalid window member separator")


def read_train_manifest(path):
    """Decode only TRAIN records. Buffered byte scans skip other nested payloads."""
    selected = []
    selected_bytes = 0
    with Path(path).open("rb") as stream:
        before = os.fstat(stream.fileno())
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        if stream.read(3) != b"\xef\xbb\xbf":
            stream.seek(0)
        if _nonspace(stream) != b"[":
            raise ValueError("Expected an array of window records")
        first = _nonspace(stream)
        if first != b"]":
            while True:
                if first != b"{":
                    raise ValueError("Expected a window record")
                start = stream.tell() - 1
                if _train_object(stream):
                    size = stream.tell() - start
                    selected_bytes += size
                    # json.loads expands strings, mappings and lists into Python objects.
                    if selected_bytes > 16 * 1024**2:
                        raise ValueError("TRAIN metadata exceeds the memory allowance")
                    stream.seek(start)
                    selected.append(json.loads(stream.read(size)))
                sep = _nonspace(stream)
                if sep == b"]":
                    break
                if sep != b",":
                    raise ValueError("Invalid window record separator")
                first = _nonspace(stream)
        if _nonspace(stream):
            raise ValueError("Unexpected bytes after window manifest")
        after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("Window manifest changed during selection")
    return selected, digest


def gps_day(seconds):
    return (GPS_EPOCH + timedelta(seconds=int(seconds))).date().isoformat()


def days_between(a, b):
    start = (GPS_EPOCH + timedelta(seconds=int(a))).date()
    stop = (GPS_EPOCH + timedelta(seconds=int(b))).date()
    return [(start + timedelta(days=i)).isoformat() for i in range((stop - start).days + 1)]


def train_pairs(manifest, allowed_days, duration, expected_count):
    if not isinstance(manifest, list):
        raise ValueError("Expected the survey's JSON list of paired windows")
    # Selection belongs to read_train_manifest. Reject a contaminated batch
    # even if it already contains the expected number of TRAIN pairs.
    for pair in manifest:
        require_train(pair)
    if not manifest or len(manifest) != expected_count:
        raise ValueError(f"Expected {expected_count} TRAIN pairs, found {len(manifest)}")
    pairs = sorted(manifest, key=lambda pair: pair["t0_gps"])
    last_stop = None
    identifiers = set()
    for pair in pairs:
        a, b = pair["t0_gps"], pair["t1_gps"]
        if (type(a) is not int or type(b) is not int or b - a != duration
                or (last_stop is not None and a < last_stop)
                or not set(days_between(a, b - 1)) <= allowed_days):
            raise ValueError("Invalid, overlapping or out-of-block TRAIN window")
        if pair["window_id"] in identifiers:
            raise ValueError("Duplicate TRAIN pair identifier")
        identifiers.add(pair["window_id"])
        last_stop = b
        for sat in ("C", "D"):
            record = pair[sat]
            require_train(record)
            if (record["satellite"], record["t0_gps"], record["t1_gps"]) != (sat, a, b):
                raise ValueError("Satellite window disagrees with its TRAIN pair")
            for name in PRODUCTS:
                source_days(record, name, sat, allowed_days)
    return pairs


def source_days(record, product, sat, allowed_days):
    require_train(record)
    names = record["files"][product]
    if not isinstance(names, list) or not names:
        raise ValueError(f"Missing {product} source names")
    dates = set()
    for name in names:
        match = re.fullmatch(rf"{product}_(\d{{4}}-\d{{2}}-\d{{2}})_{sat}_04\.txt", name)
        if not match or match[1] not in allowed_days:
            raise ValueError(f"Unexpected {product} source in TRAIN window: {name!r}")
        dates.add(match[1])
    return dates


FIELD_COLUMNS = {"GNI1B": ("t", "pos", "flag"), "MAG1B": ("t", "new", "flag")}
SENSOR_COLUMNS = {
    "SCA1B": ("t", "q"), "IMU1B": ("t", "gyro", "angle", "flag"),
    "MAG1B": ("t", "new", "flag", "b", "current"),
}
COLUMN_WIDTH = {"pos": 3, "q": 4, "b": 3, "current": 6}


def _check_members(path, columns):
    """Bound allocations using NPY headers before numpy materializes a daily array."""
    with ZipFile(path) as archive:
        with archive.open("metadata.npy") as stream:
            if np.lib.format.read_magic(stream) != (1, 0):
                raise ValueError(f"Unexpected survey metadata format in {path}")
            shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
            if (shape != () or dtype.kind != "U" or dtype.itemsize > (1 << 20)
                    or stream.tell() + dtype.itemsize != archive.getinfo("metadata.npy").file_size):
                raise ValueError(f"Invalid survey metadata in {path}")
        total_bytes = 0
        for product, fields in columns.items():
            for key in fields:
                name = f"{product}.{key}.npy"
                with archive.open(name) as stream:
                    version = np.lib.format.read_magic(stream)
                    if version != (1, 0):
                        raise ValueError(f"Unexpected survey NPY version in {name}")
                    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                    tail = (COLUMN_WIDTH[key],) if key in COLUMN_WIDTH else ()
                    kinds = ("iu" if key in ("t", "gyro", "flag") else
                             "b" if key == "new" else "ifu")
                    if (not shape or shape[1:] != tail or shape[0] <= 0
                            or dtype.kind not in kinds or dtype.itemsize > 8):
                        raise ValueError(f"Invalid survey numeric column {name}")
                    size = shape[0] * (tail[0] if tail else 1) * dtype.itemsize
                    if size + stream.tell() != archive.getinfo(name).file_size:
                        raise ValueError(f"Truncated or inconsistent array {name}")
                    total_bytes += size
                    if total_bytes > 128 * 2**20:
                        raise ValueError(f"Daily numeric columns exceed the reader memory budget: {path}")


class WindowReader:
    def __init__(self, cache_dir, sat, allowed_days, columns, padding, overflow_policy, hashes):
        self.root = Path(cache_dir).resolve()
        self.sat = sat
        self.allowed = allowed_days
        self.columns = columns
        self.padding = padding
        self.overflow_policy = overflow_policy
        self.hashes = hashes
        self.daily = OrderedDict()

    def _day(self, date):
        if date not in self.allowed:
            raise ValueError(f"Refusing daily cache outside TRAIN: {date}")
        if date in self.daily:
            self.daily.move_to_end(date)
            return self.daily[date]
        if len(self.daily) >= 2:
            self.daily.popitem(last=False)
        path = self.root / f"{date}_{self.sat}.npz"
        if path.resolve() != path:
            raise ValueError(f"Unexpected linked daily cache: {path}")
        _check_members(path, self.columns)
        with np.load(path, allow_pickle=False) as cache:
            meta = json.loads(cache["metadata"].item())
            expected = {f"{p}_{date}_{self.sat}_04.txt" for p in PRODUCTS}
            hashes = meta["source_sha256"]
            if (meta["format"] != CACHE_FORMAT
                    or meta["imu_fraction_overflow_policy"] != self.overflow_policy
                    or set(hashes) != expected or set(meta["files"]) != expected
                    or any(not re.fullmatch("[a-fA-F0-9]{64}", sha) for sha in hashes.values())):
                raise ValueError(f"Invalid survey cache metadata: {path}")
            previous = self.hashes.setdefault(path.name, hashes)
            if previous != hashes:
                raise ValueError(f"Cache sources changed during inversion: {path}")
            data = {}
            for prod, fields in self.columns.items():
                if not set(fields) <= set(meta["fields"][prod]):
                    raise ValueError(f"Missing {prod} cache columns: {path}")
                rows = {key: cache[f"{prod}.{key}"] for key in fields}
                t = rows["t"]
                if (any(len(v) != len(t) for v in rows.values())
                        or np.any(t[1:] < t[:-1])):
                    raise ValueError(f"Invalid {prod} cache time series: {path}")
                data[prod] = rows
        self.daily[date] = data
        return data

    def window(self, pair):
        require_train(pair)
        record = pair[self.sat]
        require_train(record)
        a, b = pair["t0_gps"] - self.padding, pair["t1_gps"] + self.padding
        in_span = set(days_between(a, b))
        # Boundaries can use overlaps from listed TRAIN files. An adjacent day
        # can supply padding only if it too is an authorized TRAIN date.
        dates = in_span & self.allowed
        for product in self.columns:
            dates |= source_days(record, product, self.sat, self.allowed)
        dates = sorted(dates)
        parts = {prod: [] for prod in self.columns}
        for day in dates:
            for prod, rows in self._day(day).items():
                t = rows["t"]
                sl = slice(t.searchsorted(a * US), t.searchsorted(b * US, side="right"))
                if sl.stop > sl.start:
                    parts[prod].append((day, {k: v[sl] for k, v in rows.items()}))
        products = {prod: _merge_window(chunks, prod) for prod, chunks in parts.items()}
        hashes = {f"{d}_{self.sat}.npz": self.hashes[f"{d}_{self.sat}.npz"] for d in dates}
        return dates, products, hashes


def _merge_window(parts, product):
    if not parts:
        raise ValueError(f"No TRAIN {product} samples for requested window")
    if len(parts) == 1:
        return parts[0][1]
    keys, penalties = [], []
    for day, rows in parts:
        t = rows["t"]
        start = gps_midnight(day) * US
        next_start = start + 86400 * US
        # A matching GPS date wins. Stable source order breaks the remaining ties.
        penalties.append((t < start) | (t >= next_start))
        keys.append(t * 8 + rows["gyro"] if product == "IMU1B" else t)
    key = np.concatenate(keys)
    order = np.lexsort((np.concatenate(penalties), key))
    order = order[np.r_[True, np.diff(key[order]) != 0]]
    return {k: np.concatenate([rows[k] for _, rows in parts])[order] for k in parts[0][1]}


def mag_observations(mag, pair):
    require_train(pair)
    t = mag["t"]
    keep = ((t > pair["t0_gps"] * US) & (t <= pair["t1_gps"] * US)
            & mag["new"] & (mag["flag"] == 0))
    return {k: v[keep] for k, v in mag.items()}
