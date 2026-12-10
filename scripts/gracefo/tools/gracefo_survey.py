"""Survey non-overlapping GRACE-FO windows on contiguous runs of verified GPS days."""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import tempfile
from zipfile import BadZipFile, ZipFile
from time import perf_counter

HERE = Path(__file__).resolve().parent
GPS_EPOCH = datetime(2000, 1, 1, 12)
UTC_AT_GPS_ZERO_2019 = datetime(2000, 1, 1, 11, 59, 47, tzinfo=timezone.utc) - timedelta(seconds=5)
US = 1_000_000
SATELLITES = {"C": "GF1", "D": "GF2"}
VARIANTS = ("a_one_camera", "b_two_cameras", "c_no_torquer_saturation", "old_kit_reference")
PRODUCTS = ("SCA1B", "IMU1B", "MAG1B", "GNI1B")
DEVELOPMENT_SPLITS = {"TRAIN", "VAL"}


CACHE_FORMAT = 2


def gps_midnight(day):
    return int((datetime.combine(date.fromisoformat(day), time()) - GPS_EPOCH).total_seconds())


def _is_file(path):
    # Permission and other I/O failures must reach the caller, even for missing-day checks.
    try:
        mode = path.stat().st_mode
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(mode):
        raise ValueError(f"Expected a regular file at {path}")
    return True


def _checksum_entries(path):
    entries = {}
    if _is_file(path):
        with path.open(encoding="ascii") as stream:
            for line in stream:
                match = re.fullmatch(r"\s*([0-9a-fA-F]{32})\s+\*?(?:\./)?(\S+)\s*", line)
                if match:
                    digest, name = match.groups()
                    if name in entries and entries[name] != digest.lower():
                        entries[name] = "conflicting entries"
                    else:
                        entries[name] = digest.lower()
    return entries


def _hashes(path):
    md5 = hashlib.md5(usedforsecurity=False)
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            md5.update(data)
            sha.update(data)
    return md5.hexdigest(), sha.hexdigest()


class _HashReader(io.RawIOBase):
    """Digest the exact bytes passed to the parser on a cache miss."""

    def __init__(self, source):
        super().__init__()
        self.source = source
        self.sha = hashlib.sha256()

    def readable(self):
        return True

    def readinto(self, buffer):
        count = self.source.readinto(buffer)
        self.sha.update(memoryview(buffer)[:count])
        return count


def _read_header(stream):
    count = None
    for line in stream:
        if line.strip() == b"# End of YAML header":
            return count
        match = re.match(rb"\s*(?:#\s*)?num_records\s*:\s*[\"']?(\d+)", line)
        if match:
            count = int(match.group(1))
    raise ValueError("Missing '# End of YAML header'")


def _flags(series):
    codes = series.cat.codes.to_numpy()
    if (codes < 0).any():
        raise ValueError("Invalid eight-bit quality flag")
    return codes.astype(np.uint8)


def _mag_new(b):
    # Native row parity is zero-based and is evaluated before sorting or clipping.
    repeat = np.all(b[1:] == b[:-1], axis=1)
    if repeat.size < 2:
        raise ValueError("Not enough MAG rows to determine repeated-row parity")
    fractions = [float(repeat[1::2].mean()), float(repeat[0::2].mean())]
    candidates = [p for p in (0, 1) if fractions[p] > .99 and fractions[1-p] < .01]
    if len(candidates) != 1:
        raise ValueError(f"MAG repeated-row parity is inconclusive (even, odd) {fractions}")
    parity = candidates[0]
    new = np.arange(len(b)) % 2 != parity
    new[0] = False
    return new, {"repeated_parity_zero_based": parity,
                 "same_b_fraction_even": fractions[0], "same_b_fraction_odd": fractions[1],
                 "first_row_policy": "always excluded"}


# Integer and categorical types are explicit so leading zeroes in flags survive ingestion.
_SCHEMAS = {
    "SCA1B": (9, 1, None, {0: "int64", 1: "category", 2: "int64"}),
    "IMU1B": (7, 3, (2, "G"), {0: "int64", 1: "int64", 2: "category", 3: "category", 4: "int64"}),
    "MAG1B": (18, 2, (3, "G"), {0: "int64", 1: "int64", 2: "category", 3: "category"}),
    "GNI1B": (16, 1, (2, "I"), {0: "int64", 1: "category", 2: "category"}),
}


def _native_table(path, product, satellite, expected_sha):
    ncol, sat_col, frame, special = _SCHEMAS[product]
    dtypes = {i: np.float64 for i in range(ncol)}
    dtypes.update(special)
    dtypes[ncol-1] = pd.CategoricalDtype([format(n, "08b") for n in range(256)])
    with path.open("rb", buffering=0) as source:
        reader = _HashReader(source)
        with io.BufferedReader(reader) as stream:
            declared = _read_header(stream)
            try:
                df = pd.read_csv(stream, sep=r"\s+", header=None, dtype=dtypes,
                                 engine="c", keep_default_na=False, low_memory=False)
            except pd.errors.EmptyDataError:
                df = pd.DataFrame({col: pd.Series(dtype=kind) for col, kind in dtypes.items()})
        if reader.sha.hexdigest() != expected_sha:
            raise ValueError("Source changed between checksum verification and parsing")
    if df.shape[1] != ncol or not df[sat_col].eq(satellite).all():
        raise ValueError("Invalid native column count or satellite identifier")
    if frame and not df[frame[0]].eq(frame[1]).all():
        raise ValueError("Unexpected reference frame or time reference")
    return df, {"header_num_records": declared, "actual_rows": len(df)}


def _parse_product(path, product, satellite, expected_sha, overflow_policy):
    df, info = _native_table(path, product, satellite, expected_sha)
    if product == "IMU1B":
        normal = df[1].between(0, US - 1)
        carry = (df[1] == US) & (overflow_policy == "next_second")
        valid = normal | carry
        info["invalid_microsecond_rows"] = int((~normal).sum())
        info["normalized_microsecond_rows"] = int(carry.sum())
        info["dropped_microsecond_rows"] = int((~valid).sum())
        if not valid.all():
            df = df.loc[valid]
    rows = {"t": df[0].to_numpy() * US, "flag": _flags(df.iloc[:, -1])}
    if product in ("IMU1B", "MAG1B"):
        # Adding exactly US carries into the next whole second before duplicate detection.
        rows["t"] += df[1].to_numpy()
    if product == "SCA1B":
        ids = df[2].to_numpy()
        if np.any((ids < 0) | (ids > 255)):
            raise ValueError("SCA identifier out of range")
        rows.update(id=ids.astype(np.uint8), q=df.loc[:, 3:6].to_numpy(), rss=df[7].to_numpy())
    elif product == "IMU1B":
        gyros = df[4].to_numpy()
        if np.any((gyros < 1) | (gyros > 4)):
            raise ValueError("Invalid gyro identifier")
        rows.update(gyro=gyros.astype(np.uint8), angle=df[5].to_numpy())
    elif product == "MAG1B":
        frac = df[1].to_numpy()
        if not frac.size:
            raise ValueError("Empty MAG file has no observable fraction or repeated-row phase")
        fmax = int(frac.max())
        if frac.min() < 0 or not (US // 10 <= fmax < US):
            raise ValueError(f"MAG fraction inconsistent with microseconds; maximum {fmax}")
        rows.update(b=df.loc[:, 4:6].to_numpy(), current=df.loc[:, 7:12].to_numpy(),
                    calibration=df.loc[:, 13:16].to_numpy())
        rows["new"], info["mag_phase"] = _mag_new(rows["b"])
        info["mag_fraction"] = {"unit": "microseconds", "maximum": fmax}
    else:
        rows.update(pos=df.loc[:, 3:5].to_numpy(), pos_error=df.loc[:, 6:8].to_numpy(),
                    vel=df.loc[:, 9:11].to_numpy(), vel_error=df.loc[:, 12:14].to_numpy())
    for key, values in rows.items():
        if values.dtype.kind == "f" and not np.isfinite(values).all():
            raise ValueError(f"Nonfinite values in {product} {key}")
    keys = _keys(rows)
    if np.any(keys[1:] < keys[:-1]):
        order = np.argsort(keys, kind="stable")
        rows = {k: v[order] for k, v in rows.items()}
        keys = keys[order]
    if np.any(keys[1:] == keys[:-1]):
        raise ValueError("Duplicate timestamp/channel within a native file")
    info["retained_rows"] = len(keys)
    return rows, info


def _keys(rows):
    return rows["t"]*8 + rows["gyro"] if "gyro" in rows else rows["t"]


def _read_meta(path, hashes, overflow_policy):
    if _is_file(path):
        try:
            with np.load(path, allow_pickle=False) as cache:
                meta = json.loads(cache["metadata"].item())
                if (meta["format"] == CACHE_FORMAT and meta["source_sha256"] == hashes
                        and meta["imu_fraction_overflow_policy"] == overflow_policy):
                    fields = meta["fields"]
                    valid = set(fields) == set(PRODUCTS) and set(meta["files"]) == set(hashes)
                    valid = valid and all(f"{p}.{k}" in cache.files for p in fields for k in fields[p])
                    if valid:
                        # NpzFile reads lazily. A valid metadata member can accompany damaged arrays.
                        with ZipFile(path) as archive:
                            if archive.testzip() is None:
                                return meta
        except (BadZipFile, EOFError, ValueError, KeyError, TypeError):
            pass
    return None


def _build_cache(path, day_path, hashes, satellite, overflow_policy):
    payload = {}
    meta = {"format": CACHE_FORMAT, "source_sha256": hashes, "fields": {}, "files": {},
            "imu_fraction_overflow_policy": overflow_policy}
    for filename in hashes:
        product = filename.split("_")[0]
        try:
            rows, info = _parse_product(day_path / filename, product, satellite, hashes[filename], overflow_policy)
        except (ValueError, IndexError, OverflowError) as exc:
            raise ValueError(f"{filename}: {exc}") from exc
        meta["files"][filename] = info
        meta["fields"][product] = list(rows)
        payload.update({f"{product}.{k}": v for k, v in rows.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    part = tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False)
    try:
        with part:
            np.savez(part, metadata=json.dumps(meta), **payload)
        os.replace(part.name, path)
    finally:
        Path(part.name).unlink(missing_ok=True)
    return meta


def prepare_day(root, date_iso, cache_dir, overflow_policy):
    """Verify all eight files, then atomically cache each satellite's four products."""
    if date.fromisoformat(date_iso).isoformat() != date_iso:
        raise ValueError(f"Invalid ISO date {date_iso!r}")
    day_path = Path(root) / date_iso
    manifest = day_path / "checksum"
    entries = _checksum_entries(manifest)
    meta = {"date": date_iso, "status": "ok", "files": {}, "cache": {},
            "checksum_present": _is_file(manifest)}
    all_hashes = {}
    for sat in "CD":
        hashes = {}
        for product in PRODUCTS:
            name = f"{product}_{date_iso}_{sat}_04.txt"
            path = day_path / name
            expected = entries.get(name)
            present = _is_file(path)
            actual, sha = _hashes(path) if present else (None, None)
            ok = actual is not None and expected == actual
            meta["files"][name] = {"present": present, "md5_expected": expected,
                                   "md5_actual": actual, "md5_ok": ok, "sha256": sha,
                                   "header_num_records": None, "actual_rows": None}
            if not present:
                meta["status"] = "missing_files"
            elif not ok and meta["status"] == "ok":
                meta["status"] = "md5_failed"
            hashes[name] = sha
        all_hashes[sat] = hashes
    if meta["status"] != "ok":
        # Audit row counts even on an excluded date, without decoding sensor values.
        for name, info in meta["files"].items():
            if info["present"]:
                with (day_path / name).open("rb") as stream:
                    try:
                        info["header_num_records"] = _read_header(stream)
                    except ValueError:
                        info["row_count_error"] = "Missing end of header"
                    else:
                        info["actual_rows"] = sum(1 for line in stream if line.strip())
        return {}, meta
    paths = {}
    for sat, hashes in all_hashes.items():
        path = Path(cache_dir) / f"{date_iso}_{sat}.npz"
        parsed = _read_meta(path, hashes, overflow_policy)
        meta["cache"][sat] = "hit" if parsed is not None else "rebuilt"
        if parsed is None:
            parsed = _build_cache(path, day_path, hashes, sat, overflow_policy)
        for name, info in parsed["files"].items():
            meta["files"][name].update(info)
        paths[sat] = path
    return paths, meta


def read_sat_cache(path):
    with np.load(path, allow_pickle=False) as cache:
        fields = json.loads(cache["metadata"].item())["fields"]
        return {p: {k: cache[f"{p}.{k}"] for k in keys} for p, keys in fields.items()}


def _overlap(left, right, left_day, right_day, info, split):
    """Compare every native value at matching times (and gyro IDs for IMU)."""
    lt, rt = left["t"], right["t"]
    if not len(lt) or not len(rt):
        return None
    lo, hi = max(lt[0], rt[0]), min(lt[-1], rt[-1])
    if lo > hi:
        return None
    la, lb = lt.searchsorted(lo), lt.searchsorted(hi, "right")
    ra, rb = rt.searchsorted(lo), rt.searchsorted(hi, "right")
    lk, rk = lt[la:lb], rt[ra:rb]
    if "gyro" in left:
        lk = lk*8 + left["gyro"][la:lb]
        rk = rk*8 + right["gyro"][ra:rb]
    _, il, ir = np.intersect1d(lk, rk, assume_unique=True, return_indices=True)
    if not len(il):
        return None
    il += la
    ir += ra
    different = np.zeros(len(il), bool)
    pair = {"files_dates": [left_day, right_day], "duplicate_rows_compared": len(il)}
    maxima = {}
    for field in left:
        if field in ("t", "gyro", "new", "file_idx"):
            continue
        a, b = left[field][il], right[field][ir]
        different |= np.any((a != b).reshape(len(a), -1), axis=1)
        if split != "TEST":
            delta = np.abs(a.astype(np.float64) - b)
            maxima[field] = delta.max(axis=0).tolist()
    pair["differing_rows"] = int(different.sum())
    info["duplicate_rows_compared"] += len(il)
    info["differing_rows"] += pair["differing_rows"]
    if split != "TEST":
        pair["maximum_abs_difference_by_column"] = maxima
        for field, value in maxima.items():
            previous = info["maximum_abs_difference_by_column"].get(field, value)
            info["maximum_abs_difference_by_column"][field] = np.maximum(previous, value).tolist()
    info["pairs"].append(pair)
    return il, ir


def _merge_product(parts, dates, starts, stop, split):
    # The final midnight may serve as an endpoint. No earlier/later rows participate.
    clipped = []
    for rows in parts:
        t = rows["t"]
        a, b = t.searchsorted(starts[0]), t.searchsorted(stop, "right")
        clipped.append({k: v[a:b] for k, v in rows.items()})
    info = {"duplicate_rows_compared": 0, "differing_rows": 0, "pairs": []}
    if split != "TEST":
        info["maximum_abs_difference_by_column"] = {}
    keep = [np.ones(len(rows["t"]), bool) for rows in clipped]
    for j, right in enumerate(clipped):
        for i, left in enumerate(clipped[:j]):
            overlap = _overlap(left, right, dates[i], dates[j], info, split)
            if overlap is None:
                continue
            il, ir = overlap
            times = right["t"][ir]
            # If neither file owns the GPS date, prefer the earlier source file.
            right_owns = (times >= starts[j]) & (times < (starts[j+1] if j+1 < len(starts) else stop))
            keep[i][il[right_owns]] = False
            keep[j][ir[~right_owns]] = False
    retained = []
    for idx, (rows, mask) in enumerate(zip(clipped, keep)):
        selected = rows if mask.all() else {k: v[mask] for k, v in rows.items()}
        retained.append({**selected, "file_idx": np.full(len(selected["t"]), idx, dtype=np.int16)})
    if len(retained) == 1:
        return retained[0], info
    merged = {k: np.concatenate([r[k] for r in retained]) for k in retained[0]}
    nonempty = [r["t"] for r in retained if len(r["t"])]
    if any(a[-1] >= b[0] for a, b in zip(nonempty, nonempty[1:])):
        order = np.argsort(_keys(merged), kind="stable")
        merged = {k: v[order] for k, v in merged.items()}
    return merged, info


def merge_days(day_products, dates, split):
    """Merge one satellite's consecutive dates, preserving winning source indices."""
    if not dates or len(day_products) != len(dates):
        raise ValueError("Product/date list length mismatch")
    days = [date.fromisoformat(d) for d in dates]
    if any(b-a != timedelta(days=1) for a, b in zip(days, days[1:])):
        raise ValueError("Cannot merge across a missing date")
    starts = [gps_midnight(d)*US for d in dates]
    stop = gps_midnight((days[-1] + timedelta(days=1)).isoformat())*US
    products, overlaps = {}, {}
    for product in PRODUCTS:
        products[product], overlaps[product] = _merge_product(
            [p[product] for p in day_products], dates, starts, stop, split)
    return products, overlaps


GYRO_CAUSES = ("gyro_gap", "gyro_time_flag", "gyro_spike", "gyro_unhandled_wrap")
MAG_CAUSES = ("mag_no_new", "mag_multiple_new", "mag_bad_flag")


def _counts(values):
    keys, counts = np.unique(values, return_counts=True)
    return {str(int(key)): int(count) for key, count in zip(keys, counts)}


def _integer_samples(product, grid):
    """Map SCA/GNI samples at both boundaries, including the final right endpoint."""
    t = product.get("t", np.empty(0, dtype=np.int64))
    first = t.searchsorted(grid[0] * US)
    last = t.searchsorted(grid[-1] * US, side="right")
    indices = t[first:last] // US - grid[0]
    present = np.zeros(len(grid), dtype=bool)
    present[indices] = True
    return present, indices, slice(first, last)


def _sca(product, grid, masks, diagnostics):
    present, indices, rows = _integer_samples(product, grid)
    ids = np.zeros(len(grid), dtype=np.int16)
    flags = np.zeros(len(grid), dtype=np.uint8)
    if indices.size:
        ids[indices] = product["id"][rows]
        flags[indices] = product["flag"][rows]
    star_id = ((1 <= ids) & (ids <= 7)) | ((17 <= ids) & (ids <= 23))
    cameras = np.array([0, 1, 1, 2, 1, 2, 2, 3], dtype=np.uint8)[ids & 7]
    bit1 = (flags & 2) != 0

    def either(bad):
        return bad[:-1] | bad[1:]

    def both(good):
        return good[:-1] & good[1:]

    a = present & star_id & ~bit1
    b = a & (cameras >= 2)
    masks.update(
        sca_present=both(present),
        sca_ok_a=both(a),
        sca_ok_b=both(b),
        sca_ok_old=both(b & (flags == 0)),
        sca_imu_only=either(present & (ids == 16)),
        sca_invalid_id=either(present & ~star_id & (ids != 16)),
        sca_imu_interpolation=either(present & bit1),
        sca_fewer_two=either(present & (cameras < 2)),
        sca_nonzero_flag=either(present & (flags != 0)),
        sca_bit0=(flags[:-1] & 1) != 0,
        sca_bit3=(flags[:-1] & 8) != 0,
    )
    masks["sca_missing"] = ~masks["sca_present"]
    for count in (1, 2, 3):
        masks[f"sca_camera_{count}"] = star_id[:-1] & (cameras[:-1] == count)
    diagnostics["sca_id_seconds"] = _counts(ids[:-1][present[:-1]])
    for bit in (0, 3):
        diagnostics[f"sca_bit{bit}_seconds"] = int(masks[f"sca_bit{bit}"].sum())


def _touched_seconds(left, right, grid):
    """Positive-duration intersections of [left,right] with integer-second cells."""
    n = len(grid) - 1
    if not left.size:
        return np.zeros(n, dtype=bool)
    lo = np.clip(left // US - grid[0], 0, n)
    hi = np.clip((right + US - 1) // US - grid[0], 0, n)
    delta = np.bincount(lo, minlength=n + 1) - np.bincount(hi, minlength=n + 1)
    return np.cumsum(delta[:-1]) > 0


def _gyro_increments(t, angle, dt, time_bad, long_gap, satellite, gyro, split, limits):
    delta = np.diff(np.asarray(angle, dtype=np.float64))
    candidate = np.abs(delta) > limits["wrap_candidate_deg"]
    width = limits["wrap_width_deg"].get(str(gyro))
    corrected = delta.copy()
    if width is None:
        corrected[candidate] = np.nan
    else:
        corrected[candidate] -= np.sign(delta[candidate]) * width
    rate = corrected * US / dt
    speed = np.abs(rate)
    spike = speed > limits["max_gyro_rate_deg_s"]
    unresolved = candidate.copy()
    usable_neighbor = ~(candidate | time_bad | long_gap)
    events = []
    for i in np.flatnonzero(candidate):
        # The candidate itself is excluded by usable_neighbor.
        near = slice(max(0, i - 8), i + 9)
        neighbors = rate[near][usable_neighbor[near]]
        median = float(np.median(neighbors)) if neighbors.size else None
        residual = float(rate[i] - median) if width is not None and median is not None else None
        accepted = (residual is not None and abs(residual) <= limits["wrap_rate_tolerance_deg_s"]
                    and not spike[i])
        unresolved[i] = not accepted
        event = dict(satellite=satellite, gyro=gyro, start_gps=float(t[i] / US),
                     t_gps=float(t[i + 1] / US), accepted=bool(accepted))
        if split in DEVELOPMENT_SPLITS:
            event.update(
                width_deg=width, rate_residual_deg_s=residual, delta_deg=float(delta[i]),
                corrected_delta_deg=float(corrected[i]) if width is not None else None,
                measured_width_deg=float(abs(delta[i] - median * dt[i] / US)) if median is not None else None,
                interval_good=bool(accepted and not long_gap[i]
                                   and not (limits["gyro_time_flag_bad"] and time_bad[i])),
            )
        events.append(event)
    return speed, spike, unresolved, events


def _gyro(product, grid, masks, diagnostics, satellite, split, limits):
    seconds = grid[:-1]
    n = len(seconds)
    for name in GYRO_CAUSES:
        masks[name] = np.zeros(n, dtype=bool)
    events = []
    reference_counts = {}
    combination = np.zeros(n, dtype=np.uint8)
    max_gap_us = round(limits["max_gyro_gap_s"] * US)
    body_max = None
    empty = np.empty(0, dtype=np.int64)
    ids = product.get("gyro", empty)
    body_t = product.get("t", empty)[ids == 4]
    body_channels = np.zeros(len(body_t), dtype=np.uint8)
    for k in range(1, 5):
        select = ids == k
        t = product.get("t", empty)[select]
        angle = product.get("angle", empty)[select]
        flag = product.get("flag", empty)[select]
        dt = np.diff(t)
        if np.any(dt <= 0):
            raise ValueError(f"{satellite} gyro {k}: non-increasing time after merge")
        left, right = t[:-1], t[1:]
        time_bad = ((flag[:-1] | flag[1:]) & 0b11000000) != 0
        long_gap = dt > max_gap_us
        speed, spike, unresolved, gyro_events = _gyro_increments(
            t, angle, dt, time_bad, long_gap, satellite, k, split, limits)
        events.extend(gyro_events)
        # At a gyro 4 epoch admit each channel only if a good native interval covers it.
        # An exact native sample may be the right or the left end of that interval.
        if len(t) >= 2:
            good_interval = ~(long_gap | spike | unresolved)
            if limits["gyro_time_flag_bad"]:
                good_interval &= ~time_bad
            after = t.searchsorted(body_t, side="left")
            before = np.clip(after - 1, 0, len(t) - 2)
            exact = np.minimum(after, len(t) - 1)
            supported = (t[before] <= body_t) & (body_t <= t[before + 1]) & good_interval[before]
            supported |= ((t[exact] == body_t) & (after < len(t) - 1)
                          & good_interval[np.minimum(exact, len(t) - 2)])
            body_channels[supported] |= 1 << (k - 1)
        gap = _touched_seconds(left[long_gap], right[long_gap], grid)
        if t.size:
            gap |= (seconds * US < t[0]) | ((seconds + 1) * US > t[-1])
        else:
            gap[:] = True
        defects = {
            "gyro_gap": gap,
            "gyro_time_flag": _touched_seconds(left[time_bad], right[time_bad], grid),
            "gyro_spike": _touched_seconds(left[spike], right[spike], grid),
            "gyro_unhandled_wrap": _touched_seconds(left[unresolved], right[unresolved], grid),
        }
        good = np.ones(n, dtype=bool)
        for name, bad in defects.items():
            masks[name] |= bad
            if name != "gyro_time_flag" or limits["gyro_time_flag_bad"]:
                good &= ~bad
        combination[good] |= 1 << (k - 1)
        in_grid = (right > grid[0] * US) & (left < grid[-1] * US)
        if split in ("TRAIN", "VAL"):
            reference_counts[str(k)] = int(np.count_nonzero(
                in_grid & (speed > limits["reference_gyro_rate_deg_s"])
            ))
        if k == 4:
            masks["body_grid_gap"] = gap
            if in_grid.any():
                body_max = float(np.max(dt, where=in_grid, initial=0) / US)
    masks["gyro_ok"] = (combination == 0b1111) & ~masks["body_grid_gap"]
    # The inversion only admits complete four-gyro observations.
    body_supported = body_channels == 0b1111
    accepted = body_channels[body_supported]
    diagnostics["body_combinations"] = [
        "".join(str(k) for k in range(1, 5) if code & (1 << (k - 1)))
        for code in np.unique(accepted)
    ]
    diagnostics["body_combination_switches"] = int(np.count_nonzero(np.diff(accepted)))
    diagnostics["body_grid_bad_gap_seconds"] = int(masks["body_grid_gap"].sum())
    diagnostics["gyro_time_flag_seconds"] = int(masks["gyro_time_flag"].sum())
    diagnostics["body_grid_max_interval_s"] = body_max
    combined_t = body_t[body_supported]
    body_steps = np.diff(combined_t)
    diagnostics["combined_body_grid_sample_count"] = len(combined_t)
    diagnostics["combined_body_grid_max_interval_s"] = float(body_steps.max() / US) if body_steps.size else None
    diagnostics["combined_body_grid_long_intervals"] = int(np.count_nonzero(body_steps > max_gap_us))
    if split in ("TRAIN", "VAL"):
        diagnostics["gyro_reference_rate_exceeded_intervals"] = reference_counts
    events.sort(key=lambda event: (event["t_gps"], event["gyro"]))
    return events


def _mag(product, grid, masks, diagnostics, limits):
    times = product.get("t", np.empty(0, dtype=np.int64))
    # A sample exactly at s+1 belongs to (s,s+1].
    first = times.searchsorted(grid[0] * US, side="right")
    last = times.searchsorted(grid[-1] * US, side="right")
    rows = slice(first, last)
    t = times[rows]
    ix = (t - 1) // US - grid[0]
    new = product.get("new", np.empty(0, dtype=bool))[rows]
    flag = product.get("flag", np.empty(0, dtype=np.uint8))[rows]
    n = len(grid) - 1
    counts = np.bincount(ix[new], minlength=n)
    masks["mag_no_new"] = counts == 0
    masks["mag_multiple_new"] = counts >= 2
    bad_bits = 0xff if limits["mag_flag_must_be_zero"] else 0x3f
    masks["mag_bad_flag"] = np.bincount(ix[new & ((flag & bad_bits) != 0)], minlength=n) != 0
    masks["mag_ok"] = (counts == 1) & ~masks["mag_bad_flag"]
    current = product.get("current", np.empty((0, 6)))[rows]
    sat_rows = np.zeros(t.size, dtype=bool)
    for channel in current.T:
        sat_rows |= np.abs(channel) >= limits["mag_saturation_candidate_mA"]
    masks["torq_sat"] = np.bincount(ix[sat_rows], minlength=n) != 0
    all_rows = slice(times.searchsorted(grid[0] * US), last)
    all_flags = product.get("flag", np.empty(0, dtype=np.uint8))[all_rows]
    all_new = product.get("new", np.empty(0, dtype=bool))[all_rows]
    diagnostics["mag_nonzero_flag_rows"] = _counts(all_flags[all_flags != 0])
    dt = np.diff(times[all_rows][all_new])
    diagnostics["mag_new_interval_min_s"] = float(dt.min() / US) if dt.size else None
    diagnostics["mag_new_interval_max_s"] = float(dt.max() / US) if dt.size else None


def build_masks(products, start_gps, stop_gps, satellite, split, limits):
    """Build masks within one contiguous file run; stop_gps is the last endpoint."""
    grid = np.arange(start_gps, stop_gps + 1, dtype=np.int64)
    masks = {"s_gps": grid[:-1]}
    diagnostics = {}
    _sca(products.get("SCA1B", {}), grid, masks, diagnostics)
    events = _gyro(products.get("IMU1B", {}), grid, masks, diagnostics, satellite, split, limits)
    _mag(products.get("MAG1B", {}), grid, masks, diagnostics, limits)
    present, _, _ = _integer_samples(products.get("GNI1B", {}), grid)
    masks["gni_at_s"] = present[:-1]
    masks["gni_ok"] = present[:-1] & present[1:]
    masks["gni_missing"] = ~masks["gni_ok"]
    common = masks["gyro_ok"] & masks["mag_ok"] & masks["gni_ok"]
    masks[VARIANTS[0]] = common & masks["sca_ok_a"]
    masks[VARIANTS[1]] = common & masks["sca_ok_b"]
    masks[VARIANTS[2]] = masks[VARIANTS[0]] & ~masks["torq_sat"]
    masks[VARIANTS[3]] = common & masks["sca_ok_old"]
    return masks, diagnostics, events


def candidate_starts(mask, gyro_ok, partner_gni_at_s, window_seconds, history_seconds):
    """Check every possible start, counting partner exclusions before greedy selection."""
    n = len(mask)
    eligible = np.zeros(n, dtype=bool)
    starts = np.arange(history_seconds, n - window_seconds + 1, dtype=np.int64)
    if not starts.size:
        return eligible, 0
    failures = np.concatenate(([0], np.cumsum(~mask, dtype=np.int64)))
    gyro_failures = np.concatenate(([0], np.cumsum(~gyro_ok, dtype=np.int64)))
    allowed = (
        (failures[starts + window_seconds] == failures[starts])
        & (gyro_failures[starts] == gyro_failures[starts - history_seconds])
    )
    blocked = int(np.count_nonzero(allowed & ~partner_gni_at_s[starts]))
    eligible[starts] = allowed & partner_gni_at_s[starts]
    return eligible, blocked


def greedy_starts(eligible, window_seconds):
    """Return earliest nonoverlapping starts as offsets into the second grid."""
    available = np.flatnonzero(eligible)
    result = []
    i = 0
    while i < len(available):
        start = available[i]
        result.append(start)
        i = np.searchsorted(available, start + window_seconds)
    return np.asarray(result, dtype=np.int64)


def loss_counts(masks, variant, selected_count, nblocked, limits):
    """Exclusive counts are relative to every active failure at the same resolution."""
    causes = ["sca_missing", "sca_imu_only", "sca_invalid_id", "sca_imu_interpolation"]
    if variant in (VARIANTS[1], VARIANTS[3]):
        causes.append("sca_fewer_two")
    if variant == VARIANTS[3]:
        causes.append("sca_nonzero_flag")
    gyro_causes = [c for c in GYRO_CAUSES if c != "gyro_time_flag" or limits["gyro_time_flag_bad"]]
    causes.extend((*gyro_causes, *MAG_CAUSES, "gni_missing"))
    if variant == VARIANTS[2]:
        causes.append("torq_sat")
    count = np.zeros(len(masks[variant]), dtype=np.uint8)
    for name in causes:
        count += masks[name]
    if not np.array_equal(count == 0, masks[variant]):
        raise ValueError(f"Unaccounted quality failure in {variant}")
    sole = count == 1
    breakdown = {
        name: {"failed_seconds": int(masks[name].sum()),
               "only_cause_seconds": int(np.count_nonzero(sole & masks[name]))}
        for name in causes
    }
    if not limits["gyro_time_flag_bad"]:
        breakdown["gyro_time_flag"] = {"failed_seconds": 0, "only_cause_seconds": 0}
    groups = {}
    for group, members in (("gyro_bad", gyro_causes), ("mag_bad", MAG_CAUSES)):
        grouped = np.zeros_like(count)
        for name in members:
            grouped += masks[name]
        affected = grouped > 0
        groups[group] = dict(
            failed_seconds=int(affected.sum()),
            only_cause_seconds=int(np.count_nonzero(affected & (count == grouped))),
        )
    all_true = int(masks[variant].sum())
    used = int(selected_count * limits["window_seconds"])
    return dict(
        causes=breakdown, groups=groups, all_true_seconds=all_true, used_seconds=used,
        unused_true_seconds=all_true - used, partner_gni_blocked_starts=int(nblocked),
    )


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("extracted-root", "config", "kit-analysis-json", "cache-dir", "out-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    return parser.parse_args()


def read_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def writable_directory(path, extracted):
    path = path.resolve()
    if path.is_relative_to(extracted) or extracted.is_relative_to(path):
        raise ValueError(f"Write directory must be outside the inputs: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_result(path, value, *, arrays=False):
    mode = "wb" if arrays else "w"
    options = {} if arrays else {"encoding": "utf-8"}
    with tempfile.NamedTemporaryFile(mode, dir=path.parent, delete=False, **options) as stream:
        tmp = Path(stream.name)
        try:
            if arrays:
                np.savez_compressed(stream, **value)
            else:
                json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
                stream.write("\n")
            stream.close()
            tmp.replace(path)
        finally:
            stream.close()
            tmp.unlink(missing_ok=True)


def checked_config(config):
    blocks, limits = config["blocks"], config["limits"]
    if not blocks or blocks.keys() - (DEVELOPMENT_SPLITS | {"TEST"}):
        raise ValueError("Expected TRAIN, VAL or TEST date lists")
    seen = set()
    for split, days in blocks.items():
        if not isinstance(days, list) or any(date.fromisoformat(d).isoformat() != d for d in days):
            raise ValueError(f"Expected a list of ISO dates for {split}")
        if days != sorted(set(days)) or seen.intersection(days):
            raise ValueError(f"Overlapping or unordered dates in {split}")
        seen.update(days)
    for name in ("window_seconds", "history_seconds"):
        if type(limits[name]) is not int or limits[name] < (1 if name == "window_seconds" else 0):
            raise ValueError(f"Invalid {name}")
    for name in ("max_gyro_gap_s", "wrap_candidate_deg", "max_gyro_rate_deg_s",
                 "reference_gyro_rate_deg_s", "mag_saturation_candidate_mA", "current_step_mA"):
        if type(limits[name]) not in (int, float) or not np.isfinite(limits[name]) or limits[name] <= 0:
            raise ValueError(f"Invalid {name}")
    if limits["imu_fraction_overflow_policy"] not in ("next_second", "drop"):
        raise ValueError("Invalid imu_fraction_overflow_policy")
    for name in ("gyro_time_flag_bad", "mag_flag_must_be_zero"):
        if type(limits[name]) is not bool:
            raise ValueError(f"Invalid {name}")
    widths = limits["wrap_width_deg"]
    if not isinstance(widths, dict) or widths.keys() - {"1", "2", "3", "4"}:
        raise ValueError("Expected wrap_width_deg keyed by gyro number")
    if any(type(w) not in (int, float) or not np.isfinite(w) or w <= 0 for w in widths.values()):
        raise ValueError("Invalid gyro wrap width")
    if not isinstance(limits["wrap_width_source"], str) or not limits["wrap_width_source"].strip():
        raise ValueError("Missing wrap_width_source")
    tolerance = limits["wrap_rate_tolerance_deg_s"]
    if type(tolerance) not in (int, float) or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid wrap_rate_tolerance_deg_s")
    return blocks, limits


def kit_geometry(kit, limits):
    """Resolve named H and R matrices with a satellite qualifier in their JSON path."""
    leaves = []

    def visit(value, path):
        if isinstance(value, dict):
            for key, child in value.items():
                visit(child, (*path, key))
        else:
            leaves.append((path, value))

    visit(kit, ())
    thresholds = [value for path, value in leaves if path[-1] == "mag_saturation_candidate_mA"]
    if not thresholds or any(float(v) != limits["mag_saturation_candidate_mA"] for v in thresholds):
        raise ValueError("Survey and kit mag_saturation_candidate_mA must agree")
    result = {}
    for sat, label in SATELLITES.items():
        result[sat] = {}
        for symbol in ("H", "R"):
            matches = []
            for path, value in leaves:
                if not isinstance(value, list):
                    continue
                tokens = re.findall(r"[a-z0-9]+", "/".join(path).lower())
                if symbol.lower() not in tokens or not ({sat.lower(), label.lower()} & set(tokens)):
                    continue
                matrix = np.asarray(value, dtype=float)
                if matrix.ndim != 2 or not np.isfinite(matrix).all():
                    raise ValueError(f"Invalid kit matrix at {'/'.join(path)}")
                matches.append((path, matrix))
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one kit {symbol} matrix for {sat}, found {len(matches)}")
            path, matrix = matches[0]
            if min(matrix.shape) < 3 or np.linalg.matrix_rank(matrix) < 3:
                raise ValueError(f"Invalid three-axis geometry at {'/'.join(path)}")
            result[sat][symbol] = {"json_path": list(path), "shape": list(matrix.shape)}
    return result


def contiguous_runs(days, available):
    group = []
    for day in days:
        if day not in available:
            if group:
                yield group
                group = []
            continue
        if group and date.fromisoformat(day) != date.fromisoformat(group[-1]) + timedelta(days=1):
            yield group
            group = []
        group.append(day)
    if group:
        yield group


def interval_slice(times, left, right, *, open_left=False):
    lo = times.searchsorted(left, side="right" if open_left else "left")
    hi = times.searchsorted(right, side="right")
    return slice(lo, hi)


def unit(vector):
    length = np.linalg.norm(vector, axis=-1, keepdims=True)
    if np.any(length == 0):
        raise ValueError("Undefined nominal attitude for degenerate GNI positions")
    return vector / length


def attitude_metrics(q_wxyz, positions, partner):
    measured = Rotation.from_quat(q_wxyz[:, [1, 2, 3, 0]])
    nadir = unit(-positions)
    dots = np.einsum("ij,ij->i", measured.as_matrix()[:, :, 2], nadir)
    x = unit(partner - positions[0])
    z = unit(nadir[0] - np.dot(nadir[0], x) * x)
    nominal = Rotation.from_matrix(np.column_stack((x, np.cross(z, x), z)))
    delta = (measured[0].inv() * nominal).as_rotvec(degrees=True)
    q_nom = nominal.as_quat()[[3, 0, 1, 2]]
    if q_nom[0] < 0:
        q_nom *= -1
    return {"body_z_nadir_dot_min": float(dots.min()), "body_z_nadir_dot_mean": float(dots.mean()),
            "attitude_error_rotvec_deg": delta.tolist(), "attitude_error_angle_deg": float(np.linalg.norm(delta)),
            "q_nom_wxyz": q_nom.tolist()}


def cadence(steps):
    nonempty = [d for d in steps if d.size]
    if not nonempty:
        return {"min_s": None, "max_s": None}
    return {"min_s": min(int(d.min()) for d in nonempty) / US,
            "max_s": max(int(d.max()) for d in nonempty) / US}


def train_val_metrics(data, partner, gyro_times, left, right, mag_rows, current_step):
    sca = data["SCA1B"]
    gni = data["GNI1B"]
    mag = data["MAG1B"]
    indices = interval_slice(sca["t"], left, right)
    positions = gni["pos"][interval_slice(gni["t"], left, right)]
    metrics = attitude_metrics(sca["q"][indices], positions, partner["pos"][partner["t"].searchsorted(left)])
    current = mag["current"][mag_rows]
    changing = np.abs(np.diff(current, axis=0)) >= current_step
    metrics.update({
        "torquer_channel_order": ["1A", "2A", "3A", "1B", "2B", "3B"],
        "torquer_max_abs_mA": np.abs(current).max(axis=0).tolist(),
        "torquer_nonzero_row_fraction": float(np.any(current != 0, axis=1).mean()),
        "torquer_nonzero_fraction_by_channel": (current != 0).mean(axis=0).tolist(),
        "torquer_step_rows": int(changing.any(axis=1).sum()),
        "torquer_step_rows_by_channel": changing.sum(axis=0).tolist(),
        "mag_new_interval": cadence([np.diff(mag["t"][mag_rows][mag["new"][mag_rows]])]),
    })
    steps = []
    for times in gyro_times:
        # Include every adjacent gyro interval with positive-length overlap with the window.
        start = max(0, times.searchsorted(left, side="right") - 1)
        stop = times.searchsorted(right, side="left") + 1
        steps.append(np.diff(times[start:stop]))
    metrics["gyro_interval"] = cadence(steps)
    return metrics


def source_names(product, bounds, dates, sat, name, gyro_gap_us=0):
    times = product["t"]
    rows = interval_slice(times, *bounds)
    indices = set(np.unique(product["file_idx"][rows]))
    if name == "IMU1B":
        # Fractional samples just outside the history/window endpoints can prove coverage.
        for edge, is_left in zip(bounds, (True, False)):
            bracket = (edge - gyro_gap_us, edge) if is_left else (edge, edge + gyro_gap_us)
            near = interval_slice(times, *bracket)
            channels = product["gyro"][near]
            files = product["file_idx"][near]
            for gyro in range(1, 5):
                found = np.flatnonzero(channels == gyro)
                if not found.size:
                    raise ValueError(f"Missing gyro {gyro} endpoint support at {edge} microseconds")
                indices.add(files[found[-1 if is_left else 0]])
    return [f"{name}_{dates[i]}_{sat}_04.txt" for i in sorted(indices)]


def record_builder(data, partner_gni, masks, events, dates, sat, split, limits):
    history, duration = limits["history_seconds"], limits["window_seconds"]
    partner_sat = "D" if sat == "C" else "C"
    gyro_times = []
    if split in DEVELOPMENT_SPLITS:
        imu = data["IMU1B"]
        gyro_times = [imu["t"][imu["gyro"] == k] for k in range(1, 5)]

    @lru_cache(maxsize=None)
    def describe(index):
        start = int(masks["s_gps"][index])
        stop = start + duration
        left, right = start * US, stop * US
        bounds = ((start - history) * US, right)
        files = {name: source_names(data[name], bounds, dates, sat, name,
                                    round(limits["max_gyro_gap_s"] * US)) for name in PRODUCTS}
        point = (left, left)
        files["partner_GNI1B_at_t0"] = source_names(partner_gni, point, dates, partner_sat, "GNI1B")
        mag = data["MAG1B"]
        mag_rows = interval_slice(mag["t"], left, right, open_left=True)
        sat_rows = np.any(np.abs(mag["current"][mag_rows]) >= limits["mag_saturation_candidate_mA"], axis=1)
        wraps = [e for e in events if start < e["t_gps"] <= stop]
        span = slice(index, index + duration)
        quality = {f"{key}_seconds": int(masks[key][span].sum()) for key in
                   ("sca_camera_1", "sca_camera_2", "sca_camera_3", "sca_bit0", "sca_bit3")}
        quality.update(torquer_saturation_row_count=int(sat_rows.sum()), has_torquer_saturation=bool(sat_rows.any()),
                       wrap_event_count=sum(bool(e["accepted"]) for e in wraps),
                       unresolved_wrap_count=sum(not e["accepted"] for e in wraps))
        def utc(t):
            return (UTC_AT_GPS_ZERO_2019 + timedelta(seconds=t)).isoformat().replace("+00:00", "Z")
        row = {"satellite": sat, "satellite_name": SATELLITES[sat], "split": split,
               "t0_gps": start, "t1_gps": stop, "history_start_gps": start - history,
               "t0_utc": utc(start), "t1_utc": utc(stop),
               "t0_gps_datetime": (GPS_EPOCH + timedelta(seconds=start)).isoformat(),
               "t1_gps_datetime": (GPS_EPOCH + timedelta(seconds=stop)).isoformat(),
               "files": files, "quality": quality}
        if split in DEVELOPMENT_SPLITS:
            row["metrics"] = train_val_metrics(data, partner_gni, gyro_times, left, right, mag_rows, limits["current_step_mA"])
        return row

    return describe



def sum_counts(target, extra):
    for key, value in extra.items():
        if isinstance(value, dict):
            sum_counts(target.setdefault(key, {}), value)
        else:
            target[key] = target.get(key, 0) + value


def summarize_diagnostics(runs):
    stats = {}
    for item in runs:
        for key, value in item.items():
            if key.endswith(("_min_s", "_max_s")) or key.endswith("_max_interval_s"):
                current = stats.get(key)
                if value is None or current is None:
                    stats[key] = value if current is None else current
                elif key.endswith("_min_s"):
                    stats[key] = min(value, current)
                else:
                    stats[key] = max(value, current)
            elif key == "body_combinations":
                stats[key] = sorted(set(stats.get(key, ())).union(value))
            else:
                sum_counts(stats, {key: value})
    return stats


def process_run(dates, paths, split, limits, single, both, result, summary):
    data, masks, details, events = {}, {}, {}, {}
    start = gps_midnight(dates[0])
    stop = gps_midnight(dates[-1]) + 86400
    run_info = {"dates": dates, "s_start_gps": start, "s_stop_gps_exclusive": stop, "overlaps": {}}
    for sat in SATELLITES:
        products = [read_sat_cache(paths[day][sat]) for day in dates]
        data[sat], run_info["overlaps"][sat] = merge_days(products, dates, split)
        del products
        masks[sat], details[sat], events[sat] = build_masks(data[sat], start, stop, sat, split, limits)
        summary["gyro_events"].extend({**event, "split": split} for event in events[sat])
    run_info["diagnostics"] = details
    result["runs"].append(run_info)

    partners = {"C": "D", "D": "C"}
    describe = {sat: record_builder(data[sat], data[other]["GNI1B"], masks[sat], events[sat],
                                    dates, sat, split, limits) for sat, other in partners.items()}
    length = limits["window_seconds"]
    history = limits["history_seconds"]
    for variant in VARIANTS:
        eligible, starts = {}, {}
        for sat, other in partners.items():
            eligible[sat], blocked = candidate_starts(
                masks[sat][variant], masks[sat]["gyro_ok"], masks[other]["gni_at_s"], length, history)
            starts[sat] = greedy_starts(eligible[sat], length)
            bucket = result["satellites"][sat]["variants"][variant]
            offset = bucket.get("window_count", 0)
            for ordinal, index in enumerate(starts[sat], offset + 1):
                single[variant].append({**describe[sat](int(index)), "variant": variant,
                                        "window_id": f"{sat}-{split}-{ordinal:02d}"})
            sum_counts(bucket, {"window_count": len(starts[sat]), **loss_counts(
                masks[sat], variant, len(starts[sat]), blocked, limits)})
        # Every predicate for a fixed start distributes over intersection, including both histories.
        common = greedy_starts(eligible["C"] & eligible["D"], length)
        bucket = result["both"][variant]
        for ordinal, raw_index in enumerate(common, bucket["window_count"] + 1):
            index = int(raw_index)
            t0 = int(masks["C"]["s_gps"][index])
            pair = {"window_id": f"BOTH-{split}-{ordinal:02d}", "split": split, "variant": variant,
                    "t0_gps": t0, "t1_gps": t0 + length}
            for sat in SATELLITES:
                pair[sat] = {**describe[sat](index), "variant": variant,
                             "window_id": f"{sat}-{split}-BOTH-{ordinal:02d}"}
            both[variant].append(pair)
        bucket["window_count"] += len(common)
        bucket["independent_same_start_count"] += len(np.intersect1d(starts["C"], starts["D"], assume_unique=True))
    return masks


def summarize_wrap_widths(events, configured_widths):
    """Audit all measurable TRAIN/VAL candidates, including rejected corrections."""
    measurements = {str(k): [] for k in range(1, 5)}
    for event in events:
        if event["split"] in DEVELOPMENT_SPLITS and event["measured_width_deg"] is not None:
            measurements[str(event["gyro"])].append(event["measured_width_deg"])
    stats = {}
    warnings = []
    for gyro, values in measurements.items():
        mean = float(np.mean(values)) if values else None
        stats[gyro] = {"count": len(values), "mean_deg": mean,
                       "std_deg": float(np.std(values, ddof=0)) if values else None}
        expected = configured_widths.get(gyro)
        if mean is not None and expected is not None and abs(mean - expected) > 1e-4:
            warnings.append({"kind": "wrap_width_mismatch", "gyro": int(gyro),
                             "configured_deg": expected, "measured_mean_deg": mean,
                             "absolute_difference_deg": abs(mean - expected)})
    return stats, warnings


def survey(args):
    root = args.extracted_root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Expected extracted root directory: {root}")
    blocks, limits = checked_config(read_json(args.config))
    geometry = kit_geometry(read_json(args.kit_analysis_json), limits)
    out = writable_directory(args.out_dir, root)
    cache = writable_directory(args.cache_dir, root)
    summary = {
        "arguments": {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "script_sha256": sha256(Path(__file__)),
        "config_sha256": sha256(args.config), "kit_analysis_sha256": sha256(args.kit_analysis_json),
        "kit_geometry": geometry, "limits": limits, "days": {}, "splits": {}, "gyro_events": [],
        "conventions": {
            "grid": "GPS calendar days; only adjacent verified files share a continuous time axis.",
            "quality_seconds": "Left SCA endpoint of each second. SCA eligibility checks both endpoints.",
            "mag_rows": "Open left and closed right, including repeated rows for current tests.",
            "joint_windows": "Greedy selection on the intersection of all valid start positions for C and D.",
            "wrap_time": "Time of the later gyro sample; recorded in (t0,t1].",
            "wrap_rate_residual": "Signed corrected rate minus the median of time-clean, normal-gap nonwrap neighbors.",
            "wrap_width_by_gyro": "Measurable TRAIN and VAL candidates from both satellites; population standard deviation.",
            "torquer_steps": "Compare adjacent rows within the window, counting each affected row once.",
            "attitude": "All SCA/GNI integer samples from t0 through t1 inclusive.",
            "body_grid": "Gyro 4 sample times with continuous four-gyro coverage; only combination 1234 is eligible.",
            "test_overlap": "TEST retains counts of unequal pairs; component differences and angular increments are omitted.",
        },
    }
    single = {v: [] for v in VARIANTS}
    both = {v: [] for v in VARIANTS}
    for split, days in blocks.items():
        paths = {}
        for day in days:
            cached, audit = prepare_day(root, day, cache, limits["imu_fraction_overflow_policy"])
            summary["days"][day] = audit
            if cached:
                paths[day] = cached
            print(f"{split} {day} {audit['status']} {audit['cache']}", flush=True)
        result = {
            "configured_dates": days, "missing_dates": [day for day in days if day not in paths],
            "satellites": {}, "runs": [],
            "both": {v: {"window_count": 0, "independent_same_start_count": 0} for v in VARIANTS},
        }
        summary["splits"][split] = result
        mask_parts = {sat: [] for sat in SATELLITES}
        empty_masks, empty_diagnostics, _ = build_masks({}, 0, 0, "C", split, limits)
        for sat in SATELLITES:
            result["satellites"][sat] = {"variants": {
                v: {"window_count": 0, **loss_counts(empty_masks, v, 0, 0, limits)}
                for v in VARIANTS}}
        for dates in contiguous_runs(days, paths):
            print(f"{split} {dates[0]} .. {dates[-1]}", flush=True)
            masks = process_run(dates, paths, split, limits, single, both, result, summary)
            for sat in SATELLITES:
                mask_parts[sat].append(masks[sat])
        for sat, parts in mask_parts.items():
            combined = {k: np.concatenate([m[k] for m in parts]) for k in empty_masks} if parts else empty_masks
            save_result(out / f"masks_{sat}_{split}.npz", combined, arrays=True)
            result["satellites"][sat]["diagnostics"] = summarize_diagnostics(
                [r["diagnostics"][sat] for r in result["runs"]] or [empty_diagnostics])
    for variant in VARIANTS:
        save_result(out / f"windows_{variant}.json", single[variant])
        save_result(out / f"windows_{variant}_both.json", both[variant])
    summary["wrap_width_by_gyro"], summary["warnings"] = summarize_wrap_widths(
        summary["gyro_events"], limits["wrap_width_deg"])
    return summary, out


def main():
    args = arguments()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_MAX_THREADS", "GOTO_NUM_THREADS"):
        os.environ[key] = str(args.threads)
    started = perf_counter()
    global np, pd, Rotation
    import numpy as np
    import pandas as pd
    from scipy.spatial.transform import Rotation
    summary, out = survey(args)
    summary["elapsed_seconds"] = perf_counter() - started
    save_result(out / "summary.json", summary)
    print(f"Finished in {summary['elapsed_seconds']:.2f} s. {out}", flush=True)


if __name__ == "__main__":
    main()

