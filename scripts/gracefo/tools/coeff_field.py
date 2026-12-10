"""TRAIN orbit verification, CHAOS field synthesis and window-local interpolation."""
from __future__ import annotations

from array import array
from contextlib import ExitStack
from datetime import date
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile
from zlib import error as CompressionError

import chaosmagpy as cp
import erfa
import numpy as np
from astropy import units as u
from astropy.time import Time, TimeDelta
from astropy.utils import iers
from scipy.interpolate import CubicSpline

from gracefo_survey import gps_midnight


def _sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _signature(data):
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _interpolate_xyz(t, knots, xyz):
    t = np.asarray(t, dtype=float)
    if not np.isfinite(t).all() or np.any(t < knots[0]) or np.any(t > knots[-1]):
        raise ValueError("Position interpolation outside the verified orbit")
    return np.stack([np.interp(t, knots, component) for component in xyz.T], axis=-1)


class FieldModel:
    """Earth-fixed to GCRS rotations and the kit's total and internal field, in µT."""

    def __init__(self, field_inputs, cfg):
        self.cfg = cfg
        chunk = cfg["model_chunk_size"]
        if type(chunk) is not int or chunk <= 0:
            raise ValueError("model_chunk_size must be a positive integer")
        for name in ("grid_padding_s", "validation_count", "core_nmax", "static_nmax"):
            if type(cfg[name]) is not int or cfg[name] <= 0:
                raise ValueError(f"Expected a positive integer for {name}")
        # Reserve memory for the simultaneously resident daily cache, EOP and fitted windows.
        degree = max(cfg["core_nmax"], cfg["static_nmax"])
        if chunk * (degree + 1) * (degree + 2) * 8 > 128 * 2**20:
            raise ValueError("CHAOS Legendre work array exceeds the field batch budget")
        for name in ("frame_max_position_m", "frame_max_direction_rad", "interpolation_warn_nT"):
            if not np.isfinite(cfg[name]) or cfg[name] <= 0:
                raise ValueError(f"Expected a finite positive tolerance for {name}")
        inputs = Path(field_inputs)
        chaos = inputs / "CHAOS-7.18.mat"
        rc = inputs / "RC_1997-2024_June24_v5.dat"
        eop = inputs / "eopc04.1962-now"
        self.hashes = {p.name: _sha256(p) for p in (chaos, rc, eop)}
        iers.conf.auto_download = False
        iers.conf.iers_degraded_accuracy = "error"
        self.table = iers.IERS_B.open(str(eop.resolve()))
        iers.earth_orientation_table.set(self.table)
        self.epoch = Time(cfg["gps_epoch_tai"], scale="tai")
        self.model = cp.load_CHAOS_matfile(str(chaos))
        if cfg["static_nmax"] > self.model.model_static.nmax or cfg["core_nmax"] > self.model.model_tdep.nmax:
            raise ValueError("Requested harmonic degree exceeds the supplied model")
        table = cp.data_utils.load_RC_datfile(str(rc))
        self.rc_time, self.rc_e, self.rc_i = table[["time", "RC_e", "RC_i"]].to_numpy().T
        if (not len(self.rc_time) or not np.isfinite(self.rc_time).all()
                or np.any(np.diff(self.rc_time) <= 0)):
            raise ValueError("Invalid RC time axis")
        when = Time(cfg["dipole_epoch_utc"], scale="utc").mjd - cfg["mjd2000_origin"]
        self.dipole_coeffs = np.asarray(self.model.synth_coeffs_tdep(when, nmax=1)).reshape(3)
        g10, g11, h11 = self.dipole_coeffs
        north = -np.array([g11, h11, g10])
        if not np.isfinite(north).all() or np.linalg.norm(north) == 0:
            raise ValueError("Invalid first-degree CHAOS coefficients")
        self.dipole_axis = north / np.linalg.norm(north)
        for p in (chaos, rc, eop):
            if self.hashes[p.name] != _sha256(p):
                raise ValueError(f"Field input changed while being loaded: {p}")
        names = ("chaosmagpy", "astropy", "astropy-iers-data", "pyerfa", "numpy", "scipy", "pandas")
        self.signature = _signature({
            "module": _sha256(Path(__file__)), "config": cfg, "inputs": self.hashes,
            "packages": {name: version(name) for name in names},
            "rotation_spectra": {k: _sha256(cp.basicConfig[k]) for k in
                                 ("file.SM_spectrum", "file.GSM_spectrum")},
        })

    def geometry(self, gps):
        instant = self.epoch + TimeDelta(np.asarray(gps), format="sec")
        xp, yp = self.table.pm_xy(instant)
        tt, ut1 = instant.tt, instant.ut1
        c2t = erfa.c2t06a(tt.jd1, tt.jd2, ut1.jd1, ut1.jd2,
                          xp.to_value(u.rad), yp.to_value(u.rad))
        return instant.utc.mjd - self.cfg["mjd2000_origin"], c2t.swapaxes(-1, -2)

    def exact(self, mjd2000, pos_fixed_m, fixed_to_inertial):
        """Evaluate both fields at supplied positions. RC uses the kit's linear interpolation."""
        if mjd2000.min() < self.rc_time[0] or mjd2000.max() > self.rc_time[-1]:
            raise ValueError("Field epoch outside the supplied RC file")
        total, internal = np.empty_like(pos_fixed_m, dtype=float), np.empty_like(pos_fixed_m, dtype=float)
        size = self.cfg["model_chunk_size"]
        for start in range(0, len(mjd2000), size):
            sl = slice(start, start + size)
            t = mjd2000[sl]
            xyz = pos_fixed_m[sl] / 1000.0
            radius = np.linalg.norm(xyz, axis=1)
            theta = np.arccos(np.clip(xyz[:, 2] / radius, -1.0, 1.0))
            phi = np.arctan2(xyz[:, 1], xyz[:, 0])
            args = (t, radius, np.degrees(theta), np.degrees(phi))
            b_int = np.array(self.model.synth_values_tdep(*args, nmax=self.cfg["core_nmax"]))
            b_int += self.model.synth_values_static(*args[1:], nmax=self.cfg["static_nmax"])
            b_ext = np.array(self.model.synth_values_gsm(*args, source="all"))
            b_ext += self.model.synth_values_sm(
                *args, rc_e=np.interp(t, self.rc_time, self.rc_e),
                rc_i=np.interp(t, self.rc_time, self.rc_i), source="all")
            sin_t, cos_t = np.sin(theta), np.cos(theta)
            sin_p, cos_p = np.sin(phi), np.cos(phi)
            basis = np.stack([np.column_stack((sin_t*cos_p, sin_t*sin_p, cos_t)),
                              np.column_stack((cos_t*cos_p, cos_t*sin_p, -sin_t)),
                              np.column_stack((-sin_p, cos_p, np.zeros_like(phi)))], axis=2)
            transform = fixed_to_inertial[sl] @ basis
            internal[sl] = np.einsum("nij,jn->ni", transform, b_int) / 1000.0
            total[sl] = np.einsum("nij,jn->ni", transform, b_int + b_ext) / 1000.0
        if not (np.isfinite(total).all() and np.isfinite(internal).all()):
            raise ValueError("Nonfinite exact CHAOS field")
        return total, internal


def _bounded_lines(stream):
    """Keep a malformed binary file or unterminated header line out of memory."""
    limit = 2**20
    while line := stream.readline(limit + 1):
        if len(line) > limit:
            raise ValueError(f"Oversized line in {stream.name}")
        yield line


def _read_gnv(root, day, sat):
    """Parse and digest the same bytes from a TRAIN daily file, skipping the YAML header."""
    if sat not in ("C", "D") or date.fromisoformat(day).isoformat() != day:
        raise ValueError("Invalid GNV day or satellite")
    directory = root.resolve(strict=True) / day
    path = directory / f"GNV1B_{day}_{sat}_04.txt"
    manifest = directory / "checksum"
    if path.resolve(strict=True) != path or manifest.resolve(strict=True) != manifest:
        raise ValueError(f"GNV path redirects outside the named TRAIN product: {path}")
    expected = None
    entry = re.compile(rb"\s*([0-9a-fA-F]{32})\s+\*?(?:\./)?(\S+)\s*")
    with manifest.open("rb") as stream:
        for line in _bounded_lines(stream):
            match = entry.fullmatch(line)
            if match and match.group(2) == path.name.encode("ascii"):
                digest = match.group(1).decode("ascii").lower()
                if expected is not None and digest != expected:
                    raise ValueError(f"Conflicting MD5 entries for {path}")
                expected = digest
    if expected is None:
        raise ValueError(f"Missing MD5 entry for {path}")
    md5, sha = hashlib.md5(usedforsecurity=False), hashlib.sha256()
    times, positions, flags = array("q"), array("d"), bytearray()
    header = True
    with path.open("rb") as stream:
        for line in _bounded_lines(stream):
            md5.update(line)
            sha.update(line)
            if header:
                header = line.strip() != b"# End of YAML header"
                continue
            row = line.split()
            if not row:
                continue
            if (len(row) != 16 or row[1] != sat.encode("ascii") or row[2] != b"E"
                    or len(row[-1]) != 8 or row[-1].strip(b"01")):
                raise ValueError(f"Invalid GNV row in {path}")
            times.append(int(row[0]))
            positions.extend(map(float, row[3:6]))
            flags.append(int(row[-1], 2))
            if len(times) * (times.itemsize + 3*positions.itemsize + 1) > 32 * 2**20:
                raise ValueError(f"GNV daily table exceeds its in-memory budget: {path}")
    if header or not times or md5.hexdigest() != expected:
        raise ValueError(f"Empty GNV or MD5/header verification failed for {path}")
    t = np.frombuffer(times, dtype=np.int64)
    order = np.argsort(t, kind="stable")
    if np.any(np.diff(t[order]) <= 0):
        raise ValueError(f"Duplicate orbit epochs in {path}")
    return (t[order], np.frombuffer(positions).reshape(-1, 3)[order], np.frombuffer(flags, dtype=np.uint8)[order],
            {"file": path.name, "md5": expected, "sha256": sha.hexdigest()})


def _gnv_grid(days, get_day, grid, gnv_digests):
    """Use the file owning the GPS calendar day when daily orbit products overlap."""
    pos = np.full((len(grid), 3), np.nan)
    flags = np.zeros(len(grid), dtype=np.uint8)
    filled = np.zeros(len(grid), dtype=bool)
    sources = {}
    for day in sorted(set(days)):
        t, xyz, flag, record = get_day(day)
        prior = gnv_digests.get(record["file"])
        if prior is not None and prior != record:
            raise ValueError(f"GNV product changed during inversion: {record['file']}")
        gnv_digests[record["file"]] = record
        sources[record["file"]] = record["sha256"]
        a, b = t.searchsorted(grid[0]), t.searchsorted(grid[-1], side="right")
        rows = np.arange(a, b)
        slots = t[rows] - grid[0]
        midnight = gps_midnight(day)
        owned = (t[rows] >= midnight) & (t[rows] < midnight + 86400)
        use = (~filled[slots]) | owned
        slots, rows = slots[use], rows[use]
        pos[slots], flags[slots], filled[slots] = xyz[rows], flag[rows], True
    if not filled.all():
        raise ValueError(f"TRAIN GNV lacks required 1 Hz epoch {grid[~filled][0]}")
    if np.any(flags != 0) or not np.isfinite(pos).all() or np.any(np.linalg.norm(pos, axis=1) == 0):
        raise ValueError(f"Invalid GNV orbit inside grid beginning at {grid[0]}")
    return pos, sources


def _frame(grid, pos, rot, gni_t, gni_pos, flags, t0, t1, cfg):
    """Compare every common knot and require full GNI coverage inside the analysis window."""
    times = np.asarray(gni_t)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Unordered or nonfinite GNI time axis")
    pick = (times >= grid[0]) & (times <= grid[-1])
    t, pi = times[pick], np.asarray(gni_pos)[pick]
    if (not np.array_equal(t[(t >= t0) & (t <= t1)], np.arange(t0, t1 + 1))
            or np.any(t != np.floor(t)) or not np.isfinite(pi).all()
            or np.any(np.linalg.norm(pi, axis=1) == 0)):
        raise ValueError(f"Missing or invalid 1 Hz GNI orbit in window {t0}..{t1}")
    if flags is not None and np.any(np.asarray(flags)[pick] & 127):
        raise ValueError(f"GNI orbit flag in window {t0}..{t1}")
    idx = t.astype(np.int64) - grid[0]
    pred = np.einsum("nij,nj->ni", rot[idx], pos[idx])
    err = np.linalg.norm(pred - pi, axis=1)
    ang = np.arctan2(np.linalg.norm(np.cross(pred, pi), axis=1), np.einsum("ij,ij->i", pred, pi))
    info = {"count": len(err), "max_position_m": float(err.max()),
            "rms_position_m": float(np.sqrt(np.mean(err**2))),
            "max_direction_rad": float(ang.max())}
    if not (info["max_position_m"] < cfg["frame_max_position_m"]
            and info["max_direction_rad"] < cfg["frame_max_direction_rad"]):
        raise ValueError(f"GNV/GNI frame comparison failed in {t0}..{t1}: {info}")
    return t, np.einsum("nji,nj->ni", rot[idx], pi), info


class WindowField:
    def __init__(self, grid, total, gnv_pos, gni_t, gni_earth_fixed, axis):
        self.grid, self.gnv_pos = grid, gnv_pos
        self.gni_t, self.gni_earth_fixed, self.axis = gni_t, gni_earth_fixed, axis
        self._field = CubicSpline(grid, total, axis=0, extrapolate=False)

    def total_uT(self, t_s):
        value = self._field(t_s)
        if not np.isfinite(value).all():
            raise ValueError("Magnetic field query outside its TRAIN window grid")
        return value

    def dipole_latitude_deg(self, t_s):
        xyz = _interpolate_xyz(t_s, self.gni_t, self.gni_earth_fixed)
        cosine = (xyz @ self.axis) / np.linalg.norm(xyz, axis=-1)
        return np.degrees(np.arcsin(np.clip(cosine, -1.0, 1.0)))


class _ValidationSample:
    """Keep the k smallest independent random priorities over all eligible MAG epochs."""

    def __init__(self, cfg, sat):
        self.limit = cfg["validation_count"]
        self.rng = np.random.default_rng([cfg["validation_seed"], ord(sat)])
        self.priority = np.empty(0)
        self.t = np.empty(0)
        self.index = np.empty(0, dtype=np.intp)
        self.seen = 0

    def add(self, times, window_index):
        self.seen += len(times)
        p = np.concatenate((self.priority, self.rng.random(len(times))))
        t = np.concatenate((self.t, times))
        index = np.concatenate((self.index, np.full(len(times), window_index, dtype=np.intp)))
        keep = np.argpartition(p, self.limit - 1)[:self.limit] if len(p) > self.limit else slice(None)
        self.priority, self.t, self.index = p[keep], t[keep], index[keep]

    def compare(self, model, fields):
        if not self.seen:
            raise ValueError("No eligible MAG times for field validation")
        pos, interp = np.empty((len(self.t), 3)), np.empty((len(self.t), 3))
        for i in np.unique(self.index):
            keep = self.index == i
            f = fields[i]
            pos[keep] = _interpolate_xyz(self.t[keep], f.grid, f.gnv_pos)
            interp[keep] = f.total_uT(self.t[keep])
        mjd, rot = model.geometry(self.t)
        direct, _ = model.exact(mjd, pos, rot)
        delta = (interp - direct) * 1000.0
        norm = np.linalg.norm(delta, axis=1)
        worst = int(np.argmax(norm))
        return {"count": len(norm), "eligible_count": self.seen,
                "max_norm_nT": float(norm[worst]), "worst_time_gps_s": float(self.t[worst]),
                "max_abs_axis_nT": np.max(np.abs(delta), axis=0).tolist(),
                "rms_norm_nT": float(np.sqrt(np.mean(norm**2)))}


def _cache_member(cache, name, shape, dtype):
    """Check NPY header and byte count before allocating a numeric cache member."""
    entry = cache.getinfo(name + ".npy")
    dtype = np.dtype(dtype)
    size = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    if not size < entry.file_size <= size + 16384:
        raise ValueError("Unexpected NPY cache member size")
    with cache.open(entry) as stream:
        fmt = np.lib.format.read_magic(stream)
        if fmt == (1, 0):
            dims, fortran, kind = np.lib.format.read_array_header_1_0(stream)
        elif fmt == (2, 0):
            dims, fortran, kind = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError("Unexpected NPY cache format")
        if dtype != kind or dims != shape or stream.tell() + size != entry.file_size:
            raise ValueError("Unexpected field cache member header")
        return np.frombuffer(stream.read(size), dtype=dtype).reshape(shape, order="F" if fortran else "C")


def _read_cached(cache, suffix, digest, grid):
    if cache is None:
        return None
    try:
        if _cache_member(cache, f"signature_{suffix}", (), "U64").item() != digest:
            return None
        if not np.array_equal(_cache_member(cache, f"time_gps_s_{suffix}", grid.shape, grid.dtype), grid):
            return None
        shape = (len(grid), 3)
        values = tuple(_cache_member(cache, f"{prefix}_{suffix}", shape, np.float64)
                       for prefix in ("B_inertial_uT", "B_internal_inertial_uT"))
        if all(np.isfinite(v).all() for v in values):
            return values
    except (KeyError, ValueError, BadZipFile, EOFError, CompressionError):
        pass
    return None


def _save_grid(path, payload):
    with NamedTemporaryFile(dir=path.parent, prefix=path.stem + "_", suffix=".tmp", delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        with temp_path.open("wb") as stream:
            np.savez_compressed(stream, **payload)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def build_field_grids(sat, window_data, gnv_root, model, cfg, out_dir, warnings):
    """Consume verified TRAIN pairs and their GNI and eligible MAG samples in one pass."""
    if sat not in ("C", "D"):
        raise ValueError("Unknown spacecraft")

    @lru_cache(maxsize=2)
    def get_day(day):
        return _read_gnv(Path(gnv_root), day, sat)

    path = Path(out_dir) / f"field_grid_{sat}.npz"
    sample = _ValidationSample(cfg, sat)
    windows, fields, payload, digests = [], [], {}, {}
    hits = 0
    with ExitStack() as stack:
        cache = None
        if path.exists():
            try:
                cache = stack.enter_context(ZipFile(path, "r"))
            except (ValueError, BadZipFile, EOFError):
                warnings.append(f"{sat}: unreadable field grid cache, rebuilding")
        for pair, days, gni_t, gni_pos, flags, mag_t, source_hashes in window_data:
            if pair["split"] != "TRAIN" or any(pair[s]["split"] != "TRAIN" for s in ("C", "D")):
                raise ValueError("Field inversion requires a TRAIN pair")
            t0, t1 = pair["t0_gps"], pair["t1_gps"]
            if type(t0) is not int or type(t1) is not int or t1 <= t0:
                raise ValueError("Invalid integer TRAIN window endpoints")
            suffix = f"{t0}_{t1}"
            if f"signature_{suffix}" in payload:
                raise ValueError("Duplicate TRAIN window")
            pad = cfg["grid_padding_s"]
            grid = np.arange(t0 - pad, t1 + pad + 1, dtype=np.int64)
            pos, gnv_hashes = _gnv_grid(days, get_day, grid, digests)
            mjd, rot = model.geometry(grid)
            knots, gni_fixed, frame = _frame(grid, pos, rot, gni_t, gni_pos, flags, t0, t1, cfg)
            digest = _signature({"model": model.signature, "split": "TRAIN", "sat": sat,
                                 "bounds": [t0, t1], "gnv": gnv_hashes, "cache_sources": source_hashes,
                                 "orbit_sha256": hashlib.sha256(pos.tobytes()).hexdigest()})
            cached = _read_cached(cache, suffix, digest, grid)
            if cached is None:
                total, internal = model.exact(mjd, pos, rot)
            else:
                hits += 1
                total, internal = cached
            payload.update({f"signature_{suffix}": digest, f"time_gps_s_{suffix}": grid,
                            f"B_inertial_uT_{suffix}": total, f"B_internal_inertial_uT_{suffix}": internal})
            f = WindowField(grid, total, pos, knots, gni_fixed, model.dipole_axis)
            mag_t = np.asarray(mag_t, dtype=float)
            if not np.isfinite(mag_t).all() or np.any(mag_t <= t0) or np.any(mag_t > t1):
                raise ValueError("Field validation epochs outside (t0,t1]")
            sample.add(mag_t, len(fields))
            fields.append(f)
            windows.append({"t0_gps": t0, "t1_gps": t1, "frame": frame, "grid_count": len(grid)})
            print(f"{sat} field windows complete: {len(fields)}", flush=True)
        current_members = (cache is not None and
                           set(cache.namelist()) == {name + ".npy" for name in payload})
    get_day.cache_clear()
    validation = sample.compare(model, fields)
    if validation["max_norm_nT"] > cfg["interpolation_warn_nT"]:
        warnings.append(f"{sat} magnetic field interpolation maximum {validation['max_norm_nT']:.8g} nT "
                        f"exceeds {cfg['interpolation_warn_nT']} nT")
    if not current_members or hits != len(fields):
        _save_grid(path, payload)
    return fields, {"grid_file": str(path), "reused_windows": hits, "windows": windows,
                    "gnv_hashes": digests, "field_inputs_sha256": model.hashes,
                    "frame_max_position_error_m": max(w["frame"]["max_position_m"] for w in windows),
                    "frame_max_direction_error_rad": max(w["frame"]["max_direction_rad"] for w in windows),
                    "interpolation_validation": validation,
                    "dipole_epoch_utc": cfg["dipole_epoch_utc"],
                    "dipole_g10_g11_h11_nT": model.dipole_coeffs.tolist(),
                    "north_dipole_axis_earth_fixed": model.dipole_axis.tolist(),
                    "latitude_position": "GNI rotated to ITRF at orbit knots and linearly interpolated"}
