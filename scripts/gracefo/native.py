"""일별 L1B 표 읽기와 창에 쓰는 수치 변환. 시각 정렬에는 정수 µs를 쓴다."""
from collections import defaultdict, OrderedDict
from datetime import date, datetime, timedelta
import hashlib
import io
import re

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


US = 1_000_000
EPOCH = datetime(2000, 1, 1, 12)
SCHEMA = {"SCA1B": (9, 1, None), "IMU1B": (7, 3, (2, "G")),
          "MAG1B": (18, 2, (3, "G")), "GNI1B": (16, 1, (2, "I")),
          "GNV1B": (16, 1, (2, "E"))}


def gps_day(seconds):
    return (EPOCH + timedelta(seconds=int(seconds))).date()


def mag_new(fraction, measured=None):
    # 새 관측은 x.598, 반복 행은 x.098 부근이다. 날짜별 첫 행은 항상 제외한다.
    fraction = np.asarray(fraction)
    if np.any((fraction < 0) | (fraction >= US)):
        raise ValueError("자력계 마이크로초가 올바르지 않습니다")
    new = fraction >= US // 2
    if measured is not None:
        repeat = np.all(measured[1:] == measured[:-1], axis=1)
        if len(repeat) < 2:
            raise ValueError("자력계 반복 행의 위치를 확인할 표본이 모자랍니다")
        fractions = (repeat[1::2].mean(), repeat[0::2].mean())
        parity = [p for p in (0, 1) if fractions[p] > .99 and fractions[1-p] < .01]
        if len(parity) != 1 or np.any(new[1:] != (np.arange(1, len(new)) % 2 != parity[0])):
            raise ValueError("자력계 새 관측 시각과 반복 행의 위치가 다릅니다")
    new[:1] = False
    return new


class HashReader(io.RawIOBase):
    def __init__(self, stream):
        self.stream, self.sha = stream, hashlib.sha256()
        self.md5 = hashlib.md5(usedforsecurity=False)

    def readable(self):
        return True

    def readinto(self, buffer):
        n = self.stream.readinto(buffer)
        self.sha.update(memoryview(buffer)[:n])
        self.md5.update(memoryview(buffer)[:n])
        return n


def read_table(path, product, sat, *, verify_phase=False):
    import pandas as pd

    width, sat_col, frame = SCHEMA[product]
    dtypes = {i: np.float64 for i in range(width)}
    dtypes.update({0: np.int64, sat_col: "category",
                   width-1: pd.CategoricalDtype([format(n, "08b") for n in range(256)])})
    if frame:
        dtypes[frame[0]] = "category"
    if product in ("IMU1B", "MAG1B"):
        dtypes[1] = np.int64
    if product == "IMU1B":
        dtypes[4] = np.int64
    with path.open("rb", buffering=0) as raw:
        reader = HashReader(raw)
        with io.BufferedReader(reader) as stream:
            for line in stream:
                if line.strip() == b"# End of YAML header":
                    break
            else:
                raise ValueError("L1B 머리말의 끝을 찾을 수 없습니다")
            df = pd.read_csv(stream, sep=r"\s+", header=None, dtype=dtypes, keep_default_na=False)
    with (path.parent / "checksum").open(encoding="ascii") as manifest:
        expected = {m[1].lower() for line in manifest
                    if (m := re.fullmatch(r"\s*([a-fA-F0-9]{32})\s+\*?(?:\./)?(\S+)\s*", line))
                    and m[2] == path.name}
    if expected != {reader.md5.hexdigest()}:
        raise ValueError(f"일별 원본 파일과 배포 검사합이 일치하지 않습니다 ({path.name})")
    if (df.shape[1] != width or not df[sat_col].eq(sat).all()
            or (frame and not df[frame[0]].eq(frame[1]).all())):
        raise ValueError("L1B 열 수, 위성 또는 좌표계가 올바르지 않습니다")
    flags = df.iloc[:, -1].cat.codes.to_numpy()
    if np.any(flags < 0):
        raise ValueError("L1B 품질 비트를 읽을 수 없습니다")
    rows = dict(t=df[0].to_numpy() * US, flag=flags.astype(np.uint8))
    if product in ("IMU1B", "MAG1B"):
        fraction = df[1].to_numpy()
        if np.any((fraction < 0) | (fraction > US)):
            raise ValueError("센서 마이크로초가 올바르지 않습니다")
        rows["t"] += fraction
    if product == "IMU1B":
        rows.update(gyro=df[4].to_numpy().astype(np.int8), angle=df[5].to_numpy())
        if np.any((rows["gyro"] < 1) | (rows["gyro"] > 4)):
            raise ValueError("자이로 번호가 올바르지 않습니다")
    elif product == "MAG1B":
        rows["b"] = df.loc[:, 4:6].to_numpy()
        # MAG1B 머리말의 8~13번째 열은 1A·2A·3A·1B·2B·3B 전류(mA)다.
        rows["current"] = df.iloc[:, 7:13].to_numpy()
        rows["new"] = mag_new(fraction, rows["b"] if verify_phase else None)
    elif product == "SCA1B":
        rows["q"] = df.loc[:, 3:6].to_numpy()
        rows["camera"] = df[2].to_numpy()
    else:
        rows["pos"] = df.loc[:, 3:5].to_numpy()
        if product == "GNI1B":
            rows["vel"] = df.loc[:, 9:11].to_numpy()
    key = rows["t"] * 8 + rows["gyro"] if product == "IMU1B" else rows["t"]
    order = np.argsort(key, kind="stable")
    if np.any(np.diff(key[order]) == 0):
        raise ValueError("일별 자료 안에 중복 시각이 있습니다")
    return {k: v[order] for k, v in rows.items()}, reader.sha.hexdigest()


class DailyTables:
    def __init__(self, source, gnv):
        self.source, self.gnv = source, gnv
        self.cache = defaultdict(OrderedDict)

    def window(self, product, sat, days, left, right, hashes, development):
        pieces, penalties = [], []
        cache = self.cache[product, sat, development]
        for day in days:
            if date.fromisoformat(day).isoformat() != day:
                raise ValueError("원본 파일의 날짜가 올바르지 않습니다")
            name = f"{product}_{day}_{sat}_04.txt"
            directory = self.gnv if product == "GNV1B" else self.source
            if day not in cache:
                if len(cache) == 2:
                    cache.popitem(last=False)
                table, digest = read_table(directory / day / name, product, sat, verify_phase=development)
                with (directory / day / "checksum").open("rb") as stream:
                    checksum_hash = hashlib.file_digest(stream, "sha256").hexdigest()
                cache[day] = table, digest, checksum_hash
            role = "GNV1B" if product == "GNV1B" else "L1B"
            rows, hashes[name], hashes[f"{role}/{day}/checksum"] = cache[day]
            t = rows["t"]
            sl = slice(t.searchsorted(left), t.searchsorted(right, side="right"))
            if sl.stop == sl.start:
                continue
            cut = {k: v[sl] for k, v in rows.items()}
            pieces.append(cut)
            midnight = int((datetime.fromisoformat(day) - EPOCH).total_seconds())
            penalties.append((cut["t"] < midnight * US) | (cut["t"] >= (midnight + 86400) * US))
        if not pieces:
            raise ValueError(f"{product} 자료가 창을 덮지 않습니다")
        if len(pieces) == 1:
            return pieces[0]
        return merge_days(pieces, penalties, product)


def merge_days(pieces, penalties, product):
    # 조사와 같이 GPS 날짜 소유 파일이 우선한다. 둘 다 소유하지 않으면 앞 날짜가 우선한다.
    joined = {k: np.concatenate([r[k] for r in pieces]) for k in pieces[0]}
    key = joined["t"] * 8 + joined["gyro"] if product == "IMU1B" else joined["t"]
    order = np.lexsort((np.concatenate(penalties), key))
    order = order[np.r_[True, np.diff(key[order]) != 0]]
    return {k: v[order] for k, v in joined.items()}


def channel_angles(imu, channel, lo, hi, origin, limits, *, verify_wrap=True):
    mask = imu["gyro"] == channel
    ticks = imu["t"][mask]
    # 바깥쪽 한 표본은 네 축의 끝점 보간에 쓰인다.
    sl = slice(max(0, ticks.searchsorted(lo, side="right") - 1), ticks.searchsorted(hi) + 1)
    ticks = ticks[sl]
    angles, flags = imu["angle"][mask][sl], imu["flag"][mask][sl]
    if len(ticks) < 2 or not np.isfinite(angles).all():
        raise ValueError("자이로 각도 표본이 모자라거나 유한하지 않습니다")
    dt, increments = np.diff(ticks), np.diff(angles)
    if np.any(dt <= 0):
        raise ValueError("자이로 시각은 증가해야 합니다")
    valid = dt <= round(limits["max_gyro_gap_s"] * US)
    if limits["gyro_time_flag_bad"]:
        valid &= ((flags[1:] | flags[:-1]) & 192) == 0
    jump = np.abs(increments) > limits["wrap_candidate_deg"]
    if jump.any():
        width = limits["wrap_width_deg"].get(str(channel))
        if width is None:
            raise ValueError("이 자이로에 정해진 되감김 폭이 없습니다")
        increments[jump] -= np.sign(increments[jump]) * width
        rates = increments * US / dt
        for i in np.flatnonzero(jump) if verify_wrap else ():
            near = slice(max(i - 8, 0), i + 9)
            neighbors = rates[near][valid[near] & ~jump[near]]
            if not len(neighbors) or abs(rates[i] - np.median(neighbors)) > limits["wrap_rate_tolerance_deg_s"]:
                raise ValueError("되감김 앞뒤의 자이로 각속도가 이어지지 않습니다")
    valid &= np.abs(increments) * US <= limits["max_gyro_rate_deg_s"] * dt
    # 조사 기준과 같은 창 시작 원점을 두고 과거 이력은 그 원점부터 역순으로 누적한다.
    anchor = max(0, ticks.searchsorted(origin, side="right") - 1)
    continuous = np.r_[-np.cumsum(increments[:anchor][::-1])[::-1], 0.0, np.cumsum(increments[anchor:])]
    return ticks, continuous, valid


def gyro_intervals(imu, history, origin, end, H, R, limits, *, verify_wrap=True):
    channels = [channel_angles(imu, axis, history, end, origin, limits, verify_wrap=verify_wrap) for axis in range(1, 5)]
    grid = channels[-1][0]
    grid = grid[(grid >= history) & (grid <= end)]
    if len(grid) < 2 or grid[0] > origin:
        raise ValueError("자이로 4의 표본이 창 시작과 이력을 덮지 않습니다")
    start, stop = grid[:-1], grid[1:]
    dt = (stop - start) / US
    rates = np.empty((len(dt), 4))
    arrival = stop.copy()
    for axis, (ticks, angles, valid) in enumerate(channels):
        left = ticks.searchsorted(start, side="right") - 1
        right = ticks.searchsorted(stop)
        if np.any(left < 0) or np.any(right >= len(ticks)):
            raise ValueError("구간 양 끝에 자이로 보간 표본이 없습니다")
        defects = np.r_[0, np.cumsum(~valid)]
        if np.any(defects[right] != defects[left]):
            raise ValueError("창의 자이로 구간에 결함 또는 빈틈이 있습니다")
        values = np.interp(grid - origin, ticks - origin, angles)
        rates[:, axis] = np.deg2rad(np.diff(values) / dt)
        arrival = np.maximum(arrival, ticks[right])
    geometry = np.asarray(H) @ np.asarray(R).T
    if geometry.shape != (4, 3) or np.linalg.matrix_rank(geometry) != 3:
        raise ValueError("자이로 기하 행렬의 크기 또는 계수가 올바르지 않습니다")
    return start, stop, arrival, rates @ np.linalg.pinv(geometry).T


def sca_reference(ticks, q, start, end, query):
    if (len(ticks) < 2 or np.any(np.diff(ticks) != US) or not np.isfinite(q).all()
            or np.any(np.linalg.norm(q, axis=1) == 0)):
        raise ValueError("자세 기준에 1초 표본이 빠졌거나 결함이 있습니다")
    sign = np.r_[1, np.cumprod(np.where(np.einsum("ij,ij->i", q[:-1], q[1:]) < 0, -1, 1))]
    knots = Rotation.from_quat(q[:, [1, 2, 3, 0]] * sign[:, None])
    interp = Slerp((ticks - ticks[0]) / US, knots)
    def at(t):
        return interp((t - ticks[0]) / US)
    rot = at(query)
    rate = (at(start).inv() * at(end)).as_rotvec() / ((end - start) / US)[:, None]
    return rot.as_quat()[:, [3, 0, 1, 2]], rot, rate


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError("공칭 자세를 구할 방향 벡터의 길이가 0입니다")
    return x / norm


def nominal_start(position, partner):
    nadir = unit(-position)
    x = unit(partner - position)
    z = unit(nadir - np.dot(nadir, x) * x)
    q = Rotation.from_matrix(np.column_stack((x, np.cross(z, x), z))).as_quat()[[3, 0, 1, 2]]
    return -q if q[0] < 0 else q
