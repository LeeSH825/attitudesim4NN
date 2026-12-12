"""학습용 고정 분할, 측정 시각에 맞춘 학습 묶음과 TRAIN 전용 정규화."""

from copy import copy
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from numbers import Integral
from operator import index
from pathlib import Path
from sys import getsizeof
import warnings

import numpy as np
import torch

from .options import GYRO_MODES, LEGACY_ATTITUDE_SCALE_DEG, RECORDED_STARTS, recorded_scales, validate_gyro_dt_input

if "." in __package__:
    from ..datasets.mag_disturbance import mag_disturbance_size
    from ..filters.acquisition import DEFAULT_INITIAL_Q_WXYZ, RAW60_SECONDS, initialize_raw60, mag_intervals
    from ..filters.mekf import sensor_variances
    from ..filters.sensor_nn_mekf import corrected_arrays
    from ..filters.start_state import recorded_q0
    from ..sensors.gyro_nn import GYRO_HISTORY_SAMPLES
    from ..sensors.timing import LEGACY_GYRO_HZ, pack_pieces, stored_window_timing, window_timing
else:
    from datasets.mag_disturbance import mag_disturbance_size
    from filters.acquisition import DEFAULT_INITIAL_Q_WXYZ, RAW60_SECONDS, initialize_raw60, mag_intervals
    from filters.mekf import sensor_variances
    from filters.sensor_nn_mekf import corrected_arrays
    from filters.start_state import recorded_q0
    from sensors.gyro_nn import GYRO_HISTORY_SAMPLES
    from sensors.timing import LEGACY_GYRO_HZ, pack_pieces, stored_window_timing, window_timing


DEFAULT_CACHE_MIB = 1024


def _verified_arrays(root, relative, digest, names):
    # 해시를 확인한 바로 그 바이트에서 배열을 읽는다.
    path = root / relative
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f"창 파일 SHA-256 불일치: {path}")
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        optional = ("gyro_start_s", "gyro_arrival_s") if "gyro_t_s" in names else ()
        keys = (*names, *(key for key in optional if key in archive))
        if "mag_torquer_current_mA" in names and "mag_torquer_current_mA" not in archive.files:
            raise ValueError("실측 창의 기준장 파일에 토커 전류가 없습니다.")
        if "q_nominal_start_wxyz" in names and "q_nominal_start_wxyz" not in archive.files:
            raise ValueError("실측 창에 궤도로 계산한 공칭 시작 자세가 없습니다.")
        if "q_true_wxyz" in names and "q_true_wxyz" not in archive.files:
            raise ValueError("창에 기준 자세 배열이 없습니다.")
        return {name: np.asarray(archive[name], dtype=np.float64) for name in keys}


class TrainingData:
    """센서 데이터셋의 TRAIN·VAL 창만 읽고 raw60 결과를 창 번호별로 보관한다."""

    def __init__(self, path, profile, *, cache_mib=DEFAULT_CACHE_MIB, member_roots=None):
        """cache_mib는 복원한 창 배열의 캐시 예산(MiB)이며 0이면 캐시하지 않는다."""
        if isinstance(cache_mib, bool) or not isinstance(cache_mib, Integral) or cache_mib < 0:
            raise ValueError("창 캐시 예산은 0 이상의 정수 MiB여야 합니다.")
        self.path = Path(path)
        self._member_roots = member_roots
        self._member_metadata = {}
        self.profile = profile
        manifest_bytes = (self.path / "manifest.json").read_bytes()
        self.manifest_sha256 = sha256(manifest_bytes).hexdigest()
        manifest = json.loads(manifest_bytes)
        self._measured_v2 = manifest.get("schema") == "bee-profile-data-v2"
        self.requires_filter_scales = (manifest.get("gracefo") is True or
                                       self._measured_v2 and manifest.get("satellite") in ("GF1", "GF2")
                                       and manifest.get("data_kind") in ("실측", "합성"))
        lock_bytes = (self.path / "split_lock.json").read_bytes()
        self.split_sha256 = sha256(lock_bytes).hexdigest()
        if "split_sha256" not in manifest:
            warnings.warn("manifest에 split_sha256가 없어 split_lock.json의 원본 일치 여부를 "
                          "검증할 수 없습니다. 읽은 분할의 SHA-256은 실행 설정에 기록합니다.", stacklevel=2)
        elif self.split_sha256 != manifest["split_sha256"]:
            raise ValueError("manifest와 split_lock.json의 SHA-256이 일치하지 않습니다.")
        lock = json.loads(lock_bytes)
        if lock.get("window_policy") == "scenario_group":
            raise ValueError("학습에는 TRAIN과 VAL 창이 배정된 고정 분할이 필요합니다.")
        self.duration_s = int(manifest["window_s"])
        if self.duration_s <= 0 or self.duration_s != lock["window_s"]:
            raise ValueError("manifest와 split_lock.json에 같은 양의 창 길이가 필요합니다.")
        self.sigmas = manifest["profile_sigmas"][profile]
        self.mag_rate_hz = manifest.get("mag_rate_hz", 1)
        if type(self.mag_rate_hz) is not int or self.mag_rate_hz < 1:
            raise ValueError("자료에 양의 정수 자력계 주파수가 필요합니다.")
        self._declared_gyro_hz = manifest.get("gyro_nominal_hz")
        self.gyro_nominal_hz = manifest.get("gyro_nominal_hz", LEGACY_GYRO_HZ)
        if (type(self.gyro_nominal_hz) not in (int, float)
                or not np.isfinite(self.gyro_nominal_hz) or self.gyro_nominal_hz <= 0):
            raise ValueError("자료에 양의 유한한 공칭 자이로 주파수가 필요합니다.")
        self.sample_rates = {}
        if ("mag_rate_hz" in manifest and self._declared_gyro_hz is not None
                and (self.gyro_nominal_hz, self.mag_rate_hz) != (LEGACY_GYRO_HZ, 1)):
            self.sample_rates = dict(gyro_nominal_hz=self.gyro_nominal_hz, mag_rate_hz=self.mag_rate_hz)
        sensor_variances(self.sigmas)
        self._records = {row["id"]: row for row in manifest["records"]}
        self._splits = {}
        for split, key in (("TRAIN", "train"), ("VAL", "valid"), ("TEST", "test"), ("GUARD", "guard")):
            for window_id in lock[key]:
                if window_id in self._splits:
                    raise ValueError(f"분할에 창 번호 {window_id}가 중복됩니다.")
                self._splits[window_id] = split
        self.validation_ids = list(lock["valid"])
        if any(self._splits.get(i) != "VAL" for i in self.validation_ids):
            raise ValueError("선택한 검증 창은 모두 VAL 분할에 있어야 합니다.")
        self._mag_t = np.arange(1, self.duration_s + 1, dtype=np.float64)
        self._gyro_t = np.arange(1, LEGACY_GYRO_HZ * self.duration_s + 1) / LEGACY_GYRO_HZ
        self.window_s = self.duration_s
        if self.mag_rate_hz == 1 and self._declared_gyro_hz is not None and (lock["train"] or lock["valid"]):
            first = (lock["train"] or lock["valid"])[0]
            first_row, first_root = self._window_source(first)
            profile_file = first_row["profiles"][self.profile]
            times = _verified_arrays(first_root, profile_file["path"], profile_file["sha256"], ("mag_t_s",))
            self.window_s = len(times["mag_t_s"])
        window_elements = self.gyro_nominal_hz * 6 * self.window_s + 9 * self.mag_samples + 4 * (self.mag_samples + 1)
        if self.gyro_nominal_hz != LEGACY_GYRO_HZ or self.mag_rate_hz != 1:
            # 시각과 조각을 보관하는 창은 공칭 표본 수로 캐시 크기를 추정한다.
            window_elements += self.gyro_nominal_hz * 12 * self.window_s + 3 * self.mag_samples
        window_bytes = np.dtype(np.float64).itemsize * window_elements
        self.cache_mib = int(cache_mib)
        if self._measured_v2 and self.cache_mib and (lock["train"] or lock["valid"]):
            # 실측 창은 과거 행과 길이 0 조각까지 캐시에 남는다. 허용된 가장 긴 창으로 예산을 추정한다.
            sample = max((*lock["train"], *lock["valid"]), key=lambda i: self._records[i].get("gyro_samples", 0))
            window_bytes = self._measured_cache_bytes(sample)
        self.cache_windows = min(len(lock["train"]) + len(lock["valid"]),
                                 int((self.cache_mib * 1024**2) // window_bytes))
        self._cached_window = lru_cache(maxsize=self.cache_windows)(self._read_window)
        self._acquisitions = {}

    @property
    def mag_samples(self):
        return self.window_s * self.mag_rate_hz

    def _measured_cache_bytes(self, window_id):
        from dataclasses import fields

        window = self._read_window(window_id)
        timing = window["_timing"]
        timing.gyro_slice_start(0, len(timing.mag))
        seen = set()

        def size(value):
            if id(value) in seen:
                return 0
            seen.add(id(value))
            total = getsizeof(value)
            if isinstance(value, np.ndarray) and value.base is not None:
                return total + size(value.base)
            if isinstance(value, dict):
                return total + sum(size(item) for item in value.values())
            if isinstance(value, (list, tuple)):
                return total + sum(size(item) for item in value)
            if value is timing:
                return total + size(vars(timing))
            if hasattr(type(value), "__dataclass_fields__"):
                return total + sum(size(getattr(value, f.name)) for f in fields(value))
            return total

        return size(window)

    def ids(self, split):
        split = split.upper()
        if split == "VALID":
            split = "VAL"
        if split not in {"TRAIN", "VAL", "TEST", "GUARD"}:
            raise ValueError(f"알 수 없는 분할: {split}")
        return sorted(i for i, label in self._splits.items() if label == split)

    def _window_source(self, window_id):
        split = self._splits[window_id]
        if split not in {"TRAIN", "VAL"}:
            raise PermissionError(f"학습 중 {split} 창 {window_id}를 읽을 수 없습니다.")
        row = self._records[window_id]
        if row["split"] != split:
            raise ValueError(f"창 {window_id}의 manifest 분할이 split_lock.json과 다릅니다.")
        root = self.path if self._member_roots is None else Path(self._member_roots[row["source_dataset"]])
        return row, root

    def _read_window(self, window_id, *, include_truth=True, reference_first=False):
        row, root = self._window_source(window_id)
        profile_file = row["profiles"][self.profile]
        raw = _verified_arrays(root, profile_file["path"], profile_file["sha256"],
                               ("gyro_raw_rad_s", "mag_raw_uT", "gyro_t_s", "mag_t_s"))
        hz = self._declared_gyro_hz
        measured = self._measured_v2
        if self._member_roots and hz is not None:
            if root not in self._member_metadata:
                member = json.loads((root / "manifest.json").read_bytes())
                self._member_metadata[root] = member.get("gyro_nominal_hz"), member.get("schema")
            hz, schema = self._member_metadata[root]
            measured = schema == "bee-profile-data-v2"
        field_keys = ("B_I_uT", "time_s")
        if measured:
            field_keys += ("q_nominal_start_wxyz", "mag_torquer_current_mA")
        if self._measured_v2:
            field_keys += ("r_I_m",)
        field = _verified_arrays(root, row["field"], row["field_sha256"], field_keys)
        truth = {}
        if include_truth:
            truth = _verified_arrays(root, row["truth"], row["truth_sha256"],
                                     ("q_true_wxyz", "mag_true_B_uT", "gyro_true_rad_s"))
        elif reference_first and measured:
            reference = _verified_arrays(root, row["truth"], row["truth_sha256"], ("q_true_wxyz",))["q_true_wxyz"]
            if reference.shape != (self.window_s + 1, 4):
                raise ValueError("창의 기준 자세 배열에는 시작 자세와 각 자력계 시각의 자세가 필요합니다.")
            truth["q_reference_first_wxyz"] = reference[0].copy()
        timing = stored_window_timing(raw, field["time_s"], row["start_s"], self.duration_s, hz, self.mag_rate_hz)
        if len(timing.mag) != self.mag_samples:
            raise ValueError("같은 학습 일정에 쓰는 모든 창의 자력계 표본 수가 같아야 합니다.")
        arrays = {**truth, "gyro_raw_rad_s": raw["gyro_raw_rad_s"],
                  "mag_raw_uT": raw["mag_raw_uT"], "B_I_uT": field["B_I_uT"]}
        g, m = len(timing.end), self.mag_samples
        shapes = {"gyro_raw_rad_s": (g, 3), "gyro_true_rad_s": (g, 3), "q_true_wxyz": (m + 1, 4),
                  "mag_raw_uT": (m, 3), "B_I_uT": (m, 3), "mag_true_B_uT": (m, 3)}
        if self._measured_v2:
            if g != row.get("gyro_samples", g) or m != self.duration_s:
                raise ValueError("실측 창의 자이로 행 수 또는 자력계 표본 수가 묶음 기록과 다릅니다.")
            arrays["r_I_m"] = field["r_I_m"]
            shapes["r_I_m"] = (m, 3)
        if measured:
            arrays.update(q_nominal_start_wxyz=field["q_nominal_start_wxyz"], mag_torquer_current_mA=field["mag_torquer_current_mA"])
            shapes.update(q_nominal_start_wxyz=(4,), q_reference_first_wxyz=(4,), mag_torquer_current_mA=(m, 6))
        for key, shape in shapes.items():
            if key in arrays and (arrays[key].shape != shape or not np.isfinite(arrays[key]).all()):
                raise ValueError(f"창 {window_id}의 {key}에는 {shape} 모양의 유한한 배열이 필요합니다.")
        if not timing.legacy:
            if self.mag_rate_hz != 1:
                arrays["mag_rate_hz"] = self.mag_rate_hz
            arrays.update(gyro_t_s=timing.end, mag_t_s=timing.mag, gyro_start_s=timing.start,
                          gyro_arrival_s=timing.arrival, gyro_nominal_hz=timing.nominal_hz, _timing=timing)
        return arrays

    def window(self, window_id):
        """창 전체의 raw, 기준장, 참값 배열을 반환한다."""
        # fit은 Python int, NumPy 무작위 추출은 np.int64를 반환한다. LRU 키를 통일한다.
        return self._cached_window(index(window_id))

    def measurements(self, window_id, *, reference_first=False):
        """관측·기준장을 읽고, 선택한 경우 시작 시각의 SCA1B 자세 하나를 제공한다."""
        return self._read_window(index(window_id), include_truth=False, reference_first=reference_first)

    def check_start_attitudes(self, start):
        """각 원본 묶음의 허용된 창에서 요청한 시작 자세를 확인한다."""
        ids = self.ids("TRAIN") + self.validation_ids
        representatives = {}
        for i in ids:
            representatives.setdefault(self._records[i].get("source_dataset"), i)
        for i in representatives.values():
            recorded_q0(self.measurements(i, reference_first=start == "reference_first"), start)

    def mag_disturbance_mask(self, window_id):
        """현재 프로파일에서 자력계 교란 성분이 0이 아닌 초를 표시한다."""
        row, root = self._window_source(index(window_id))
        files = row["disturbance"]["files"] if "disturbance" in row else {}
        if self.profile not in files:
            return np.zeros(self.mag_samples, dtype=bool)
        entry = files[self.profile]
        key = "mag_disturbance_uT"
        delta = _verified_arrays(root, entry["path"], entry["sha256"], (key,))[key]
        if delta.shape != (self.mag_samples, 3) or not np.isfinite(delta).all():
            raise ValueError(f"창 {window_id}의 자력계 교란은 매초 유한한 3축 성분이어야 합니다.")
        return np.any(delta != 0, axis=1)

    def mag_disturbance_size(self, window_id):
        """현재 프로파일에서 측정한 초별 자력계 교란 벡터의 크기(µT)를 반환한다."""
        row, root = self._window_source(index(window_id))
        return mag_disturbance_size(row, root, self.profile, self.mag_samples)

    def acquisition(self, window_id, *, measurements=None):
        """현재 프로파일의 원시 센서로 계산한 q_prefix, q60, P60, bias60을 반환한다."""
        if window_id not in self._acquisitions:
            data = self.window(window_id) if measurements is None else measurements
            timing = data.get("_timing")
            times = (dict(gyro_t_s=self._gyro_t, mag_t_s=self._mag_t) if timing is None
                     else dict(gyro_t_s=timing.end, mag_t_s=timing.mag, timing=timing))
            self._acquisitions[window_id] = initialize_raw60(
                data["gyro_raw_rad_s"], data["mag_raw_uT"], data["B_I_uT"], self.sigmas,
                **times,
            )
        return self._acquisitions[window_id]


def observation_count(ds, seconds):
    """창 안 경과 초를 그 자료의 자력계 관측 수로 바꾼다."""
    return seconds * getattr(ds, "mag_rate_hz", 1)


def start_offset(start):
    if start == "direct" or start in RECORDED_STARTS:
        return 0
    if start in ("raw60", "calibrated60", "trusted60"):
        return RAW60_SECONDS
    raise ValueError(f"알 수 없는 필터 시작 방식: {start!r}")


def calibrated_acquisition(window, sigmas, sensor):
    """보정한 0~60초 관측만으로 초기 자세와 공분산을 구한다."""
    timing = window_timing(window)
    count = RAW60_SECONDS * timing.mag_rate_hz
    samples = timing.counts[count]
    gyro, mag = corrected_arrays(sensor, window["gyro_raw_rad_s"][:samples],
                                 window["mag_raw_uT"][:count], start_s=0, timing=timing)
    return initialize_raw60(gyro, mag, window["B_I_uT"][:count], sigmas,
                            gyro_t_s=timing.end[:samples], mag_t_s=timing.mag[:count],
                            timing=timing)


def acquisition_for_start(ds, start, sensor=None, *, start_gate=None):
    """한 실행의 고정 센서에 대해 창별 초기화 결과를 재사용한다."""
    if start_offset(start) == 0:
        return None
    if start == "raw60":
        return ds.acquisition
    if sensor is None:
        raise ValueError("보정값 60초 초기화에는 고정된 센서 모델이 필요합니다.")
    sensor.eval()

    if start == "trusted60":
        if start_gate is None:
            raise ValueError("믿을 초 60개 시작에는 사전학습한 시작용 배율이 필요합니다.")
        if "." in __package__:
            from ..filters.split_filter import trusted_acquisition
        else:
            from filters.split_filter import trusted_acquisition

        @lru_cache(maxsize=None)
        def trusted(window_id):
            return trusted_acquisition(ds.measurements(window_id), ds.sigmas, sensor, start_gate)

        return trusted

    @lru_cache(maxsize=None)
    def calibrated(window_id):
        return calibrated_acquisition(ds.measurements(window_id), ds.sigmas, sensor)

    return calibrated


def _pad_gyro(rows):
    width = max(map(len, rows))
    padded = np.zeros((len(rows), width, *rows[0].shape[1:]), dtype=rows[0].dtype)
    for lane, row in enumerate(rows):
        padded[lane, :len(row)] = row
    return torch.from_numpy(padded)


def with_dt_input(ds, mode):
    """같은 자료를 공유하는 실행마다 필요한 CNN 입력만 묶음에 추가한다."""
    if getattr(ds, "gyro_dt_input", None) == mode:
        return ds
    ds = copy(ds)
    ds.gyro_dt_input = mode
    return ds


def _gyro_batch(windows, offsets, length_s, *, sensor_only, dt_input, raw_prefix=False):
    timings = [window_timing(w) if "gyro_t_s" in w else None for w in windows]
    if all(t is None or t.legacy for t in timings):
        starts = [LEGACY_GYRO_HZ * off for off in offsets]
        ends = [s + LEGACY_GYRO_HZ * length_s for s in starts]
        history = [max(0, s - GYRO_HISTORY_SAMPLES) for s in starts]
        active = [s - h for s, h in zip(starts, history)]
    else:
        active = []
    if active and len(set(active)) == 1:
        inputs = {"g": torch.from_numpy(np.stack([w["gyro_raw_rad_s"][a:b]
                  for w, a, b in zip(windows, history, ends)])), "active_start": active[0]}
        if dt_input:
            inputs["gyro_dt"] = torch.from_numpy(np.stack([np.diff(np.arange(a, b + 1) / LEGACY_GYRO_HZ)
                                                            for a, b in zip(history, ends)]))
        labels = {} if sensor_only else {"gyro": torch.from_numpy(np.stack(
            [w["gyro_true_rad_s"][a:b] for w, a, b in zip(windows, starts, ends)]))}
        return inputs, labels

    timings = [t if t is not None else window_timing(w) for t, w in zip(timings, windows)]
    return _padded_gyro_batch(windows, timings, offsets, length_s, sensor_only=sensor_only, raw_prefix=raw_prefix)


def _padded_gyro_batch(windows, timings, offsets, length_s, *, sensor_only, raw_prefix):
    """조각별 순번과 행별 길이로 자이로 입력·참값을 같은 폭에 정렬한다."""
    ends = [int(t.counts[off + length_s]) for off, t in zip(offsets, timings)]
    arrived = [int(t.counts[off]) for off, t in zip(offsets, timings)]
    # 경계에 걸친 구간의 유지와 나머지 보정에는 직전 표본의 보정값도 필요하다.
    starts = [t.gyro_slice_start(off, length_s) for off, t in zip(offsets, timings)]
    history = [max(0, start - GYRO_HISTORY_SAMPLES) for start in starts]
    cuts = [slice(a, b) for a, b in zip(history, ends)]
    lengths = [cut.stop - cut.start for cut in cuts]
    g = _pad_gyro([w["gyro_raw_rad_s"][cut] for w, cut in zip(windows, cuts)])
    prefix_holds = None
    if raw_prefix:
        prefix_holds = [t.prefix_hold(RAW60_SECONDS * t.mag_rate_hz, w["gyro_raw_rad_s"])
                        if off >= RAW60_SECONDS * t.mag_rate_hz else None
                        for w, t, off in zip(windows, timings, offsets)]
    packed = pack_pieces(timings, offsets, length_s, gyro_starts=starts, prefix_holds=prefix_holds)
    pieces = {key: torch.from_numpy(value) for key, value in packed.items()}
    active_mask = _pad_gyro([(np.arange(start, stop) >= count) & (t.end[start:stop] > 0)
                             for start, stop, count, t in zip(starts, ends, arrived, timings)])
    inputs = dict(g=g, g_lengths=lengths, active_start=[s - h for s, h in zip(starts, history)],
                  gyro_mask=torch.arange(g.shape[1])[None, :] < torch.tensor(lengths)[:, None],
                  gyro_dt=_pad_gyro([(t.end[cut] - t.start[cut]) for t, cut in zip(timings, cuts)]),
                  pieces=pieces, active_mask=active_mask)
    if any(t.start.size and t.start[0] < 0 for t in timings):
        inputs["gyro_left_pad"] = [GYRO_HISTORY_SAMPLES - active if t.start.size and t.start[0] < 0
                                   else GYRO_HISTORY_SAMPLES for t, active in zip(timings, inputs["active_start"])]
    labels = dict(pieces=pieces, active_mask=active_mask)
    if not sensor_only:
        labels["gyro"] = _pad_gyro([w["gyro_true_rad_s"][a:b] for w, a, b in zip(windows, starts, ends)])
    return inputs, labels


def make_batch(ds, ids, off_s, length_s, *, sensor_only=False, include_qinit=True, acquisition=None, start_mode=None):
    """센서 전용 묶음과, 앞 구간의 상태를 이어 쓰는 필터 묶음은 초기 자세를 생략할 수 있다."""
    ids = list(ids)
    if not ids:
        raise ValueError("학습 묶음에 창이 하나 이상 필요합니다.")
    offsets = list(off_s) if isinstance(off_s, (list, tuple, np.ndarray)) else [off_s] * len(ids)
    if (len(offsets) != len(ids) or any(isinstance(v, bool) or not isinstance(v, Integral)
                                        for v in (length_s, *offsets)) or length_s < 1
            or any(off < 0 or off + length_s > ds.window_s for off in offsets)):
        raise ValueError("시작 표본과 길이는 창 범위 안의 정수이며 길이는 양수여야 합니다.")
    offsets = [observation_count(ds, off) for off in offsets]
    length_s = observation_count(ds, length_s)
    windows = [ds.window(i) for i in ids]

    def stack(key, extra=0):
        return torch.from_numpy(np.stack([w[key][off:off + length_s + extra] for w, off in zip(windows, offsets)]))

    raw_prefix = start_mode == "raw60" or (start_mode is None and include_qinit and not sensor_only and acquisition is None)
    gyro_inputs, gyro_labels = _gyro_batch(windows, offsets, length_s, sensor_only=sensor_only,
                                           dt_input=getattr(ds, "gyro_dt_input", None), raw_prefix=raw_prefix)
    # 시각 배열이 생략된 기존 격자 창에서는 이웃 자력계 표본 간격이 정확히 1초다.
    mag_dt = [mag_intervals(w["mag_t_s"], off, off + length_s) if "mag_t_s" in w else np.ones(length_s)
              for w, off in zip(windows, offsets)]
    inputs = {"g": gyro_inputs.pop("g"), "m": stack("mag_raw_uT"), "mag_dt_s": torch.from_numpy(np.stack(mag_dt)),
              **gyro_inputs}
    labels = {"q": stack("q_true_wxyz", 1), "mag": stack("mag_true_B_uT"), **gyro_labels}
    if getattr(ds, "mag_rate_hz", 1) != 1:
        labels["mag_rate_hz"] = ds.mag_rate_hz
    if not sensor_only:
        inputs["BI"] = stack("B_I_uT")
        if include_qinit and start_mode in RECORDED_STARTS:
            inputs["qinit"] = torch.from_numpy(np.stack([recorded_q0(w, start_mode) for w in windows]))
        elif include_qinit:
            acquire = ds.acquisition if acquisition is None and max(offsets) >= observation_count(ds, RAW60_SECONDS) else acquisition
            initial = [acquire(i)["q60"] if off >= observation_count(ds, RAW60_SECONDS) else DEFAULT_INITIAL_Q_WXYZ
                       for i, off in zip(ids, offsets)]
            inputs["qinit"] = torch.from_numpy(np.stack(initial))
    return inputs, labels


class _GyroAffineFit:
    """창별 회귀 모멘트와 보정 척도 계산에 필요한 축약 표본을 보관한다."""

    block_s = 100

    def __init__(self):
        self.design = []
        self.response = []
        self.raw_sums = []
        self.true_sums = []
        self.counts = []
        self.raw_subset = []
        self.raw_blocks = []
        self.true_blocks = []

    def add(self, gyro, truth, timing=None):
        design = np.zeros((3, 3))
        response = np.zeros((3, 3))
        legacy = timing is None or timing.legacy
        if legacy:
            block_samples = min(self.block_s * LEGACY_GYRO_HZ, len(gyro))
            blocks = [slice(a, a + block_samples) for a in range(0, len(gyro) - block_samples + 1, block_samples)]
        else:
            end = timing.end[timing.history_count:]
            blocks = self._blocks(end, self.block_s) or [slice(0, len(gyro))]
        for block in blocks:
            start = block.start
            # 첫 표본을 먼저 빼면 일정한 구간의 중심화 결과가 정확히 0이다.
            x = truth[block] - truth[start]
            y = gyro[block] - gyro[start]
            x -= x.mean(axis=0)
            y -= y.mean(axis=0)
            design += x.T @ x
            response += x.T @ y
        self.design.append(design)
        self.response.append(response)
        self.raw_sums.append(gyro.sum(axis=0))
        self.true_sums.append(truth.sum(axis=0))
        self.counts.append(len(gyro))
        if legacy:
            self.raw_subset.append(gyro[::LEGACY_GYRO_HZ].copy())
            width = RAW60_SECONDS * LEGACY_GYRO_HZ
            n = len(gyro) // width * width
            self.raw_blocks.append(gyro[:n].reshape(-1, width, 3).mean(axis=1))
            self.true_blocks.append(truth[:n].reshape(-1, width, 3).mean(axis=1))
        else:
            seconds = np.arange(np.ceil(end[-1]))
            sample = np.searchsorted(end, seconds, side="right")
            present = (sample < len(gyro)) & (end[sample.clip(max=len(gyro) - 1)] <= seconds + 1)
            self.raw_subset.append(gyro[sample[present]])
            blocks = self._blocks(end, RAW60_SECONDS)
            self.raw_blocks.append(np.asarray([gyro[b].mean(axis=0) for b in blocks]).reshape(-1, 3))
            self.true_blocks.append(np.asarray([truth[b].mean(axis=0) for b in blocks]).reshape(-1, 3))

    @staticmethod
    def _blocks(end, width_s):
        boundaries = np.arange(int(end[-1] // width_s) + 1) * width_s
        indices = np.searchsorted(end, boundaries, side="right")
        return [slice(a, b) for a, b in zip(indices[:-1], indices[1:]) if a < b]

    def result(self, gyro_nn):
        G = len(self.design)
        design, response = np.stack(self.design), np.stack(self.response)
        A = design.sum(axis=0)
        raw_sums, true_sums = np.stack(self.raw_sums), np.stack(self.true_sums)
        counts = np.asarray(self.counts)
        total = counts.sum()
        # 축 단위의 차이로 회전 부족을 오판하지 않도록 열의 길이를 맞춰 계수를 센다.
        lengths = np.sqrt(np.maximum(A.diagonal(), 0))
        lengths[lengths == 0] = 1
        rank = np.linalg.matrix_rank(A / lengths[:, None] / lengths)
        fallback = G < 2 or rank < 3
        S_se, b_se = [[None] * 3 for _ in range(3)], [None] * 3
        if not fallback:
            beta = np.linalg.solve(A, response.sum(axis=0))
            S = beta.T
            offsets = raw_sums - true_sums @ beta
            scores = response - design @ beta
            influence = np.linalg.solve(A, scores.transpose(1, 0, 2).reshape(3, -1))
            correction = G / (G - 1)
            se = np.sqrt((influence.reshape(3, G, 3)**2).sum(axis=1) * correction).T
            # 대체 여부와 별개로 시도한 회귀의 표준오차를 기록한다.
            residual_sums = offsets - counts[:, None] * (offsets.sum(axis=0) / total)
            S_se = se.tolist()
            b_se = (np.sqrt((residual_sums**2).sum(axis=0) * correction) / total).tolist()
            fallback = bool(np.any(np.diag(se) > 0.001))
        if fallback:
            S = np.eye(3)
            offsets = raw_sums - true_sums
        b = offsets.sum(axis=0) / total
        inverse = np.linalg.inv(S)
        u = (np.concatenate(self.raw_subset) - b) @ inverse.T
        scale = 1.4826 * np.median(np.abs(u - np.median(u, axis=0)), axis=0)
        block_raw = np.concatenate(self.raw_blocks)
        if not len(block_raw):
            raise ValueError("아핀 보정 척도에는 60초 이상의 TRAIN 창이 필요합니다.")
        residual = (block_raw - b) @ inverse.T - np.concatenate(self.true_blocks)
        cap = 3 * residual.std(axis=0)
        return {"gyro_nn": gyro_nn, "gyro_S": S.tolist(), "gyro_b": b.tolist(),
                "gyro_S_inv": inverse.tolist(), "gyro_S_se": S_se, "gyro_b_se": b_se,
                "gyro_affine_fallback": fallback, "gyro_u_scale": scale.clip(1e-6).tolist(),
                "gyro_u_cap": cap.clip(1e-9).tolist(), "gyro_affine_windows": G,
                "gyro_affine_block_s": self.block_s}


def fit_norm(ds, *, gyro_nn="legacy", gyro_dt_input=None, filter_scales=None):
    """TRAIN 전체의 모집단 모멘트와 정규방정식을 창 단위로 누적한다."""
    if gyro_nn not in GYRO_MODES:
        raise ValueError(f"알 수 없는 자이로 보정 방식: {gyro_nn}")
    if gyro_dt_input is not None:
        validate_gyro_dt_input(gyro_dt_input, has_cnn=gyro_nn != "affine")
    affine_fit = _GyroAffineFit() if gyro_nn in ("affine", "affine_cnn") else None
    train_ids = ds.ids("TRAIN")
    if not train_ids:
        raise ValueError("정규화를 맞출 TRAIN 창이 필요합니다.")
    sums = np.zeros((2, 3))
    squares = np.zeros_like(sums)
    counts = np.zeros(2, dtype=np.int64)
    xx = np.zeros((4, 4))
    xy = np.zeros((4, 3))
    field_norms = []
    dt_count, dt_mean, dt_m2 = 0, 0., 0.
    disturbed_mag = 0
    for window_id in train_ids:
        window = ds.window(window_id)
        gyro, mag, mag_true = window["gyro_raw_rad_s"], window["mag_raw_uT"], window["mag_true_B_uT"]
        # 자력계 교란 기록이 있는 초는 자력계 정규화와 정적 보정 회귀에서 뺀다.
        disturbed = ds.mag_disturbance_mask(window_id)
        if disturbed.any():
            disturbed_mag += int(disturbed.sum())
            mag, mag_true = mag[~disturbed], mag_true[~disturbed]
        timing = window_timing(window) if gyro_dt_input or (affine_fit is not None and "gyro_t_s" in window) else None
        # 창 앞 측정은 CNN 이력·유지값에만 쓰며 TRAIN 정규화와 회귀 표본에서는 제외한다.
        end = window.get("gyro_t_s")
        first = int(np.searchsorted(end, 0., side="right")) if end is not None else 0
        gyro = gyro[first:]
        if affine_fit is not None:
            affine_fit.add(gyro, window["gyro_true_rad_s"][first:], timing)
        if gyro_dt_input:
            dt = timing.end[first:] - timing.start[first:]
            mean_dt = dt.mean()
            count = dt_count + len(dt)
            dt_m2 += np.square(dt - mean_dt).sum() + (mean_dt - dt_mean)**2 * dt_count * len(dt) / count
            dt_mean += (mean_dt - dt_mean) * len(dt) / count
            dt_count = count
        for i, samples in enumerate((gyro, mag)):
            counts[i] += len(samples)
            sums[i] += samples.sum(axis=0)
            squares[i] += np.square(samples).sum(axis=0)
        x = np.column_stack((mag, np.ones(len(mag))))
        xx += x.T @ x
        xy += x.T @ mag_true
        field_norms.append(np.linalg.norm(window["B_I_uT"][::observation_count(ds, 60)], axis=1))
    mean = sums / counts[:, None]
    std = np.sqrt(np.maximum(squares / counts[:, None] - mean**2, 1e-12))
    weights = np.linalg.lstsq(xx, xy, rcond=None)[0]
    fields = np.concatenate(field_norms)
    fieldscale = float(np.median(fields))
    if fieldscale <= 0:
        raise ValueError("TRAIN 기준 자기장 크기의 중앙값은 양수여야 합니다.")
    scales = recorded_scales(filter_scales or {})
    attitude_scale = scales.get("attitude_scale_deg", LEGACY_ATTITUDE_SCALE_DEG)
    alpha = 0.5 / ((np.deg2rad(attitude_scale)**2 * fields.max()**2 + ds.sigmas["mag_uT"]**2) / fieldscale**2)
    norm = {
        "gmean": mean[0].tolist(), "gstd": std[0].tolist(),
        "mmean": mean[1].tolist(), "mstd": std[1].tolist(),
        "affine_C": weights[:3].T.tolist(), "affine_d": weights[3].tolist(),
        # manifest의 표본당 σ는 이 자료의 공칭 자이로 주파수에 대응한다.
        "fieldscale": fieldscale, "alpha": float(alpha), "gyro_cap_rad_s": 3 * ds.sigmas["gyro_rad_s"],
        "bias": [0., 0., 0.], "offset": [0., 0., 0.], "role": "TRAIN",
        "samples": {"gyro": int(counts[0]), "mag": int(counts[1])},
        "ols_condition": float(np.linalg.cond(xx)),
    }
    if disturbed_mag:
        norm["samples"]["mag_disturbed_excluded"] = disturbed_mag
    norm.update(scales)
    norm.update(getattr(ds, "sample_rates", {}))
    if affine_fit is not None:
        norm.update(affine_fit.result(gyro_nn))
    elif gyro_nn in ("legacy_uncapped", "brossard"):
        norm["gyro_nn"] = gyro_nn
    if getattr(ds, "gyro_nominal_hz", LEGACY_GYRO_HZ) != LEGACY_GYRO_HZ:
        norm["gyro_nominal_hz"] = ds.gyro_nominal_hz
    if gyro_dt_input:
        norm.update(gyro_dt_input=gyro_dt_input, gyro_dt_mean_s=float(dt_mean),
                    gyro_dt_std_s=float(np.sqrt(dt_m2 / dt_count)))
    return norm
