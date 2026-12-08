"""학습용 고정 분할, 10 Hz/1 Hz 학습 묶음과 TRAIN 전용 정규화."""

from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from numbers import Integral
from operator import index
from pathlib import Path
import warnings

import numpy as np
import torch

from .options import GYRO_MODES

if "." in __package__:
    from ..datasets.mag_disturbance import mag_disturbance_size
    from ..filters.acquisition import DEFAULT_INITIAL_Q_WXYZ, RAW60_SECONDS, initialize_raw60
    from ..filters.mekf import sensor_variances
    from ..filters.sensor_nn_mekf import SENSOR_NN_GYRO_HZ, corrected_arrays
    from ..sensors.common import on_grid
    from ..sensors.gyro_nn import GYRO_HISTORY_SAMPLES
else:
    from datasets.mag_disturbance import mag_disturbance_size
    from filters.acquisition import DEFAULT_INITIAL_Q_WXYZ, RAW60_SECONDS, initialize_raw60
    from filters.mekf import sensor_variances
    from filters.sensor_nn_mekf import SENSOR_NN_GYRO_HZ, corrected_arrays
    from sensors.common import on_grid
    from sensors.gyro_nn import GYRO_HISTORY_SAMPLES


DEFAULT_CACHE_MIB = 1024


def _verified_arrays(root, relative, digest, names):
    # 해시를 확인한 바로 그 바이트에서 배열을 읽는다.
    path = root / relative
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f"창 파일 SHA-256 불일치: {path}")
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        return {name: np.asarray(archive[name], dtype=np.float64) for name in names}


class TrainingData:
    """센서 데이터셋의 TRAIN·VAL 창만 읽고 raw60 결과를 창 번호별로 보관한다."""

    def __init__(self, path, profile, *, cache_mib=DEFAULT_CACHE_MIB, member_roots=None):
        """cache_mib는 복원한 창 배열의 캐시 예산(MiB)이며 0이면 캐시하지 않는다."""
        if isinstance(cache_mib, bool) or not isinstance(cache_mib, Integral) or cache_mib < 0:
            raise ValueError("창 캐시 예산은 0 이상의 정수 MiB여야 합니다.")
        self.path = Path(path)
        self._member_roots = member_roots
        self.profile = profile
        manifest_bytes = (self.path / "manifest.json").read_bytes()
        self.manifest_sha256 = sha256(manifest_bytes).hexdigest()
        manifest = json.loads(manifest_bytes)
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
        self.window_s = int(manifest["window_s"])
        if self.window_s <= 0 or self.window_s != lock["window_s"]:
            raise ValueError("manifest와 split_lock.json에 같은 양의 창 길이가 필요합니다.")
        self.sigmas = manifest["profile_sigmas"][profile]
        sensor_variances(self.sigmas)
        self._records = {row["id"]: row for row in manifest["records"]}
        self._splits = {}
        for split, key in (("TRAIN", "train"), ("VAL", "valid"), ("TEST", "test"), ("GUARD", "guard")):
            for window_id in lock[key]:
                if window_id in self._splits:
                    raise ValueError(f"분할에 창 번호 {window_id}가 중복됩니다.")
                self._splits[window_id] = split
        self.validation_ids = list(lock["validation_selection_ids"])
        if any(self._splits.get(i) != "VAL" for i in self.validation_ids):
            raise ValueError("선택한 검증 창은 모두 VAL 분할에 있어야 합니다.")
        self._mag_t = np.arange(1, self.window_s + 1, dtype=np.float64)
        self._gyro_t = np.arange(1, SENSOR_NN_GYRO_HZ * self.window_s + 1) / SENSOR_NN_GYRO_HZ
        # _read_window가 보관하는 float64 원소: 10 Hz 3축 두 채널, 1 Hz 3축 세 채널,
        # 그리고 시작 자세를 포함하는 1 Hz 쿼터니언. 시각 배열은 창 캐시에 남지 않는다.
        window_elements = (SENSOR_NN_GYRO_HZ * 6 + 9) * self.window_s + 4 * (self.window_s + 1)
        window_bytes = np.dtype(np.float64).itemsize * window_elements
        self.cache_mib = int(cache_mib)
        self.cache_windows = min(len(lock["train"]) + len(lock["valid"]),
                                 (self.cache_mib * 1024**2) // window_bytes)
        self._cached_window = lru_cache(maxsize=self.cache_windows)(self._read_window)
        self._acquisitions = {}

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

    def _read_window(self, window_id, *, include_truth=True):
        row, root = self._window_source(window_id)
        profile_file = row["profiles"][self.profile]
        raw = _verified_arrays(root, profile_file["path"], profile_file["sha256"],
                               ("gyro_raw_rad_s", "mag_raw_uT", "gyro_t_s", "mag_t_s"))
        field = _verified_arrays(root, row["field"], row["field_sha256"], ("B_I_uT", "time_s"))
        truth = {}
        if include_truth:
            truth = _verified_arrays(root, row["truth"], row["truth_sha256"],
                                     ("q_true_wxyz", "mag_true_B_uT", "gyro_true_rad_s"))
        left = row["start_s"]
        if (not on_grid(raw["gyro_t_s"], left + self._gyro_t)
                or not on_grid(raw["mag_t_s"], left + self._mag_t)
                or not on_grid(field["time_s"], raw["mag_t_s"])):
            raise ValueError(f"창 {window_id}의 표본 시각은 10 Hz 자이로·1 Hz 자기장 격자여야 합니다.")
        arrays = {**truth, "gyro_raw_rad_s": raw["gyro_raw_rad_s"],
                  "mag_raw_uT": raw["mag_raw_uT"], "B_I_uT": field["B_I_uT"]}
        g, m = len(self._gyro_t), self.window_s
        shapes = {"gyro_raw_rad_s": (g, 3), "gyro_true_rad_s": (g, 3), "q_true_wxyz": (m + 1, 4),
                  "mag_raw_uT": (m, 3), "B_I_uT": (m, 3), "mag_true_B_uT": (m, 3)}
        for key, shape in shapes.items():
            if key in arrays and (arrays[key].shape != shape or not np.isfinite(arrays[key]).all()):
                raise ValueError(f"창 {window_id}의 {key}에는 {shape} 모양의 유한한 배열이 필요합니다.")
        return arrays

    def window(self, window_id):
        """창 전체의 raw, 기준장, 참값 배열을 반환한다."""
        # fit은 Python int, NumPy 무작위 추출은 np.int64를 반환한다. LRU 키를 통일한다.
        return self._cached_window(index(window_id))

    def measurements(self, window_id):
        """원시 자이로·자력계와 관성계 기준장만 검증하여 읽는다."""
        return self._read_window(index(window_id), include_truth=False)

    def mag_disturbance_mask(self, window_id):
        """현재 프로파일에서 자력계 교란 성분이 0이 아닌 초를 표시한다."""
        row, root = self._window_source(index(window_id))
        files = row["disturbance"]["files"] if "disturbance" in row else {}
        if self.profile not in files:
            return np.zeros(self.window_s, dtype=bool)
        entry = files[self.profile]
        key = "mag_disturbance_uT"
        delta = _verified_arrays(root, entry["path"], entry["sha256"], (key,))[key]
        if delta.shape != (self.window_s, 3) or not np.isfinite(delta).all():
            raise ValueError(f"창 {window_id}의 자력계 교란은 매초 유한한 3축 성분이어야 합니다.")
        return np.any(delta != 0, axis=1)

    def mag_disturbance_size(self, window_id):
        """현재 프로파일에서 측정한 초별 자력계 교란 벡터의 크기(µT)를 반환한다."""
        row, root = self._window_source(index(window_id))
        return mag_disturbance_size(row, root, self.profile, self.window_s)

    def acquisition(self, window_id, *, measurements=None):
        """현재 프로파일의 원시 센서로 계산한 q_prefix, q60, P60, bias60을 반환한다."""
        if window_id not in self._acquisitions:
            data = self.window(window_id) if measurements is None else measurements
            self._acquisitions[window_id] = initialize_raw60(
                data["gyro_raw_rad_s"], data["mag_raw_uT"], data["B_I_uT"], self.sigmas,
                gyro_t_s=self._gyro_t, mag_t_s=self._mag_t,
            )
        return self._acquisitions[window_id]


def start_offset(start):
    if start == "direct":
        return 0
    if start in ("raw60", "calibrated60", "trusted60"):
        return RAW60_SECONDS
    raise ValueError(f"알 수 없는 필터 시작 방식: {start!r}")


def calibrated_acquisition(window, sigmas, sensor):
    """보정한 0~60초 관측만으로 초기 자세와 공분산을 구한다."""
    samples = RAW60_SECONDS * SENSOR_NN_GYRO_HZ
    gyro, mag = corrected_arrays(sensor, window["gyro_raw_rad_s"][:samples],
                                 window["mag_raw_uT"][:RAW60_SECONDS], start_s=0)
    return initialize_raw60(gyro, mag, window["B_I_uT"][:RAW60_SECONDS], sigmas,
                            gyro_t_s=np.arange(1, samples + 1) / SENSOR_NN_GYRO_HZ,
                            mag_t_s=np.arange(1, RAW60_SECONDS + 1))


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


def make_batch(ds, ids, off_s, length_s, *, sensor_only=False, include_qinit=True, acquisition=None):
    """센서 전용 묶음과, 앞 구간의 상태를 이어 쓰는 필터 묶음은 초기 자세를 생략할 수 있다."""
    if (any(isinstance(v, bool) or not isinstance(v, Integral) for v in (off_s, length_s))
            or off_s < 0 or length_s < 1 or off_s + length_s > ds.window_s):
        raise ValueError("시작 초와 길이는 창 범위 안의 정수이며 길이는 양수여야 합니다.")
    ids = list(ids)
    if not ids:
        raise ValueError("학습 묶음에 창이 하나 이상 필요합니다.")
    end = off_s + length_s
    start_g, end_g = SENSOR_NN_GYRO_HZ * off_s, SENSOR_NN_GYRO_HZ * end
    history_g = max(0, start_g - GYRO_HISTORY_SAMPLES)
    windows = [ds.window(i) for i in ids]

    def stack(key, start, stop):
        return torch.from_numpy(np.stack([window[key][start:stop] for window in windows]))

    inputs = {"g": stack("gyro_raw_rad_s", history_g, end_g),
              "m": stack("mag_raw_uT", off_s, end), "active_start": start_g - history_g}
    labels = {"q": stack("q_true_wxyz", off_s, end + 1), "mag": stack("mag_true_B_uT", off_s, end)}
    if not sensor_only:
        inputs["BI"] = stack("B_I_uT", off_s, end)
        labels["gyro"] = stack("gyro_true_rad_s", start_g, end_g)
        if include_qinit:
            if off_s >= RAW60_SECONDS:
                acquire = ds.acquisition if acquisition is None else acquisition
                initial = [acquire(i)["q60"] for i in ids]
            else:
                initial = [DEFAULT_INITIAL_Q_WXYZ] * len(ids)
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

    def add(self, gyro, truth):
        design = np.zeros((3, 3))
        response = np.zeros((3, 3))
        block_samples = min(self.block_s * SENSOR_NN_GYRO_HZ, len(gyro))
        for start in range(0, len(gyro) - block_samples + 1, block_samples):
            block = slice(start, start + block_samples)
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
        self.raw_subset.append(gyro[::10].copy())
        n = len(gyro) // 600 * 600
        self.raw_blocks.append(gyro[:n].reshape(-1, 600, 3).mean(axis=1))
        self.true_blocks.append(truth[:n].reshape(-1, 600, 3).mean(axis=1))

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


def fit_norm(ds, *, gyro_nn="legacy"):
    """TRAIN 전체의 모집단 모멘트와 정규방정식을 창 단위로 누적한다."""
    if gyro_nn not in GYRO_MODES:
        raise ValueError(f"알 수 없는 자이로 보정 방식: {gyro_nn}")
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
    for window_id in train_ids:
        window = ds.window(window_id)
        gyro, mag = window["gyro_raw_rad_s"], window["mag_raw_uT"]
        if affine_fit is not None:
            affine_fit.add(gyro, window["gyro_true_rad_s"])
        for i, samples in enumerate((gyro, mag)):
            counts[i] += len(samples)
            sums[i] += samples.sum(axis=0)
            squares[i] += np.square(samples).sum(axis=0)
        x = np.column_stack((mag, np.ones(len(mag))))
        xx += x.T @ x
        xy += x.T @ window["mag_true_B_uT"]
        field_norms.append(np.linalg.norm(window["B_I_uT"][::60], axis=1))
    mean = sums / counts[:, None]
    std = np.sqrt(np.maximum(squares / counts[:, None] - mean**2, 1e-12))
    weights = np.linalg.lstsq(xx, xy, rcond=None)[0]
    fields = np.concatenate(field_norms)
    fieldscale = float(np.median(fields))
    if fieldscale <= 0:
        raise ValueError("TRAIN 기준 자기장 크기의 중앙값은 양수여야 합니다.")
    alpha = 0.5 / ((np.deg2rad(2)**2 * fields.max()**2 + ds.sigmas["mag_uT"]**2) / fieldscale**2)
    norm = {
        "gmean": mean[0].tolist(), "gstd": std[0].tolist(),
        "mmean": mean[1].tolist(), "mstd": std[1].tolist(),
        "affine_C": weights[:3].T.tolist(), "affine_d": weights[3].tolist(),
        "fieldscale": fieldscale, "alpha": float(alpha), "gyro_cap_rad_s": 3 * ds.sigmas["gyro_rad_s"],
        "bias": [0., 0., 0.], "offset": [0., 0., 0.], "role": "TRAIN",
        "samples": {"gyro": int(counts[0]), "mag": int(counts[1])},
        "ols_condition": float(np.linalg.cond(xx)),
    }
    if affine_fit is not None:
        norm.update(affine_fit.result(gyro_nn))
    elif gyro_nn == "legacy_uncapped":
        norm["gyro_nn"] = gyro_nn
    return norm
