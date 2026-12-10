"""저장된 센서 창에 기준 필터를 적용하고 같은 시각의 참 자세와 비교한다."""

import os
from functools import lru_cache
from pathlib import Path
from pickle import UnpicklingError

import numpy as np

from srcs.attitude.quaternion import qangle, qnormalize
from srcs.datasets import to_run_input
from srcs.datasets.windows import profile_filename
from srcs.filters import InsufficientGeometryError, run_mekf_window
from srcs.filters.acquisition import DEFAULT_INITIAL_Q_WXYZ, RAW60_SECONDS, initialize_raw60
from srcs.filters.mekf import sensor_variances
from srcs.sensors.timing import window_timing
from srcs.training.options import RECORDED_STARTS, diagnostic_reason, initial_state_record

from .filter_data import recorded_start_metadata, require_recorded_start, validate_input_profiles
from .filter_options import FILM_CHECKPOINT, parse_filter_config
from .runs import PROJECT
from .stage9_checkpoints import get_stage9_run, stage9_models


def _checkpoint_path(profile, weights_set, model):
    default = PROJECT.parent / "BEE1012_Standalone_20261123" / "models" / "inference"
    root = Path(os.environ.get("BEE1012_WEIGHTS_DIR") or default)
    return root / weights_set / profile / f"{model}.pt"


def _weights_reason(path, label):
    try:
        with path.open("rb"):
            pass
    except FileNotFoundError:
        relative = "/".join(path.parts[-3:])
        return f"{label} 가중치 {relative} 파일을 찾을 수 없습니다. BEE1012_WEIGHTS_DIR 설정을 확인하세요."
    except OSError:
        return f"워크벤치에서 {label} 가중치 파일을 읽을 수 없습니다. 파일 경로와 읽기 권한을 확인하세요."
    return ""


@lru_cache(maxsize=12)
def _recorded_weight_hz(path, signature):
    import torch
    from srcs.training.options import _checkpoint_timing
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return _checkpoint_timing(checkpoint)[0]


def _timing_reason(manifest, path, label):
    reason = _weights_reason(path, label)
    if reason:
        return reason
    try:
        hz = _recorded_weight_hz(path, _weight_signature(path))
    except ValueError as exc:
        return str(exc)
    except (ImportError, OSError, EOFError, UnpicklingError, LookupError, AttributeError, RuntimeError, TypeError):
        return f"{label} 가중치의 공칭 자이로 주파수를 읽을 수 없습니다."
    expected = manifest["gyro_nominal_hz"]
    return "" if hz == expected else f"이 모델은 {hz:g} Hz 자이로로 학습되어 {expected:g} Hz 자료에 쓸 수 없습니다."


def _sensor_nn_reason(manifest, path):
    if "gyro_nominal_hz" in manifest:
        return _timing_reason(manifest, path, "센서 보정")
    if manifest["gyro_rate_hz"] != 10 or manifest["mag_rate_hz"] != 1:
        return "센서 보정 NN에는 10 Hz 자이로와 1 Hz 자력계 데이터가 필요합니다."
    return _weights_reason(path, "센서 보정")


def _config_for(manifest, config, profile, initial, method, weights_set):
    if config is not None:
        return config
    return parse_filter_config(dict(profile=profile, initial=initial, method=method, weights_set=weights_set),
                               manifest["window_s"], manifest=manifest)


def filter_settings(manifest, profile=None, initial=None, method="raw_mekf", weights_set=None, *, config=None):
    """워크벤치에 표시할 잡음과 초기 상태. 주파수는 선택한 데이터셋의 저장값이다."""
    legacy = config is None
    config = _config_for(manifest, config, profile, initial, method, weights_set)
    start_s = config.tracking_start_s
    mekf = config.baseline == "mekf"
    if config.initial in RECORDED_STARTS:
        require_recorded_start(config.initial, recorded_start_metadata([manifest]).get("recorded_starts", ()))
    validate_input_profiles(manifest, config.gyro.profile, config.mag.profile)
    run = get_stage9_run(config.stage9_run, config.stage9_sha256) if config.stage9_run else None
    gyro_sigma, mag_sigma = config.gyro_sigma_rad_s, config.mag_sigma_uT
    measured = manifest.get("schema") == "bee-profile-data-v2"
    if run is not None or measured:
        if gyro_sigma is None:
            gyro_sigma = manifest["profile_sigmas"][config.gyro.profile]["gyro_rad_s"]
        if mag_sigma is None:
            mag_sigma = manifest["profile_sigmas"][config.mag.profile]["mag_uT"]
    gyro_variance, mag_variance = sensor_variances({"gyro_rad_s": gyro_sigma, "mag_uT": mag_sigma})
    gyro_hz = manifest["gyro_nominal_hz"] if measured else manifest["gyro_rate_hz"]
    mag_hz = manifest.get("mag_rate_hz", 1) if measured else manifest["mag_rate_hz"]
    if not np.isfinite(gyro_hz) or gyro_hz <= 0:
        raise ValueError("이 창에는 양의 자이로 주파수와 1 Hz 자력계가 필요합니다.")
    nn_reasons = []
    for sensor in dict.fromkeys((config.gyro, config.mag)):
        if run is None and sensor.model != "none":
            path = _checkpoint_path(sensor.profile, sensor.weights_set, sensor.model)
            nn_reasons.append(_sensor_nn_reason(manifest, path))
    nn_reason = " ".join(dict.fromkeys(filter(None, nn_reasons)))
    if run is not None and gyro_hz != run.gyro_nominal_hz:
        nn_reason = f"이 모델은 {run.gyro_nominal_hz:g} Hz 자이로로 학습되어 {gyro_hz:g} Hz 자료에 쓸 수 없습니다."
    reason = config.unavailable_reason or nn_reason
    if run is not None and run.kind == "split":
        reason = diagnostic_reason(run.options) or reason
    if not reason and manifest["window_s"] < start_s:
        label = "보정값 60초" if config.initial == "calibrated60" else "raw60"
        reason = f"{label} 초기화에는 60초 이상의 데이터 창이 필요합니다."
    if not reason and mag_hz != 1 and "gyro_nominal_hz" not in manifest:
        reason = "자세 필터에는 1 Hz 자력계 데이터가 필요합니다."
    split_checkpoint = None
    if not mekf:
        if not reason and run is None and "gyro_nominal_hz" not in manifest and gyro_hz != 10:
            reason = "Split KalmanNet에는 10 Hz 자이로 데이터가 필요합니다."
        if run is not None:
            split_checkpoint = f"{run.id}/{run.filename}"
        elif config.split_gain == "checkpoint":
            profile_filename(config.split_profile)
            path = _checkpoint_path(config.split_profile, config.split_weights_set, config.split_model)
            split_checkpoint = "/".join(path.parts[-3:])
            reason = reason or (_timing_reason(manifest, path, "Split 이득") if "gyro_nominal_hz" in manifest else _weights_reason(path, "Split 이득"))
    if legacy and not config.calibrated and reason:
        raise ValueError(reason)
    if run is None and not config.calibrated:
        # 기존 화면은 원시 모드에서 SENSOR_NN_MEKF로 전환할 수 있는지도 조회한다.
        path = _checkpoint_path(config.gyro.profile, config.gyro.weights_set, "SENSOR_NN_MEKF")
        nn_reason = _sensor_nn_reason(manifest, path)
    start_info = initial_state_record(config.initial, config.initial_state, uses_covariance=mekf)
    return {
        **start_info,
        "config": config.document(), "available": not reason, "unavailable_reason": reason,
        "stage9_run": run.public() if run else None,
        "method": config.baseline if config.baseline != "mekf" else ("sensor_nn_mekf" if config.calibrated else "raw_mekf"),
        "film": config.film,
        "weights_set": config.gyro.weights_set,
        "sensor_nn_available": (not nn_reason and (run is None or run.sensor_nn)),
        "sensor_nn_reason": nn_reason,
        "initial": config.initial,
        "initial_source": config.initial if start_s or start_info else ("user" if config.q0 is not None else "default"),
        "tracking_start_s": start_s,
        "gyro_rate_hz": gyro_hz,
        "mag_rate_hz": mag_hz,
        "gyro_sigma_rad_s": gyro_sigma,
        "mag_sigma_uT": mag_sigma,
        "Q": gyro_variance / gyro_hz if mekf else None,
        "R": mag_variance if mekf else None,
        "Qb": (config.initial_state["qb_rad2_s3"] if start_info else 0.0) if mekf else None,
        "initial_q_wxyz": None if start_s or start_info else list(config.q0 or DEFAULT_INITIAL_Q_WXYZ),
        "initial_bias_rad_s": (config.initial_state["bias_rad_s"] if start_info else [0.0, 0.0, 0.0]) if mekf else None,
        "initial_attitude_sigma_rad": (np.deg2rad(config.initial_state["attitude_std_deg"]).tolist() if start_info else 0.01)
                                      if mekf and not start_s else None,
        "initial_bias_sigma_rad_s": (config.initial_state["bias_std_rad_s"] if start_info else gyro_sigma if start_s else 0.001)
                                    if mekf else None,
        "split_checkpoint": split_checkpoint,
        "mag_scale_uT": config.mag_scale_uT,
        "initial_gain_scale": config.initial_gain_scale,
    }


def _window_input(folder, config):
    options = {"start": config.initial} if config.initial in RECORDED_STARTS else {}
    return to_run_input(folder, config.gyro.profile, mag_profile=config.mag.profile, **options)


def _rms(values):
    return float(np.sqrt(np.mean(values**2))) if values.size else None


class EvaluationWindow:
    """한 시간창의 조건들이 공유하는 센서 입력, 참 자세, 초기화 및 센서 보정 구간."""

    def __init__(self):
        self.source = None
        self.data = None
        self.truth = None
        self.initializations = {}
        self.corrections = {}

    def inputs(self, folder, config):
        source = (Path(folder), config.gyro.profile, config.mag.profile)
        if self.source is not None and source != self.source:
            raise ValueError("평가 창마다 동일한 경로와 자이로·자력계 프로파일이 필요합니다.")
        if self.data is None or (config.initial == "reference_first" and "q_reference_first_wxyz" not in self.data):
            self.data = _window_input(folder, config)
            self.source = source
        return self.data

    def raw60(self, sigmas):
        key = (sigmas["gyro_rad_s"], sigmas["mag_uT"])
        if key not in self.initializations:
            data = self.data
            self.initializations[key] = initialize_raw60(
                data["gyro_raw_rad_s"], data["mag_raw_uT"], data["B_I_uT"], sigmas,
                timing=window_timing(data),
            )
        return self.initializations[key]


def _weight_signature(path):
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size


@lru_cache(maxsize=12)
def _sensor_model(path, signature):
    from srcs.sensors import load_sensor
    return load_sensor(path)


def _load_sensor(selection):
    try:
        path = _checkpoint_path(selection.profile, selection.weights_set, selection.model)
        return _sensor_model(path, _weight_signature(path))
    except ImportError as exc:
        raise ValueError("센서 보정 가중치를 불러오려면 워크벤치의 Python 환경에 PyTorch가 필요합니다.") from exc
    except (OSError, EOFError, UnpicklingError, LookupError, AttributeError, RuntimeError, ValueError, TypeError) as exc:
        raise ValueError(
            f"{selection.profile}의 {selection.weights_set}/{selection.model}.pt 보정 가중치를 읽을 수 없습니다."
        ) from exc


class _SelectedSensors:
    def __init__(self, gyro_model, mag_model, prepared):
        self.shared_model = gyro_model if gyro_model is mag_model else None
        self.gyro = gyro_model.gyro if gyro_model is not None else None
        if gyro_model is not None and hasattr(gyro_model, "gyro_nominal_hz"):
            self.gyro_nominal_hz = gyro_model.gyro_nominal_hz
        self.mag = mag_model.correct_mag if mag_model is not None else None
        self.cache = prepared.corrections if prepared is not None else None

    def _correct(self, model, samples, interval, return_hidden, **kwargs):
        key = (model, *interval)
        if self.cache is not None and not return_hidden and key in self.cache:
            return self.cache[key], None
        corrected, hidden = model(samples, return_hidden=return_hidden, **kwargs)
        if self.cache is not None:
            # FiLM 특징은 이득 갱신 직후 해제하고 작은 3축 보정값만 다른 조건과 공유한다.
            self.cache[key] = corrected
        return corrected, hidden

    def correct_interval(self, packet, start_s, stop_s, active_start, *, return_hidden, details=False):
        g, m = packet["g"], packet["m"]
        dt = {"gyro_dt": packet["gyro_dt"]} if "gyro_dt" in packet else {}
        if details:
            if self.shared_model is None:
                raise ValueError("보정기 상세 특징을 얻으려면 같은 학습 모델의 자이로와 자력계를 선택하세요.")
            return self.shared_model.outputs(g, m, active_start=active_start, return_hidden=return_hidden,
                                             details=True, **dt)
        corrected_g, hg = g[:, active_start:], None
        corrected_m, hm = m, None
        interval = (start_s, stop_s)
        if self.gyro is not None:
            corrected_g, hg = self._correct(self.gyro, g, (*interval, g.shape[1], active_start), return_hidden,
                                            active_start=active_start, **dt)
        if self.mag is not None:
            corrected_m, hm = self._correct(self.mag, m, interval, return_hidden)
        return corrected_g, hg, corrected_m, hm


def _selected_sensor(config, prepared):
    """각 체크포인트에서 선택한 센서의 연산과 정규화 버퍼만 사용한다."""
    if config.stage9_run:
        sensor, _ = stage9_models(get_stage9_run(config.stage9_run, config.stage9_sha256))
        return _SelectedSensors(sensor, sensor, prepared)
    models = {selection: _load_sensor(selection) for selection in dict.fromkeys((config.gyro, config.mag))
              if selection.model != "none"}
    return _SelectedSensors(models.get(config.gyro), models.get(config.mag), prepared)


def _calibration_series(times, raw, corrected, truth, start_s):
    active = times > start_s
    return {
        "time_s": times.tolist(), "raw": raw.tolist(), "corrected": corrected.tolist(), "truth": truth.tolist(),
        "raw_rmse": _rms(raw[active] - truth[active]),
        "corrected_rmse": _rms(corrected[active] - truth[active]),
    }


class _AcquisitionSensors:
    """초기 자세를 계산하면서 실제로 사용된 보정 표본도 보관한다."""

    def __init__(self, sensor):
        self.sensor = sensor
        self.gyro = sensor.gyro
        self.gyro_parts = []
        self.mag = []

    def correct_interval(self, packet, start_s, stop_s, active_start, *, return_hidden):
        if self.sensor.shared_model is not None:
            # 학습 평가의 JointSensors와 같은 전체 이력에서 활성 구간을 자른다.
            gyro, _, mag, _ = self.sensor.shared_model(packet)
            gyro = gyro[:, active_start:]
        else:
            gyro, _, mag, _ = self.sensor.correct_interval(packet, start_s, stop_s, active_start,
                                                          return_hidden=False)
        self.gyro_parts.append(gyro[0].numpy().copy())
        self.mag.append(mag[0].numpy().copy())
        return gyro, None, mag, None


def _filter_start(data, sigmas, config, sensor, prepared):
    if config.initial == "trusted60":
        from srcs.filters.split_filter import trusted_acquisition
        key = (config.stage9_sha256, "trusted60", sigmas["gyro_rad_s"], sigmas["mag_uT"])
        cache = prepared.initializations if prepared is not None else {}
        if key not in cache:
            model, gain = stage9_models(get_stage9_run(config.stage9_run, config.stage9_sha256))
            try:
                cache[key] = trusted_acquisition(data, sigmas, model, gain.start_gate)
            except RuntimeError as exc:
                if isinstance(exc.__cause__, InsufficientGeometryError):
                    raise ValueError("첫 60초의 자기장 방향 변화가 부족해 보정값 60초 초기 자세를 구할 수 없습니다.") from exc
                raise
        return cache[key]
    if config.initial == "calibrated60":
        from srcs.training.data import calibrated_acquisition
        key = (sensor.gyro, sensor.mag, sigmas["gyro_rad_s"], sigmas["mag_uT"])
        cache = prepared.initializations if prepared is not None else {}
        if key not in cache:
            prefix = _AcquisitionSensors(sensor)
            state = calibrated_acquisition(data, sigmas, prefix)
            state.update(gyro_prefix=np.concatenate(prefix.gyro_parts), mag_prefix=np.concatenate(prefix.mag))
            cache[key] = state
        return cache[key]
    if config.initial == "raw60" and prepared is not None:
        return prepared.raw60(sigmas)
    return config.initial


def _run_mekf(data, settings, config, *, trace=True, prepared=None, gyro_diagnostics=False):
    sigmas = {"gyro_rad_s": settings["gyro_sigma_rad_s"], "mag_uT": settings["mag_sigma_uT"]}
    sensor = _selected_sensor(config, prepared) if config.calibrated else None
    state = _filter_start(data, sigmas, config, sensor, prepared)
    if config.initial == "direct":
        variances = [settings["initial_attitude_sigma_rad"]**2] * 3 + [settings["initial_bias_sigma_rad_s"]**2] * 3
        state = {"q0": settings["initial_q_wxyz"], "b0": settings["initial_bias_rad_s"], "P0": np.diag(variances)}
    options = {"initial_state": config.initial_state} if config.initial in RECORDED_STARTS else {}
    if sensor is not None:
        from srcs.filters import run_sensor_nn_mekf
        return run_sensor_nn_mekf(data, sigmas, sensor, trace=trace, initial=state,
                                  gyro_diagnostics=gyro_diagnostics, **options)
    return run_mekf_window(data, sigmas, initial=state, trace=trace, gyro_diagnostics=gyro_diagnostics, **options)


@lru_cache(maxsize=12)
def _gain_model(path, signature, model, film):
    from srcs.filters import load_gain
    gain = load_gain(path, allow_mag_gate=True)
    if gain.split.use_context != (model == FILM_CHECKPOINT):
        raise ValueError("Split 이득 가중치의 FiLM 구조와 선택한 모델이 다릅니다.")
    # 켜짐/꺼짐별 독립 모듈이므로 다른 창의 동시 실행도 FiLM 상태를 바꾸지 않는다.
    gain.split.use_context = film
    return gain


def _run_split(data, settings, config, *, trace=True, prepared=None):
    try:
        from srcs.filters import SplitKalmanNet, run_split_window
    except ImportError as exc:
        raise ValueError("Split KalmanNet을 실행하려면 워크벤치의 Python 환경에 PyTorch가 필요합니다.") from exc
    sensor = None
    if config.stage9_run:
        sensor, gain = stage9_models(get_stage9_run(config.stage9_run, config.stage9_sha256))
        if sensor is not None and config.initial != "trusted60":
            sensor = _SelectedSensors(sensor, sensor, prepared)
    elif config.split_gain == "checkpoint":
        path = _checkpoint_path(config.split_profile, config.split_weights_set, config.split_model)
        try:
            gain = _gain_model(path, _weight_signature(path), config.split_model, config.film)
        except (OSError, EOFError, UnpicklingError, LookupError, AttributeError, RuntimeError, ValueError, TypeError) as exc:
            raise ValueError(f"Split 이득 가중치 {settings['split_checkpoint']}를 복원할 수 없습니다.") from exc
    else:
        gain = SplitKalmanNet(config.mag_scale_uT, initial_gain_scale=config.initial_gain_scale,
                              context=config.film)
    sigmas = {"gyro_rad_s": settings["gyro_sigma_rad_s"], "mag_uT": settings["mag_sigma_uT"]}
    if not config.stage9_run and config.calibrated:
        sensor = _selected_sensor(config, prepared)
    initial = _filter_start(data, sigmas, config, sensor, prepared)
    rule = {"rule_gate": config.rule_gate} if hasattr(config, "rule_gate") else {}
    if config.initial in RECORDED_STARTS:
        rule["initial_state"] = config.initial_state
    run = run_split_window(data, sigmas, gain, initial=initial, q0=config.q0, sensor=sensor, trace=trace, **rule)
    settings["mag_scale_uT"] = gain.mag_scale_uT.item()
    return run


_FILTER_RUNNERS = {"mekf": _run_mekf, "split_kalmannet": _run_split}


def analyze_window(window_dir, manifest, profile=None, initial=None, method="raw_mekf", weights_set=None,
                   *, config=None, metrics_only=False, attitude_only=False, prepared=None):
    """센서 데이터셋에 저장한 각 센서의 측정값으로 필터 초기화부터 추적까지 실행한다."""
    config = _config_for(manifest, config, profile, initial, method, weights_set)
    settings = filter_settings(manifest, config=config)
    if not settings["available"]:
        raise ValueError(settings["unavailable_reason"])
    if prepared is None:
        data = _window_input(window_dir, config)
    else:
        data = prepared.inputs(window_dir, config)
    times = data["mag_t_s"]
    timing = window_timing(data, settings["gyro_rate_hz"], manifest["window_s"])
    if len(times) != manifest["window_s"] * timing.mag_rate_hz or (timing.legacy and len(timing.end) != len(times) * settings["gyro_rate_hz"]):
        raise ValueError("창에 저장된 표본 수가 데이터셋에 기록된 길이 또는 주파수와 다릅니다.")
    try:
        options = {"gyro_diagnostics": True} if attitude_only and config.baseline == "mekf" else {}
        run = _FILTER_RUNNERS[config.baseline](data, settings, config, trace=not attitude_only, prepared=prepared,
                                               **options)
    except np.linalg.LinAlgError as exc:
        raise ValueError("선택한 데이터와 잡음 설정에서 자세 필터의 행렬 계산을 완료할 수 없습니다.") from exc
    except RuntimeError as exc:
        if isinstance(exc.__cause__, InsufficientGeometryError):
            label = "보정값 60초" if config.initial in ("calibrated60", "trusted60") else "raw60"
            raise ValueError(f"첫 60초의 자기장 방향 변화가 부족해 {label} 초기 자세를 구할 수 없습니다.") from exc
        raise

    trusted = config.initial == "trusted60"
    if trusted:
        initial = run["initial"]
        settings.update(tracking_start_s=initial["T"], trusted_count=initial["trusted_count"],
                        fallback_all=initial["fallback_all"])
    if not timing.legacy:
        count = settings["tracking_start_s"] * timing.mag_rate_hz
        settings["tracking_start_time_s"] = float(times[count - 1]) if count else 0.
    if config.initial == "calibrated60":
        # 추적기는 61초부터 보정한다. 앞부분에는 같은 자세 초기화에 사용한 측정값을 표시한다.
        initial = run["initial"]
        gyro_prefix, mag_prefix = initial["gyro_prefix"], initial["mag_prefix"]
        run["gyro_used_rad_s"][:len(gyro_prefix)] = gyro_prefix
        run["mag_used_uT"][:len(mag_prefix)] = mag_prefix
        if "gyro_rate_rad_s" in run:
            run["gyro_rate_rad_s"][:len(gyro_prefix)] = gyro_prefix
    q_true = prepared.truth if prepared is not None else None
    need_calibration = config.calibrated and not attitude_only
    if q_true is None or need_calibration or trusted:
        with np.load(Path(window_dir) / "truth.npz", allow_pickle=False) as truth:
            if trusted:
                tracking_truth = truth["q_true_wxyz"][1:]
            if q_true is None:
                reference = truth["q_true_wxyz"]
                if reference.shape != (len(times) + 1, 4):
                    raise ValueError("창의 시작부터 끝까지 매초 참 자세 한 개가 필요합니다.")
                # 참 자세는 0초부터, 추정 자세는 첫 자력계 측정(1초)부터 기록된다.
                q_true = qnormalize(reference[1:])
                if prepared is not None:
                    prepared.truth = q_true
            if need_calibration:
                if "gyro_true_rad_s" not in truth or "mag_true_B_uT" not in truth:
                    raise ValueError("이 창의 truth.npz에 보정 분석에 필요한 자이로·자력계 참값이 없습니다.")
                gyro_truth, mag_truth = truth["gyro_true_rad_s"], truth["mag_true_B_uT"]
                for raw, expected in ((data["gyro_raw_rad_s"], gyro_truth), (data["mag_raw_uT"], mag_truth)):
                    if expected.shape != raw.shape or not np.isfinite(expected).all():
                        raise ValueError("보정 분석에는 센서 표본과 같은 크기의 유한한 3축 참값이 필요합니다.")
                if not metrics_only:
                    count = settings["tracking_start_s"] * timing.mag_rate_hz
                    boundary = times[count - 1] if count else 0.
                    calibration = {
                        "gyro": _calibration_series(data["gyro_t_s"], data["gyro_raw_rad_s"],
                                                    run["gyro_used_rad_s"], gyro_truth, boundary),
                        "mag": _calibration_series(times, data["mag_raw_uT"], run["mag_used_uT"], mag_truth,
                                                   boundary),
                    }
    q_est = run["qhat_wxyz"]
    if trusted:
        start = settings["tracking_start_s"] * timing.mag_rate_hz
        error_deg = np.full(len(times), np.nan)
        error_deg[start:] = np.rad2deg(qangle(q_est[start:], tracking_truth[start:]))
    else:
        error_deg = np.rad2deg(qangle(q_est, q_true))
    if attitude_only:
        # The propagation rate, posterior bias, and magnetometer input have distinct clocks.
        mekf = config.baseline == "mekf"
        mag_used = run.get("mag_used_uT", data["mag_raw_uT"])
        first_corrected = len(times)
        if config.mag.model != "none":
            first_corrected = RAW60_SECONDS * timing.mag_rate_hz if config.initial == "raw60" else 0
            if trusted:
                first_corrected = start
        return {"time_s": times, "q_est_wxyz": q_est, "q_true_wxyz": q_true, "attitude_error_deg": error_deg,
                **({"tracking_start_s": settings["tracking_start_s"], "fallback_all": settings["fallback_all"],
                    "trusted_count": settings["trusted_count"]} if trusted else {}),
                "gyro_time_s": data["gyro_t_s"], "rate_est_rad_s": run["gyro_rate_rad_s" if mekf else "gyro_used_rad_s"],
                "bias_time_s": run["trace_mag_t_s"] if mekf else np.empty(0),
                "bias_est_rad_s": run["bias_post_rad_s"] if mekf else np.empty((0, 3)),
                "mag_used_uT": mag_used, "correction_time_s": times[first_corrected:],
                "mag_correction_uT": data["mag_raw_uT"][first_corrected:] - mag_used[first_corrected:]}
    tracking_error = error_deg[settings["tracking_start_s"] * timing.mag_rate_hz:]
    trace = run["trace"]
    if config.baseline == "mekf":
        tracking_times = run["trace_mag_t_s"]
        initial = run["initial"]
        settings["initial_q_wxyz"] = qnormalize(initial["q60"] if config.tracking_start_s else initial["q0"]).tolist()
        final_q = run["final_q"]
    else:
        tracking_times = trace.get("time", np.empty(0))
        settings["initial_q_wxyz"] = run["initial"]["q_wxyz"].tolist()
        final_q = run["initial"]["q_wxyz"] if trusted and not len(tracking_times) else q_est[-1]
    innovations = np.linalg.norm(trace["innovation_uT"], axis=1) if trace else np.empty(0)
    metrics = {
        "tracking_rmse_deg": _rms(tracking_error),
        "tracking_max_deg": float(tracking_error.max()) if tracking_error.size else None,
        "final_error_deg": None if trusted and not len(tracking_times) else float(error_deg[-1]),
        "tracking_samples": len(tracking_times),
        "tracking_innovation_rms_uT": _rms(innovations),
        "final_q_wxyz": final_q.tolist(),
        "final_bias_rad_s": run["final_bias_rad_s"].tolist() if "final_bias_rad_s" in run else None,
    }
    if metrics_only:
        return {"metrics": metrics}
    result = {
        "settings": settings,
        "metrics": metrics,
        "series": {
            "time_s": times.tolist(),
            "q_est_wxyz": ([[None] * 4 for _ in range(start)] + q_est[start:].tolist()
                           if trusted else q_est.tolist()),
            "q_true_wxyz": q_true.tolist(),
            "attitude_error_deg": [None] * start + error_deg[start:].tolist() if trusted else error_deg.tolist(),
            "tracking_time_s": tracking_times.tolist(),
            "innovation_norm_uT": innovations.tolist(),
            "bias_rad_s": trace["bias_post_rad_s"].tolist() if "bias_post_rad_s" in trace else [],
        },
    }
    if config.calibrated:
        result["calibration"] = calibration
    return result
