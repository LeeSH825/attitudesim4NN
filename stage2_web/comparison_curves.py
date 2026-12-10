"""Window-relative comparison plots and exact cursor readings from evaluation records."""

import numpy as np

from srcs.attitude.quaternion import qnormalize
from .attitude_preview import attitude_rpy_deg
from .experiment_view import _window_sensor_data, window_truth


MAX_POINTS = 1200
VIEWS = {"error", "rpy", "axisError", "rate", "mag", "bias", "magError"}


def axis_error_deg(estimate, truth):
    """3-2-1 angles of the inverse of conj(estimate) × truth (wxyz convention)."""
    e, t = qnormalize(estimate), qnormalize(truth)
    ew, tw = e[:, :1], t[:, :1]
    ev, tv = e[:, 1:], t[:, 1:]
    w = (ew * tw + (ev * tv).sum(axis=1, keepdims=True)).ravel()
    x, y, z = (ew * tv - tw * ev - np.cross(ev, tv)).T
    return np.rad2deg(np.column_stack((
        np.arctan2(2 * (y*z - w*x), 1 - 2 * (x*x + y*y)),
        -np.arcsin(np.clip(2 * (x*z + w*y), -1, 1)),
        np.arctan2(2 * (x*y - w*z), 1 - 2 * (y*y + z*z)),
    )))


def curve_values(times, values, *, sensor, start, end, at=None):
    times, values = np.asarray(times), np.asarray(values)
    if at is not None:
        i = np.searchsorted(times, at - 1e-8)
        if i == len(times) or abs(times[i] - at) > 1e-8:
            return [], []
        return [float(times[i])], [float(values[i]) if np.isfinite(values[i]) else None]
    lower, upper = times.searchsorted(start), times.searchsorted(end, side="right")
    times, values = times[lower:upper], values[lower:upper]
    if len(times) > MAX_POINTS:
        if sensor:
            # Non-overlapping groups of adjacent native samples, including the tail.
            edges = np.linspace(0, len(times), MAX_POINTS + 1, dtype=int)
            counts = np.diff(edges)
            times = np.add.reduceat(times, edges[:-1]) / counts
            values = np.add.reduceat(values, edges[:-1]) / counts
        else:
            ix = np.linspace(0, len(times) - 1, MAX_POINTS, dtype=int)
            times, values = times[ix], values[ix]
    return times.tolist(), np.where(np.isfinite(values), values, None).tolist()


def gyro_update_means(values, timing, times):
    """갱신 사이에 도착한 창 안의 자이로 표본을 평균한다."""
    positions = np.searchsorted(timing.mag, times)
    if np.any(positions >= len(timing.mag)) or not np.array_equal(timing.mag[positions], times):
        raise ValueError("진단 시각과 저장된 자력계 관측 시각이 다릅니다.")
    if timing.legacy:
        grouped = values.reshape(-1, int(timing.nominal_hz), *values.shape[1:])
        return grouped[positions].mean(axis=1)
    return np.asarray([values[a:b].mean(axis=0) if a < b else np.full(values.shape[1:], np.nan)
                       for a, b in zip(np.maximum(timing.counts[positions], timing.history_count),
                                       timing.counts[positions + 1])])


def comparison_curves(store, experiment, dataset_id, window, params):
    view = params.get("view")
    axis = int(params.get("axis", 0))
    start = float(params.get("start_s", 0))
    end = float(params.get("end_s", np.inf))
    at = float(params["at_s"]) if "at_s" in params else None
    if (view not in VIEWS or axis not in range(3) or not np.isfinite(start) or start < 0
            or ("end_s" in params and not np.isfinite(end)) or not start < end
            or (at is not None and (not np.isfinite(at) or at < 0))):
        raise ValueError("보는 값, 축, 시간 범위를 확인하세요.")
    manager = store.experiments
    condition_id = params.get("condition_id")
    conditions = {c["id"]: c for c in experiment["conditions"]}
    if condition_id is not None and condition_id not in conditions:
        raise ValueError("이 실험의 필터 조건을 선택하세요.")
    sensor = view in {"rate", "mag", "bias", "magError"}
    lines = []

    def add(key, label, times, values, *, truth=False, wrap=False):
        if not len(times):
            return
        native = np.asarray(times)
        step = float(native[1] - native[0]) if len(native) > 1 else None
        irregular = step is not None and not np.allclose(
            native, native[0] + np.arange(len(native)) * step, rtol=0, atol=1e-8)
        cursor = at
        if at is not None and params.get("snap_line") == key and native[0] <= at <= native[-1]:
            right = int(native.searchsorted(at))
            left = max(0, right - 1)
            cursor = native[left if at - native[left] < native[right] - at else right]
        t, v = curve_values(times, values, sensor=sensor, start=start, end=end, at=cursor)
        count = native.searchsorted(end, side="right") - native.searchsorted(start)
        lines.append(dict(key=key, label=label, times=t, values=v, truth=truth, wrap=wrap,
                          reduced=bool(count > MAX_POINTS), first_s=float(native[0]), last_s=float(native[-1]),
                          step_s=step, **({"irregular": True} if irregular else {})))

    if condition_id is None:
        if view == "rpy":
            ref = window_truth(store, experiment, dataset_id, window, full=True)
            add("truth", "참자세", ref["time_s"], np.asarray(ref["truth_rpy_deg"])[:, axis],
                truth=True, wrap=axis != 1)
        elif view in {"rate", "mag", "magError"}:
            kind = "gyro" if view == "rate" else "mag"
            with _window_sensor_data(store, experiment, dataset_id, window, kind) as data:
                _, _, _, times, raw, truth, _ = data
                if view == "rate":
                    add("truth", "참 각속도", times, np.rad2deg(truth[:, axis]), truth=True)
                    add("raw", "원시 자이로", times, np.rad2deg(raw[:, axis]))
                elif view == "mag":
                    add("truth", "참 본체 자기장", times, truth[:, axis], truth=True)
                    add("raw", "원시 자력계", times, raw[:, axis])
                else:
                    add("raw", "원시 자력계 − 참값", times, raw[:, axis] - truth[:, axis])
        return {"lines": lines}

    condition = conditions[condition_id]
    label = condition["label"]
    if not sensor:
        trace = manager.trace(experiment["id"], dataset_id, window, condition_id)
        active = np.isfinite(trace["q_est_wxyz"]).all(axis=1)
        if view == "error":
            values = trace["attitude_error_deg"]
        elif view == "rpy":
            values = np.full(len(active), np.nan)
            if active.any():
                values[active] = attitude_rpy_deg(trace["q_est_wxyz"][active])[:, axis]
        else:
            values = np.full(len(active), np.nan)
            values[active] = axis_error_deg(trace["q_est_wxyz"][active], trace["q_true_wxyz"][active])[:, axis]
        add("estimate", label, trace["time_s"], values, wrap=view != "error" and axis != 1)
    elif view in {"mag", "magError"}:
        data = manager.mag_trace(experiment, dataset_id, window, condition_id)
        if len(data["correction_time_s"]):
            if view == "mag":
                ix = np.searchsorted(data["time_s"], data["correction_time_s"])
                add("calibrated", label + " · 보정 자력계", data["correction_time_s"], data["mag_used_uT"][ix, axis])
            else:
                add("correction", label + " · 보정량", data["correction_time_s"], data["mag_correction_uT"][:, axis])
    else:
        data = manager.gyro_trace(experiment, dataset_id, window, condition_id)
        if view == "bias":
            add("estimate", label, data["bias_time_s"], np.rad2deg(data["bias_est_rad_s"][:, axis]))
        else:
            add("estimate", label + " · 추정", data["gyro_time_s"], np.rad2deg(data["rate_est_rad_s"][:, axis]))
            if _calibrates_gyro(condition):
                # The diagnostics record raw minus calibrated gyro at 1 Hz, before MEKF bias removal.
                from .filter_internals import experiment_internals
                result = experiment_internals(manager, experiment["id"], dataset_id, window, condition_id, hidden=False)
                delta = result["series"].get("gyro_correction_deg_s")
                if delta:
                    with _window_sensor_data(store, experiment, dataset_id, window, "gyro", with_timing=True) as data:
                        _, _, _, _, raw, _, _, timing = data
                        seconds = np.asarray(result["time_s"])
                        raw_mean = np.rad2deg(gyro_update_means(raw[:, axis], timing, seconds))
                        values = raw_mean - np.asarray(delta)[:, axis]
                        interval = "1초" if timing.mag_rate_hz == 1 else "자력계 구간"
                        add("calibrated", label + f" · 보정 자이로 ({interval} 평균)", seconds, values)
    return {"lines": lines}


def _calibrates_gyro(condition):
    config = condition["config"]
    if "stage9" in condition:
        return bool(condition["stage9"]["sensor_nn"])
    return config.get("gyro_model", "none") != "none" or config.get("method") == "sensor_nn_mekf"
