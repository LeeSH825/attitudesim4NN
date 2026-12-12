"""TRAIN 정규화부터 센서 선택, 이득·연계 학습, VAL 체크포인트 선택까지 실행한다."""

from hashlib import sha256
from io import BytesIO
from itertools import islice
import json
import math
import os
from pathlib import Path
import warnings

from filelock import FileLock
import numpy as np
import torch

from .artifacts import (code_sha256, load_checkpoint, log_record, restore_log,
                        save_checkpoint, start_run, write_json)
from .data import acquisition_for_start, fit_norm, make_batch, observation_count, start_offset, with_dt_input
from .gain import SEGMENT_SECONDS, mag_gate_scales, make_optimizers, train_round, training_schedule, trusted_round, validate
from .options import (RECORDED_STARTS, SCALE_FIELDS, WEB_RECORDED, GyroTimeInputNeedsCNN, checkpoint_features, checkpoint_options, config_options,
                      gate_tracking, initial_state_record, mag_gate_settings, nondefault_options, recorded_scales,
                      scale_usage, scale_values,
                      resolve_mag_gate, validate_checkpoint_timing, validate_feature_options, validate_mag_gate)
from .sensors import ATTITUDE_LOSS_SCALE, loss_scales, pretrain_sensor, refit_context

if "." in __package__:
    from ..filters.acquisition import RAW60_SECONDS
    from ..filters.mag_gate import MagGate, gate_from_metadata, read_mag_gate
    from ..filters.split_filter import restore_split_state
    from ..filters.split_gain import build_gain
    from ..sensors.calibration import build_sensor
    from ..sensors.timing import LEGACY_GYRO_HZ
else:
    from filters.acquisition import RAW60_SECONDS
    from filters.mag_gate import MagGate, gate_from_metadata, read_mag_gate
    from filters.split_filter import restore_split_state
    from filters.split_gain import build_gain
    from sensors.calibration import build_sensor
    from sensors.timing import LEGACY_GYRO_HZ


DEFAULT_PRETRAIN_UPDATES = 300


def _setup(threads, seed=11):
    if type(threads) is not int or threads < 1:
        raise ValueError("threads는 양의 정수여야 합니다.")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)


def _dataset_key(ds):
    return dict(profile=ds.profile, manifest_sha256=ds.manifest_sha256, split_sha256=ds.split_sha256)


def _runtime(ds):
    return dict(code_sha256=code_sha256(), torch_version=str(torch.__version__),
                cache_mib=getattr(ds, "cache_mib", None), cache_windows=getattr(ds, "cache_windows", None),
                blas_thread_env={name: os.environ.get(name) for name in
                                 ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})


def _config(ds, threads, batch, options, *, features, record_web_options, sensor_only=False, sensor_nn=True):
    if type(batch) is not int or batch < 1:
        raise ValueError("배치는 양의 정수여야 합니다.")
    if not len(ds.ids("TRAIN")) or not len(ds.validation_ids):
        raise ValueError("TRAIN 창과 잠금 파일에서 선택한 VAL 창이 모두 필요합니다.")
    source = getattr(ds, "training_source", {})
    test_count = source.get("test_windows", 0) if source.get("kind") == "collection" else len(ds.ids("TEST"))
    if not test_count:
        raise ValueError("이 데이터에는 TEST 창이 없어 최종 평가를 할 수 없습니다.")
    if ds.window_s < RAW60_SECONDS + SEGMENT_SECONDS:
        if start_offset(options["start"]) == 0:
            raise ValueError("센서 손실 척도와 특징 정규화에는 70초 이상의 창이 필요합니다.")
        raise ValueError("raw60과 학습 구간을 포함해 한 창이 70초 이상이어야 합니다.")
    source = {"training_source": ds.training_source} if hasattr(ds, "training_source") else {}
    config = dict(dataset=_dataset_key(ds), seed=options["seed"], threads=threads, batch=batch,
                  window_s=ds.window_s, train_windows=len(ds.ids("TRAIN")),
                  selected_validation_windows=len(ds.validation_ids), **source, **_runtime(ds))
    config["run_settings"] = dict(mag_nn=options["mag_nn"] if sensor_nn else "none",
                                  seed=options["seed"], validation_windows=len(ds.validation_ids), test_windows=test_count,
                                  gyro_rad_s=ds.sigmas["gyro_rad_s"], mag_uT=ds.sigmas["mag_uT"],
                                  gyro_source=ds.sigmas.get("gyro_source") or ds.sigmas.get("source") or "데이터셋 profile_sigmas",
                                  mag_source=ds.sigmas.get("mag_source") or ds.sigmas.get("source") or "데이터셋 profile_sigmas")
    if options["feature_control"] == "batch_roll":
        if (batch < 2 or len(ds.ids("TRAIN")) % batch == 1 or len(ds.validation_ids) < 2
                or len(ds.validation_ids) % batch == 1):
            raise ValueError("batch_roll에는 모든 학습·검증 묶음마다 두 개 이상의 창이 필요합니다.")
    config.update(nondefault_options(options, features=features, keep=WEB_RECORDED if record_web_options else ()))
    if recorded_scales(options, required=getattr(ds, "requires_filter_scales", False)):
        config["scale_usage"] = scale_usage(uses_cnn=sensor_nn and options["gyro_nn"] != "affine",
                                            uses_gain=not sensor_only, fields=options)
    if options["start"] in RECORDED_STARTS:
        ds.check_start_attitudes(options["start"])
        config.update(initial_state_record(options["start"], options["initial_state"], uses_covariance=sensor_only))
    if getattr(ds, "gyro_nominal_hz", LEGACY_GYRO_HZ) != LEGACY_GYRO_HZ:
        config["gyro_nominal_hz"] = ds.gyro_nominal_hz
    config.update(getattr(ds, "sample_rates", {}))
    if "mag_check" in options["feature_sources"]:
        config["mag_check_normalization_attitude"] = f"{options['start']}_initial_filter_qprior"
    return config


def _validate_pretrain_updates(updates):
    if type(updates) is not int or updates < 0:
        raise ValueError("사전학습 횟수는 0 이상의 정수여야 합니다.")


def _pretrain_config(ds, source, updates, batch, threads, selected_step=None):
    _validate_pretrain_updates(updates)
    return dict(pretrain_source=source, pretrain_updates=updates, selected_step=selected_step,
                pretrain_batch=batch, pretrain_sample_size=min(batch, len(ds.ids("TRAIN"))) if batch else 0,
                pretrain_threads=threads)


def _prepare_sensor(ds, norm, out, config, on_pretrain_record):
    sensor = build_sensor(norm)
    options = config_options(config)
    scales = loss_scales(sensor, ds, mag_nn=options["mag_nn"])
    with (out / "pretrain.jsonl").open("wb") as stream:
        def record(row):
            log_record(stream, row)
            if on_pretrain_record is not None:
                on_pretrain_record(row)

        result = pretrain_sensor(sensor, ds, scales, updates=config["pretrain_updates"],
                                 batch=config["pretrain_batch"], on_record=record,
                                 seed=options["seed"], mag_nn=options["mag_nn"])
    config["selected_step"] = result["selected_step"]
    save_checkpoint(out / "pretrain_selected.pt", dict(
        kind="stage9_pretrained_sensor", config=config, norm=norm, sensor=sensor.state_dict(),
        scales=scales, selected_step=result["selected_step"], **_saved_options(options, config),
    ))
    write_json(out / "config.json", config)
    return sensor


def _saved_options(options, config):
    keep = [key for key in WEB_RECORDED if key in config]
    values = nondefault_options(options, features=config.get("features", False), keep=keep)
    return {"options": values} if values else {}


def pretrain(ds, out_dir, *, pretrain_updates=DEFAULT_PRETRAIN_UPDATES, batch=128, threads=1,
             on_pretrain_record=None, options=None, record_web_options=False):
    """프로파일의 센서를 한 번 학습하고, 다른 실행에 전달할 체크포인트 경로를 반환한다."""
    options = validate_feature_options(options, features=False, joint=False)
    if options["start"] not in ("raw60", "calibrated60", *RECORDED_STARTS):
        raise ValueError("필터 시작 방식은 센서를 고정하는 Split 학습에서만 변경할 수 있습니다.")
    _validate_pretrain_updates(pretrain_updates)
    _setup(threads, seed=options["seed"])
    config = _config(ds, threads, batch, options, features=False, record_web_options=record_web_options, sensor_only=True)
    if options["start"] in RECORDED_STARTS:
        config["pretrain_initial_state_usage"] = "센서 보정 손실에는 쓰이지 않음"
    config.update(_pretrain_config(ds, "inline", pretrain_updates, batch, threads))
    out = start_run(out_dir, config)
    ds = with_dt_input(ds, options.get("gyro_dt_input"))
    norm = fit_norm(ds, gyro_nn=options["gyro_nn"], gyro_dt_input=options.get("gyro_dt_input"),
                    filter_scales=options)
    _prepare_sensor(ds, norm, out, config, on_pretrain_record)
    return out / "pretrain_selected.pt"


def train(ds, out_dir, sensor_nn=False, features=False, joint=False, *, rounds=None,
          pretrain_updates=None, warmup=None, batch=128, passes=1, threads=1,
          validate_every=200, pretrained=None, on_pretrain_record=None, pretrained_sha256=None, options=None,
          record_web_options=False, mag_gate=None, mag_gate_file=None, mag_gate_sha256=None,
          pretrain_mag_gate=False):
    """정해진 예산을 모두 실행하고 마지막 모델과 선택된 round·VAL 평균 RMS를 반환한다.

    rounds는 전체 일정의 앞부분만 실행할 때 지정한다. pretrained에는 같은 데이터셋과
    프로파일로 만든 pretrain_selected.pt를 넘긴다. 직접 사전학습하는 경우의 기본값은
    300회다. on_pretrain_record는 로그가 기록될 때마다 해당 행을 받는다.
    """
    options = validate_feature_options(options, features=features, joint=joint)
    trusted = options["start"] == "trusted60"
    if trusted and (not sensor_nn or joint):
        raise ValueError("믿을 초 60개 시작은 보정 NN을 고정한 학습에서만 고를 수 있습니다.")
    gate = None
    if mag_gate is not None or mag_gate_file is not None or mag_gate_sha256 is not None or pretrain_mag_gate:
        gate_options = resolve_mag_gate(mag_gate)
        validate_mag_gate(gate_options, sensor_nn=sensor_nn, joint=joint, injection=options["injection"],
                          mag_gate_file=mag_gate_file, mag_gate_sha256=mag_gate_sha256,
                          pretrain_mag_gate=pretrain_mag_gate)
        if gate_options["mag_gate"] != "none":
            gate = gate_options
    gate_settings = mag_gate_settings(gate)
    changed = nondefault_options(options, features=features)
    if not sensor_nn and "gyro_dt_input" in changed:
        raise GyroTimeInputNeedsCNN()
    if options["start"] != "raw60" and options["start"] not in RECORDED_STARTS and (not sensor_nn or joint):
        raise ValueError("필터 시작 방식을 변경하려면 센서를 고정하세요 (sensor_nn=True, joint=False).")
    if not sensor_nn and ("gyro_nn" in changed or "mag_nn" in changed):
        raise ValueError("gyro_nn 또는 mag_nn을 변경하려면 sensor_nn을 켜세요.")
    if (features or joint or pretrained is not None) and not sensor_nn:
        raise ValueError("특징, 연계 학습, 사전학습 가중치를 사용하려면 sensor_nn을 켜세요.")
    if pretrained_sha256 is not None and pretrained is None:
        raise ValueError("SHA-256을 확인할 사전학습 가중치가 필요합니다.")
    _setup(threads, seed=options["seed"])
    config = _config(ds, threads, batch, options, features=features, record_web_options=record_web_options, sensor_nn=sensor_nn)
    ds = with_dt_input(ds, options.get("gyro_dt_input"))
    if mag_gate_file is not None:
        gate_module, gate_source = read_mag_gate(mag_gate_file, gate["mag_gate"], mag_gate_sha256)
        if (not isinstance(gate_source, dict) or gate_source.get("dataset") != config["dataset"]
                or gate_source.get("validation_windows") != len(ds.validation_ids)):
            raise ValueError("같은 자료의 TRAIN으로 학습하고 전체 VALID로 선택한 자력계 배율이 필요합니다.")
    if pretrain_updates is not None and (type(pretrain_updates) is not int or pretrain_updates < 0):
        raise ValueError("사전학습 횟수는 0 이상의 정수여야 합니다.")
    if type(passes) is not int or passes < 1 or type(validate_every) is not int or validate_every < 1:
        raise ValueError("passes와 validate_every는 양의 정수여야 합니다.")
    if warmup is None:
        warmup = 100 if joint else 0
    if type(warmup) is not int or warmup < 0:
        raise ValueError("warmup은 0 이상의 정수여야 합니다.")
    if not joint and warmup:
        warnings.warn("센서 연계 갱신이 꺼져 있어 warmup은 0으로 기록합니다.", stacklevel=2)
        warmup = 0
    segments, remainder = divmod(ds.window_s - start_offset(options["start"]), SEGMENT_SECONDS)
    if remainder:
        raise ValueError(f"{options['start']} 이후의 창 길이는 10초의 배수여야 합니다.")
    total = math.ceil(len(ds.ids("TRAIN")) / batch) * passes * segments
    if rounds is None:
        rounds = total
    if type(rounds) is not int or not 1 <= rounds <= total:
        raise ValueError(f"rounds는 1부터 전체 일정 {total} 사이의 정수여야 합니다.")
    config.update(sensor_nn=sensor_nn, features=features, joint=joint, rounds=rounds, passes=passes,
                  warmup=warmup, validate_every=validate_every)
    if pretrain_mag_gate or trusted:
        from .mag_gate_pretraining import START_GATE, START_LOG, disturbance_sizes, pretrain_gate
        gate_sizes = disturbance_sizes(ds, gate_settings["mag_gate_min_disturbance_uT"])

    if pretrained is not None:
        contents = Path(pretrained).read_bytes()
        digest = sha256(contents).hexdigest()
        if pretrained_sha256 is not None and pretrained_sha256 != digest:
            raise ValueError("선택 후 사전학습 가중치가 변경되었습니다. 체크포인트를 다시 선택하세요.")
        saved = load_checkpoint(BytesIO(contents))
        sensor_options = checkpoint_options(saved, path=pretrained)
        validate_checkpoint_timing(saved, getattr(ds, "gyro_nominal_hz", LEGACY_GYRO_HZ),
                                   options.get("gyro_dt_input"))
        for key in ("gyro_nn", "mag_nn"):
            if sensor_options[key] != options[key]:
                raise ValueError(f"요청한 {key}={options[key]}과 사전학습 체크포인트의 값 {sensor_options[key]}이 다릅니다.")
        if saved.get("kind") != "stage9_pretrained_sensor" or saved["config"]["dataset"] != config["dataset"]:
            raise ValueError("같은 데이터셋·프로파일에서 선택한 사전학습 체크포인트가 필요합니다.")
        source = saved["config"]
        if source.get("selected_validation_windows") != len(ds.validation_ids):
            raise ValueError("전체 VALID 창으로 선택한 사전학습 센서가 필요합니다.")
        step = saved["selected_step"]
        if (step is None and source["pretrain_updates"] != 0) or (
                step is not None and (type(step) is not int or not 1 <= step <= source["pretrain_updates"])):
            raise ValueError("센서 체크포인트의 사전학습 횟수와 선택 step이 일치하지 않습니다.")
        config.update(_pretrain_config(ds, "checkpoint", source["pretrain_updates"], source["batch"],
                                       source["threads"], step))
        config["pretrained_sha256"] = digest
        if pretrain_updates is not None and pretrain_updates != config["pretrain_updates"]:
            warnings.warn(f"저장된 센서를 사용합니다. 사전학습은 체크포인트의 {config['pretrain_updates']}회이며 "
                          f"요청한 {pretrain_updates}회로 다시 실행하지 않습니다.", stacklevel=2)
        scales = scale_values(config)
        previous = scale_values(saved["norm"])
        if options["gyro_nn"] != "affine" and previous["gyro_cnn_scale_deg_s"] != scales["gyro_cnn_scale_deg_s"]:
            raise ValueError("사전학습 센서와 요청의 자이로 CNN 출력 크기가 다릅니다.")
        norm = {key: value for key, value in saved["norm"].items() if key not in SCALE_FIELDS}
        norm.update(recorded_scales(options))
        if previous["attitude_scale_deg"] != scales["attitude_scale_deg"]:
            norm["alpha"] = fit_norm(ds, filter_scales=options)["alpha"]
        sensor = build_sensor(norm)
        sensor.load_state_dict(saved["sensor"])
        out = start_run(out_dir, config)
    else:
        if sensor_nn:
            updates = DEFAULT_PRETRAIN_UPDATES if pretrain_updates is None else pretrain_updates
            config.update(_pretrain_config(ds, "inline", updates, batch, threads))
        else:
            config.update(_pretrain_config(ds, "none", 0, None, None))
            if pretrain_updates:
                warnings.warn("원시 센서 입력을 사용하므로 요청한 사전학습 횟수는 적용되지 않습니다.", stacklevel=2)
        out = start_run(out_dir, config)
        norm = fit_norm(ds, gyro_nn=options["gyro_nn"], gyro_dt_input=options.get("gyro_dt_input"),
                        filter_scales=options)
        sensor = _prepare_sensor(ds, norm, out, config, on_pretrain_record) if sensor_nn else None
    shared = (trusted and gate is not None and gate["mag_gate"] == "log_linear"
              and gate["mag_gate_training"] in ("frozen", "finetune"))
    gate_kwargs = {}
    scale_start = "calibrated60" if trusted else options["start"]
    if gate is not None:
        if pretrain_mag_gate or shared:
            supplied_sha = mag_gate_sha256
            mag_gate_file, mag_gate_sha256 = pretrain_gate(sensor, ds, out, gate_sizes,
                                                          form=gate["mag_gate"], seed=options["seed"],
                                                          start=scale_start, batch=batch, settings=gate_settings)
            gate_module, gate_source = read_mag_gate(mag_gate_file, gate["mag_gate"], mag_gate_sha256)
            if shared and supplied_sha is not None and supplied_sha.lower() != mag_gate_sha256:
                raise ValueError("지정한 배율 파일이 이 실행의 시작용 사전학습 배율과 다릅니다.")
            config["mag_gate_file"] = mag_gate_file.name
        elif mag_gate_file is None:
            gate_module = MagGate(gate["mag_gate"], seed=options["seed"], scales=mag_gate_scales(
                sensor, ds, start=scale_start, batch=batch, quantile=gate_settings["mag_gate_quantile"],
                floor=gate_settings["mag_gate_change_floor"], constants=gate_tracking(gate_settings)),
                constants=gate_tracking(gate_settings))
        gate_info = dict(form=gate["mag_gate"], training=gate["mag_gate_training"],
                         scales=gate_module.scales, constants=gate_module.constants)
        config.update(gate, mag_gate_scales=gate_info["scales"], mag_gate_constants=gate_info["constants"])
        if mag_gate_file is not None:
            gate_info.update(file_sha256=mag_gate_sha256, source=gate_source)
            config.update(mag_gate_sha256=mag_gate_sha256, mag_gate_source=gate_source)
        write_json(out / "config.json", config)
        gate_kwargs.update(mag_gate=gate_module, mag_gate_training=gate["mag_gate_training"])
    gain = build_gain(norm, context=features, initial_gain_scale=norm["alpha"], seed=options["seed"],
                      options=options, **gate_kwargs)
    if trusted:
        if shared:
            start_module, start_file, start_sha = gate_module, mag_gate_file, mag_gate_sha256
        else:
            start_file, start_sha = pretrain_gate(sensor, ds, out, gate_sizes, form="log_linear", seed=options["seed"],
                                                  start=scale_start, batch=batch, filename=START_GATE, log_name=START_LOG,
                                                  settings=gate_settings)
            start_module, _ = read_mag_gate(start_file, "log_linear", start_sha)
        # 방법 C에서는 추적 배율의 갱신과 무관하게 사전학습 직후의 계수로 시작한다.
        gain.start_gate = {key: value.detach().clone() for key, value in start_module.state_dict().items()}
        config.update(start_gate_file=start_file.name, start_gate_sha256=start_sha, start_gate_shared=shared)
        write_json(out / "config.json", config)
    scales = (refit_context(gain, sensor, ds, mag_nn=options["mag_nn"], start=options["start"]) if sensor is not None
              else (ATTITUDE_LOSS_SCALE, 1., 1.))
    initial = dict(norm=norm, gain=gain.state_dict(), sensor=sensor.state_dict() if sensor is not None else None,
                   scales=scales, round=0, **_saved_options(options, config))
    if gate is not None:
        initial["mag_gate"] = gate_info
    if trusted:
        initial["start_gate"] = gain.start_gate
    save_checkpoint(out / "joint_initial.pt", initial)
    with FileLock(out / ".training.lock", timeout=0):
        return _run_schedule(ds, out, config, gain, sensor, initial)


def resume_training(ds, out_dir):
    """학습 데이터와 설정을 확인하고 마지막으로 저장한 round 직후부터 이어간다."""
    out = Path(out_dir)
    checkpoint_path = out / "resume.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"이어 학습할 체크포인트가 없습니다: {checkpoint_path}")
    with FileLock(out / ".training.lock", timeout=0):
        saved = load_checkpoint(checkpoint_path)
        config = saved["config"]
        options = checkpoint_options(saved, path=checkpoint_path)
        validate_checkpoint_timing(saved, getattr(ds, "gyro_nominal_hz", LEGACY_GYRO_HZ),
                                   options.get("gyro_dt_input"))
        ds = with_dt_input(ds, options.get("gyro_dt_input"))
        if config["dataset"] != _dataset_key(ds):
            raise ValueError("체크포인트와 현재 데이터셋·프로파일이 다릅니다.")
        if config.get("selected_validation_windows") != len(ds.validation_ids):
            raise ValueError("이전 학습의 검증 창 선택이 다릅니다. 전체 VALID로 새 학습을 시작하세요.")
        source = getattr(ds, "training_source", {}) or config.get("training_source", {})
        test_count = source.get("test_windows", 0) if source.get("kind") == "collection" else len(ds.ids("TEST"))
        if not test_count:
            raise ValueError("이 데이터에는 TEST 창이 없어 최종 평가를 할 수 없습니다.")
        config_path = out / "config.json"
        if config_path.exists():
            written = json.loads(config_path.read_bytes())
            # CLI는 torch를 불러오기 전에 이 파일의 threads로 BLAS 환경을 설정한다.
            # 재개 이력만 다르면 두 파일을 원자적으로 교체하는 사이에 중단된 경우다.
            if ({k: v for k, v in written.items() if k != "resume_history"} !=
                    {k: v for k, v in config.items() if k != "resume_history"}):
                raise ValueError("config.json의 실행 설정이 resume.pt의 설정과 다릅니다.")
        _setup(config["threads"], seed=options["seed"])
        features = checkpoint_features(saved, path=checkpoint_path)
        gate_kwargs = {}
        if "mag_gate" in saved:
            info = saved["mag_gate"]
            if "mag_gate_file" in config:
                from .mag_gate_pretraining import PRETRAINED_GATE
                path = out / PRETRAINED_GATE
                if config["mag_gate_file"] != path.name or not path.is_file():
                    raise ValueError("재개할 실행에서 사전학습 배율 파일을 찾을 수 없습니다.")
                if sha256(path.read_bytes()).hexdigest() != config["mag_gate_sha256"]:
                    raise ValueError("사전학습 배율 파일의 SHA-256이 실행 기록과 다릅니다.")
            gate_kwargs = dict(mag_gate=gate_from_metadata(info, seed=options["seed"]),
                               mag_gate_training=info["training"])
        gain = build_gain(saved["norm"], context=features, initial_gain_scale=saved["norm"]["alpha"],
                          seed=options["seed"], options=options, **gate_kwargs)
        gain.load_state_dict(saved["gain"])
        if options["start"] == "trusted60":
            from .mag_gate_pretraining import PRETRAINED_GATE, START_GATE
            path = out / (PRETRAINED_GATE if config["start_gate_shared"] else START_GATE)
            if config["start_gate_file"] != path.name or not path.is_file():
                raise ValueError("재개할 실행에서 시작용 배율 파일을 찾을 수 없습니다.")
            if sha256(path.read_bytes()).hexdigest() != config["start_gate_sha256"]:
                raise ValueError("시작용 배율 파일의 SHA-256이 실행 기록과 다릅니다.")
            gain.start_gate = saved["start_gate"]
        sensor = build_sensor(saved["norm"]) if config["sensor_nn"] else None
        if sensor is not None:
            sensor.load_state_dict(saved["sensor"])
        return _run_schedule(ds, out, config, gain, sensor, saved, resuming=True)


def _inference_weights(saved):
    return {key: saved[key] for key in ("round", "norm", "gain", "sensor", "scales", "options", "mag_gate", "start_gate")
            if key in saved}


def _record_resume(ds, out, saved):
    config = saved["config"]
    previous = config["resume_history"][-1] if config.get("resume_history") else config
    runtime = _runtime(ds)
    changed = [key for key, value in runtime.items() if previous.get(key) != value]
    if changed:
        first = saved["round"] + 1
        warnings.warn(f"{first}라운드부터 재개 실행 환경의 변경을 기록합니다: {', '.join(changed)}", stacklevel=3)
        config.setdefault("resume_history", []).append(dict(first_round=first, **runtime))
        save_checkpoint(out / "resume.pt", saved)
    # 체크포인트 교체와 config.json 교체 사이의 중단도 다음 재개 때 복구한다.
    write_json(out / "config.json", config)


def _start_record(ids, acquisition):
    windows = [acquisition(i) for i in ids]
    return dict(tracking_start_s=[w.get("tracking_start_s", w["T"]) for w in windows],
                fallback_all_count=sum(bool(w["fallback_all"]) for w in windows))


def _run_schedule(ds, out, config, gain, sensor, saved, *, resuming=False):
    options = config_options(config)
    start = options["start"]
    first = start_offset(start)
    trusted = start == "trusted60"
    acquisition = acquisition_for_start(ds, start, sensor, start_gate=getattr(gain, "start_gate", None))
    optimizers = make_optimizers(gain, sensor)
    completed = saved["round"]
    state, best_value, best_round = None, None, None
    train_pos, val_pos = 0, 0
    if completed > 0:
        required = {"state", "best_value", "best_round", "log_sizes", "optimizers"}
        missing = required.difference(saved)
        if missing:
            raise ValueError(f"{completed}라운드 재개에 필요한 체크포인트 항목이 없습니다: {sorted(missing)}")
        state = saved["state"]
        if state is None:
            raise ValueError("재개 체크포인트에 직전 라운드의 필터 상태가 없습니다.")
        if not trusted:
            state = restore_split_state(state, gain)
        best_value, best_round = saved["best_value"], saved["best_round"]
        train_pos, val_pos = saved["log_sizes"]
        for opt, weights in zip(optimizers, saved["optimizers"], strict=True):
            if (opt is None) != (weights is None):
                raise ValueError("재개 체크포인트의 옵티마이저 상태가 학습 구성과 다릅니다.")
            if opt is not None:
                opt.load_state_dict(weights)
        if best_round == completed:
            save_checkpoint(out / "best.pt", _inference_weights(saved))
    schedule = training_schedule(ds.ids("TRAIN"), config["batch"], config["passes"], ds.window_s,
                                 seed=options["seed"], start=start)
    exclude_mag = options["mag_disturbance_loss"] == "exclude"
    lane_mask = None
    with (out / "training.jsonl").open("a+b") as train_log, (out / "validation.jsonl").open("a+b") as val_log:
        restore_log(train_log, train_pos)
        restore_log(val_log, val_pos)
        if resuming and completed < config["rounds"]:
            _record_resume(ds, out, saved)
        elif not resuming and completed == 0:
            save_checkpoint(out / "resume.pt", dict(saved, config=config))
        for index, (ids, off) in enumerate(islice(schedule, completed, config["rounds"]), start=completed):
            if off == first:
                state = None
                lane_mask = None
            starts = {}
            if trusted:
                state, phases = trusted_round(gain, sensor, optimizers[0], ds, ids, off, state, acquisition,
                                              index, saved["scales"][0])
                starts = _start_record(ids, acquisition)
            else:
                inputs, labels = make_batch(ds, ids, off, SEGMENT_SECONDS, include_qinit=state is None,
                                            acquisition=acquisition, start_mode=start)
                mask = None
                if exclude_mag and index >= config["warmup"]:
                    if lane_mask is None:
                        lane_mask = torch.from_numpy(np.stack([ds.mag_disturbance_mask(i) for i in ids]))
                        if lane_mask.shape != (len(ids), observation_count(ds, ds.window_s)):
                            raise ValueError("자력계 교란 마스크의 길이는 창의 측정 초 수와 같아야 합니다.")
                    mask = lane_mask[:, observation_count(ds, off):observation_count(ds, off + SEGMENT_SECONDS)]
                state, phases = train_round(
                    gain, sensor, optimizers, inputs, labels, state,
                    index, config["joint"], config["warmup"], saved["scales"], mag_nn=options["mag_nn"],
                    mag_disturbance_mask=mask,
                )
            completed = index + 1
            log_record(train_log, dict(round=completed, round_index=index, ids=ids, offset=off, phases=phases, **starts))
            validation_due = completed % config["validate_every"] == 0 or completed == config["rounds"]
            if validation_due:
                value, values = validate(gain, sensor, ds, ds.validation_ids, batch=config["batch"],
                                         start=start, acquisition=acquisition)
                eligible = not config["joint"] or completed > config["warmup"]
                if eligible and (best_value is None or value < best_value):
                    best_value, best_round = value, completed
                val_starts = _start_record(ds.validation_ids, acquisition) if trusted else {}
                log_record(val_log, dict(round=completed, mean_rms_deg=value, window_rms_deg=values,
                                         ids=list(ds.validation_ids), eligible=eligible, **val_starts))
            if validation_due or completed % 100 == 0:
                checkpoint = dict(norm=saved["norm"], scales=saved["scales"], round=completed,
                                  gain=gain.state_dict(), sensor=sensor.state_dict() if sensor is not None else None,
                                  **_saved_options(options, config))
                if "mag_gate" in saved:
                    checkpoint["mag_gate"] = saved["mag_gate"]
                if "start_gate" in saved:
                    checkpoint["start_gate"] = saved["start_gate"]
                save_checkpoint(out / "resume.pt", dict(
                    checkpoint, config=config, state=state if trusted else tuple(state),
                    best_value=best_value, best_round=best_round,
                    optimizers=[opt.state_dict() if opt is not None else None for opt in optimizers],
                    log_sizes=(train_log.tell(), val_log.tell()),
                ))
                if best_round == completed:
                    save_checkpoint(out / "best.pt", checkpoint)
    return dict(rounds=completed, best_round=best_round, best_rms_deg=best_value, gain=gain, sensor=sensor)
