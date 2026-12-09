"""프로젝트 runs 아래에서 학습에서 선택한 센서와 Split 가중치를 찾는다."""

from contextlib import contextmanager
from dataclasses import InitVar, asdict, dataclass, field
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from pickle import UnpicklingError

from srcs.datasets.windows import profile_filename
from srcs.configs.paths import current_layout
from srcs.training.options import WEB_RECORDED, checkpoint_options, diagnostic_reason, nondefault_options

from .filter_data import local_datasets
from .mag_gate_options import mag_gate_label


def runs_root():
    return globals().get("RUNS") or current_layout().runs


def __getattr__(name):
    if name == "RUNS":
        return current_layout().runs
    raise AttributeError(name)


INJECTION_LABELS = {"film": "FiLM", "shift": "이동만", "gain_scale": "이득 배율", "attention": "어텐션",
                    "gain_sigmoid": "이득 0–1"}


@dataclass(frozen=True)
class Stage9Run:
    id: str
    label: str
    filename: str
    profile: str
    kind: str
    sensor_nn: bool
    features: bool
    joint: bool
    warmup: int
    window_s: int | None
    pretrain_updates: int
    selected_step: int | None
    best_round: int | None
    checkpoint_sha256: str
    manifest_sha256: str
    split_sha256: str
    training_source: dict | None
    verified_folder: InitVar[Path | None] = None
    options: dict = field(default_factory=dict)
    start_gate_sha256: str | None = None
    gyro_nominal_hz: float = 10

    def __post_init__(self, verified_folder):
        object.__setattr__(self, "_folder", verified_folder)

    def public(self):
        record = asdict(self)
        if self.gyro_nominal_hz == 10:
            del record["gyro_nominal_hz"]
        if not self.options:
            del record["options"]
        if self.start_gate_sha256 is None:
            del record["start_gate_sha256"]
        return record

    @property
    def validation_window_count(self):
        config = self.path.with_name("config.json")
        return _read_json(config, _signature(config)).get("selected_validation_windows")

    @property
    def path(self):
        path = (self._folder or _run_folder(self.id)) / self.filename
        _signature(path)
        return path


def _signature(path):
    if path.resolve() != path:
        raise ValueError("학습 가중치와 설정은 runs 안의 일반 파일이어야 합니다.")
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size


def _run_folder(identifier):
    if not isinstance(identifier, str) or not identifier:
        raise ValueError("학습 실행을 선택하세요.")
    parts = identifier.split("/")
    for part in parts:
        profile_filename(part)  # 빈 성분, .., 드라이브 문자와 Windows 장치명 등을 거부한다.
    path = runs_root().joinpath(*parts)
    if path.resolve() != path or not path.is_dir():
        raise ValueError("저장된 학습 실행을 찾을 수 없습니다.")
    return path


def _web_result(folder, web):
    if web:
        path = folder / "web_result.json"
        if not path.is_file():
            raise ValueError("웹 학습이 완료되어 선택된 가중치가 준비될 때까지 기다리세요.")
        return _read_json(path, _signature(path))
    return None


@lru_cache(maxsize=64)
def _manifest_width(path, signature):
    data = path.read_bytes()
    return sha256(data).hexdigest(), json.loads(data)["window_s"]


@lru_cache(maxsize=32)
def _completed_lane_width(path, signature):
    # 초기 형식의 training.jsonl에는 한 묶음의 마지막 offset 바로 뒤에 다음 묶음의 60초가 온다.
    previous = None
    with path.open("rb") as stream:
        for line in stream:
            offset = json.loads(line)["offset"]
            if offset == 60 and previous is not None:
                return previous + 10
            previous = offset
    return None


def _training_width(config, folder):
    if "window_s" in config:
        width = config["window_s"]
        if type(width) is not int or width <= 0:
            raise ValueError("학습 창 길이가 올바르지 않습니다.")
        return width
    # 초기 실행에는 창 길이가 없었다. 같은 원본 manifest 또는 한 묶음 전체의 실제 기록을 사용한다.
    for root in local_datasets().values():
        try:
            path = root / "manifest.json"
            digest, width = _manifest_width(path, _signature(path))
        except (OSError, ValueError, KeyError):
            continue
        if digest == config["dataset"]["manifest_sha256"]:
            return width
    for lane_log in sorted(folder.parent.glob("*/training.jsonl")):
        try:
            cfg = lane_log.with_name("config.json")
            if _read_json(cfg, _signature(cfg))["dataset"] == config["dataset"]:
                width = _completed_lane_width(lane_log, _signature(lane_log))
                if width is not None:
                    return width
        except (OSError, KeyError, ValueError):
            continue
    return None


@lru_cache(maxsize=32)
def _read_json(path, signature):
    return json.loads(path.read_bytes())


def _archived_selection(folder, digest):
    # 초기 버전이 별도 보관한 요약에서도 동일한 best.pt의 사전학습 선택을 복원한다.
    path = folder.parent / "runs_summary.json"
    if not path.is_file():
        return None
    summary = _read_json(path, _signature(path)).get(folder.name, {})
    if summary.get("files", {}).get("best.pt", {}).get("sha256") == digest:
        return summary.get("sensor_pretraining", {}).get("selected_step")
    return None


@lru_cache(maxsize=64)
def _inspect(folder, identifier, filename, config_sig, model_sig, marker_sig, recover_width):
    import torch

    cfg = _read_json(folder / "config.json", config_sig)
    data = (folder / filename).read_bytes()
    digest = sha256(data).hexdigest()
    saved = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
    options = checkpoint_options(saved, config=cfg)
    gate_options = {}
    if "mag_gate" in saved:
        info = saved["mag_gate"]
        gate_options = dict(mag_gate=info["form"], mag_gate_training=info["training"])
        if any(cfg.get(key) != value for key, value in gate_options.items()):
            raise ValueError("학습 설정과 체크포인트의 자력계 배율 꼴 또는 방법이 다릅니다.")
    kind = "split" if filename == "best.pt" else "sensor"
    if kind == "split":
        sensor_nn, features, joint = (cfg[k] for k in ("sensor_nn", "features", "joint"))
        if not all(type(v) is bool for v in (sensor_nn, features, joint)) or ((features or joint) and not sensor_nn):
            raise ValueError("학습 실행의 센서·FiLM·연계 설정이 올바르지 않습니다.")
        if not isinstance(saved["gain"], dict) or isinstance(saved["sensor"], dict) != sensor_nn:
            raise ValueError("센서·이득 가중치가 기록된 학습 구성과 다릅니다.")
        best_round = saved["round"]
        if type(best_round) is not int or not 1 <= best_round <= cfg["rounds"]:
            raise ValueError("선택한 학습 라운드가 올바르지 않습니다.")
        selected = cfg.get("selected_step")
        if recover_width and sensor_nn and selected is None:
            selected = _archived_selection(folder, digest)
        mode = "연계 학습" if joint else ("센서 고정" if sensor_nn else "원시 센서")
        label = f"Split · {mode}"
        if features:
            label += " · " + INJECTION_LABELS[options["injection"]]
        if "mag_gate" in gate_options:
            label += " · " + mag_gate_label(gate_options)
    else:
        if (saved.get("kind") != "stage9_pretrained_sensor" or not isinstance(saved["sensor"], dict)
                or saved["config"]["dataset"] != cfg["dataset"]):
            raise ValueError("사전학습 센서의 프로파일·분할 설정이 실행 기록과 다릅니다.")
        sensor_nn, features, joint = True, False, False
        selected, best_round = saved["selected_step"], None
        label = "MEKF · 센서 사전학습"
    if "gyro_dt_input" in options:
        label += " · 시간 간격 입력"
    profile = cfg["dataset"]["profile"]
    profile_filename(profile)
    result = _read_json(folder / "web_result.json", marker_sig) if marker_sig else None
    name = (result or {}).get("name") or identifier
    return Stage9Run(
        id=identifier, label=f"{label} ({name})", filename=filename, profile=profile, kind=kind,
        sensor_nn=sensor_nn, features=features, joint=joint, warmup=cfg["warmup"] if joint else 0,
        window_s=_training_width(cfg, folder) if recover_width or "window_s" in cfg else None,
        pretrain_updates=cfg["pretrain_updates"] if sensor_nn else 0, selected_step=selected,
        best_round=best_round, checkpoint_sha256=digest, manifest_sha256=cfg["dataset"]["manifest_sha256"],
        split_sha256=cfg["dataset"]["split_sha256"], training_source=cfg.get("training_source"),
        verified_folder=None if folder == runs_root() / identifier else folder,
        options=nondefault_options(options, features=features, keep=cfg.keys() & WEB_RECORDED) | gate_options,
        gyro_nominal_hz=cfg.get("gyro_nominal_hz", 10),
        start_gate_sha256=cfg["start_gate_sha256"] if kind == "split" and "start_gate" in saved else None,
    )


def get_stage9_run(identifier, expected_sha256=None, *, recover_width=True):
    """recover_width=False restricts historical recovery to records inside the selected run."""
    return inspect_checkpoint(_run_folder(identifier), identifier=identifier, web=identifier.split("/")[0] == "web_stage9",
                              expected_sha256=expected_sha256, recover_width=recover_width)


def inspect_checkpoint(folder, *, identifier, web, expected_sha256=None, recover_width=False):
    """Inspect model bytes inside the leased directory. Local history recovery is opt-in."""
    try:
        _web_result(folder, web)
        marker_sig = _signature(folder / "web_result.json") if web else None
        config_path = folder / "config.json"
        config_sig = _signature(config_path)
        cfg = _read_json(config_path, config_sig)
        filename = "best.pt" if "sensor_nn" in cfg else "pretrain_selected.pt"
        item = _inspect(folder, identifier, filename, config_sig, _signature(folder / filename), marker_sig, recover_width)
    except (OSError, ImportError, EOFError, UnpicklingError, LookupError, AttributeError, TypeError, RuntimeError) as exc:
        raise ValueError(f"학습 실행 {identifier}의 선택 가중치와 학습 설정을 읽을 수 없습니다.") from exc
    if expected_sha256 is not None and expected_sha256 != item.checkpoint_sha256:
        raise ValueError("선택한 학습 가중치가 변경됐습니다. 실행 목록을 새로고침하세요.")
    return item


@dataclass(frozen=True)
class ModelAsset:
    run: Stage9Run
    path: Path
    origin: dict


@contextmanager
def stage9_asset(store, asset_id, expected_sha256):
    """Keep a verified model leased until its last consumer has finished."""
    with store.asset_resolver.lease(asset_id, "training_result") as (root, info, _):
        origin = info["origin"]
        if origin["sha256"] != expected_sha256 or (origin["web"] and not origin["marker"]):
            raise ValueError("선택한 학습 가중치의 출처나 SHA-256이 다릅니다.")
        run = inspect_checkpoint(root, identifier=origin["run_id"], web=origin["web"], expected_sha256=expected_sha256)
        yield ModelAsset(run, root / run.filename, dict(origin))


def stage9_catalog():
    runs, errors = [], []
    for root, dirs, files in os.walk(runs_root()):
        folder = Path(root)
        dirs[:] = sorted(d for d in dirs if (folder / d).resolve() == folder / d)
        if "config.json" not in files or not {"best.pt", "pretrain_selected.pt"}.intersection(files):
            continue
        identifier = folder.relative_to(runs_root()).as_posix()
        if identifier.startswith("web_stage9/") and "web_result.json" not in files:
            continue
        try:
            runs.append(get_stage9_run(identifier).public())
        except ValueError as exc:
            errors.append(f"{identifier} · {exc}")
    return runs, errors


def stage9_models(run, *, allow_diagnostic=False):
    """동일 SHA의 센서·이득을 한 파일에서 함께 읽는다. 모델 실행 상태는 각 창에서 새로 만든다."""
    return _models(run.path, run.checkpoint_sha256, run.kind, run.features, run.sensor_nn, allow_diagnostic)


@lru_cache(maxsize=12)
def _models(path, digest, kind, features, sensor_nn, allow_diagnostic=False):
    import torch
    from srcs.filters.split_gain import build_gain, load_gain
    from srcs.sensors.calibration import build_sensor

    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("학습 가중치가 변경됐습니다. 실행 목록을 새로고침하세요.")
    saved = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
    options = checkpoint_options(saved, path=path)
    if kind == "split" and not allow_diagnostic:
        reason = diagnostic_reason(options)
        if reason:
            raise ValueError(reason)
    try:
        gain = sensor = None
        if kind == "split":
            if "mag_gate" in saved:
                gain = load_gain(BytesIO(data), allow_mag_gate=True, allow_diagnostic=allow_diagnostic)
            else:
                gain = build_gain(saved["norm"], context=features, initial_gain_scale=saved["norm"]["alpha"],
                                  seed=options["seed"], options=options)
                gain.load_state_dict(saved["gain"], strict=True)
                gain.gyro_nominal_hz = saved["norm"].get("gyro_nominal_hz", 10)
                gain.gyro_dt_input = saved["norm"].get("gyro_dt_input")
            gain.eval().requires_grad_(False)
            if "start_gate" in saved:
                gain.start_gate = saved["start_gate"]
        if sensor_nn:
            # 만들어 둔 모듈의 초기 가중치는 저장된 버퍼·파라미터로 전부 교체한다.
            sensor = build_sensor(saved["norm"])
            sensor.load_state_dict(saved["sensor"], strict=True)
            sensor.gyro_nominal_hz = saved["norm"].get("gyro_nominal_hz", 10)
            sensor.eval().requires_grad_(False)
    except (KeyError, ValueError, RuntimeError, TypeError) as exc:
        raise ValueError(f"학습 실행 {path.parent.name}의 모델을 복원할 수 없습니다.") from exc
    return sensor, gain
