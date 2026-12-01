"""Registered, single-spacecraft TLE histories used by the workbench and scenario API."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from sgp4.alpha5 import to_alpha5

from .received_tle import _availability
from .tle import PROJECT_ROOT, _element_epoch, _tle_pairs, _utc_text

if "." in __package__:
    from ..configs.catalog_io import catalog_name, read_catalog_document, writable_catalog
    from ..configs.paths import STATE_ROOT
else:
    from configs.catalog_io import catalog_name, read_catalog_document, writable_catalog
    from configs.paths import STATE_ROOT


TLE_CATALOG_PATH = writable_catalog("tle_histories.json")
TLE_LIVE_DIR = STATE_ROOT / "data" / "tle" / "live"
_PINNED = ContextVar("pinned_tle_histories", default=None)


@dataclass(frozen=True)
class TLEHistory:
    id: str
    label: str
    path: Path
    norad_cat_id: int | None

    def read_pairs(self):
        try:
            with self.path.open(encoding="ascii") as stream:
                pairs = list(_tle_pairs(stream))
        except OSError as exc:
            raise ValueError(f"{self.label} TLE 이력 파일을 읽을 수 없습니다. {self.path.name}") from exc
        if not pairs:
            raise ValueError(f"{self.label} TLE 이력에 기록이 없습니다.")
        expected = to_alpha5(self.norad_cat_id) if self.norad_cat_id is not None else pairs[0][0][2:7]
        for index, (line1, line2) in enumerate(pairs):
            if line1[2:7] != expected or line2[2:7] != expected:
                raise ValueError(f"{self.label} TLE 이력의 #{index} 위성 식별자가 {expected}와 다릅니다.")
        return pairs

    def web_options(self):
        pairs = self.read_pairs()
        records = [{"index": i, "epoch_utc": _utc_text(_element_epoch(pair)), "satellite_id": pair[0][2:7].strip()}
                   for i, pair in enumerate(pairs)]
        earliest = None
        if self.path.with_suffix(".json").is_file():
            availability = _availability(self.path, pairs, None)
            earliest = _utc_text(min(when for when, _ in availability))
        return {"id": self.id, "label": self.label, "norad_cat_id": self.norad_cat_id,
                "first_available_utc": earliest, "records": records}


def current_history_paths(live_dir):
    pointer = Path(live_dir) / "current.json"
    if not pointer.is_file():
        return {}
    paths = {}
    for key, name in read_catalog_document(pointer)["paths"].items():
        relative = Path(name)
        target = (pointer.parent / relative).resolve()
        if relative.is_absolute() or not target.is_relative_to(pointer.parent.resolve()) or target.suffix != ".tle":
            raise ValueError(f"{key}의 동기화된 TLE 이력 경로가 잘못되었습니다.")
        # A deleted synced copy falls back to the registered file; the next sync publishes a new copy.
        if target.is_file() and target.with_suffix(".json").is_file():
            paths[key] = target
    return paths


def load_tle_histories(*, catalog_path=None, live_dir=None):
    catalog = read_catalog_document(catalog_path or TLE_CATALOG_PATH)
    if not isinstance(catalog, dict) or not isinstance(catalog.get("histories"), list):
        raise ValueError("TLE 목록 설정에 histories 배열이 필요합니다.")
    histories = {}
    current = current_history_paths(TLE_LIVE_DIR if live_dir is None else live_dir)
    for item in catalog["histories"]:
        if not isinstance(item, dict):
            raise ValueError("TLE 이력 항목은 JSON 객체여야 합니다.")
        key = catalog_name(item.get("id"), "TLE 이력 식별자를 입력하세요.")
        if key in histories:
            raise ValueError(f"TLE 이력 식별자가 중복됩니다. {key}")
        label = catalog_name(item.get("label"), "TLE 이력 이름을 입력하세요.")
        path = catalog_name(item.get("path"), "TLE 이력 파일 경로를 입력하세요.")
        norad = item.get("norad_cat_id")
        if norad is not None and (type(norad) is not int or not 0 < norad <= 339999):
            raise ValueError(f"{key}의 NORAD 번호를 확인하세요.")
        histories[key] = TLEHistory(key, label, current.get(key, (PROJECT_ROOT / path).resolve()), norad)
    default = catalog.get("default_history_id")
    if not isinstance(default, str) or default not in histories:
        raise ValueError("등록된 이력 중 하나를 default_history_id로 지정하세요.")
    return default, histories


@contextmanager
def pinned_histories(histories):
    """Resolve these histories by id instead of this PC's catalog, e.g. the copy sent with a remote job."""
    token = _PINNED.set(dict(histories))
    try:
        yield
    finally:
        _PINNED.reset(token)


def get_tle_history(history_id):
    pinned = _PINNED.get()
    if pinned is not None:
        if not isinstance(history_id, str) or history_id not in pinned:
            raise ValueError(f"작업과 함께 받은 TLE 이력이 아닙니다. {history_id}")
        return pinned[history_id]
    _, histories = load_tle_histories()
    if not isinstance(history_id, str) or history_id not in histories:
        raise ValueError(f"등록된 TLE 이력을 선택하세요. {history_id}")
    return histories[history_id]
