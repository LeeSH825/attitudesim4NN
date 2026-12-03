"""원본 데이터는 참조하고, 시나리오 분할과 창 목록은 독립 버전으로 보관한다."""

from datetime import datetime, timezone
import json
import re
from uuid import NAMESPACE_URL, uuid5

if "." in __package__:
    from ..configs.paths import StorageLayout, storage_layout
else:
    from configs.paths import StorageLayout, storage_layout

from .metadata import write_json


SCHEMA = "scenario-collection-v1"
_ID = re.compile(r"[0-9a-f]{32}")


def _folder(base, *parts):
    layout = base if isinstance(base, StorageLayout) else storage_layout(base)
    path = layout.collections.joinpath(*parts)
    if path.resolve() != path:
        raise ValueError("데이터셋 묶음 저장 경로를 확인하세요.")
    return path


def read_version(base, version_id):
    if not isinstance(version_id, str) or not _ID.fullmatch(version_id):
        raise FileNotFoundError("데이터셋 묶음 버전을 찾을 수 없습니다.")
    path = _folder(base, version_id, "manifest.json")
    with path.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if manifest.get("schema") != SCHEMA or manifest.get("id") != version_id:
        raise ValueError("데이터셋 묶음 기록이 올바르지 않습니다.")
    return manifest


def list_versions(base):
    folder = _folder(base)
    if not folder.is_dir():
        return []
    items = []
    for path in folder.iterdir():
        if _ID.fullmatch(path.name) and (path / "manifest.json").is_file():
            manifest = read_version(base, path.name)
            items.append({key: manifest[key] for key in ("id", "name", "version", "created_at", "counts")})
    return sorted(items, key=lambda item: item["created_at"], reverse=True)


def publish_version(base, preview, *, source_batch_id=None):
    folder = _folder(base)
    folder.mkdir(exist_ok=True, parents=True)
    version = 1
    while True:
        key = json.dumps([SCHEMA, preview["name"], version], ensure_ascii=True)
        version_id = uuid5(NAMESPACE_URL, key).hex
        directory = _folder(base, version_id)
        try:
            # 다른 서버 프로세스와 동시에 확정해도 같은 버전은 한 번만 예약한다.
            directory.mkdir()
            break
        except FileExistsError:
            if source_batch_id and (directory / "manifest.json").is_file():
                existing = read_version(base, version_id)
                if existing.get("source_batch_id") == source_batch_id:
                    return existing
            version += 1
    manifest = {**preview, "schema": SCHEMA, "id": version_id, "version": version,
                "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")}
    if source_batch_id is not None:
        manifest["source_batch_id"] = source_batch_id
    try:
        write_json(directory / "manifest.json", manifest)
    except Exception:
        # 이번 발행이 예약한 빈 디렉터리만 되돌린다.
        directory.rmdir()
        raise
    return manifest
