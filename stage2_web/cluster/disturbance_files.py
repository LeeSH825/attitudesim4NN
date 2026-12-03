"""교란 데이터셋이 기록한 자산 경로와 기대 해시를 발행·수신 양쪽에서 읽는다."""
from .artifacts import is_digest


class InvalidDisturbanceRecord(ValueError):
    pass


def _entry(entry, field, name):
    if not isinstance(entry, dict) or entry.get(field) != name or not is_digest(entry.get("sha256")):
        raise InvalidDisturbanceRecord(name)
    return name, entry["sha256"]


def summary_entry(doc):
    return _entry(doc["disturbances"], "file", "disturbances.json")


def window_entries(record):
    from srcs.datasets.windows import profile_filename

    info = record.get("disturbance")
    if not isinstance(info, dict) or not isinstance(info.get("files"), dict):
        raise InvalidDisturbanceRecord("disturbance.files")
    for profile, entry in info["files"].items():
        if profile not in record["profiles"]:
            raise InvalidDisturbanceRecord("disturbance.files")
        name = f"windows/{record['id']:04d}/disturbance_{profile_filename(profile)}"
        yield _entry(entry, "path", name)
