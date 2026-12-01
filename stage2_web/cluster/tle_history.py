"""Send the TLE history a remote generation resolves with the job.

Each PC keeps its own synced TLE histories, so a node resolves a job from the copy the
coordinator used instead of its own catalog. The copy holds only what generation reads:
the TLE pairs and, for receipt-time updates, each record's first availability time.
"""
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time
from uuid import uuid4

from .errors import ClusterError


SOURCES = ("received_at_utc", "fetched_utc", "published_utc")
MAX_PAIRS = 5000
_LINE = re.compile(r"[ -~]{68,69}")
_STAMP = re.compile(r"[0-9T:.+\-Z ]{1,64}")


def uses_history(document):
    tle = document.get("tle")
    return (document.get("orbit_source") == "tle" and isinstance(tle, dict)
            and tle.get("selection") != "manual" and "history_id" in tle)


def payload(history, document):
    """The parts of a registered history that resolving this document reads."""
    pairs = history.read_pairs()
    records = None
    tle = document["tle"]
    if tle.get("selection") == "on_tle_arrival" and "received_at_utc" not in tle:
        sidecar = history.path.with_suffix(".json")
        if sidecar.is_file():
            records = []
            for record in json.loads(sidecar.read_text(encoding="utf-8-sig"))["records"]:
                # Generation uses the first present time of each record (received, fetched, published).
                for source in SOURCES:
                    if record.get(source):
                        records.append({"tle": list(record["tle"]), source: record[source]})
                        break
    return {"id": history.id, "label": history.label, "norad_cat_id": history.norad_cat_id,
            "pairs": [list(pair) for pair in pairs], "records": records}


def _pair(value):
    return (isinstance(value, list) and len(value) == 2
            and all(isinstance(line, str) and _LINE.fullmatch(line) for line in value))


def checked(data, document):
    """Validate a received copy against the job document before anything is written."""
    try:
        valid = (isinstance(data, dict) and set(data) == {"id", "label", "norad_cat_id", "pairs", "records"}
                 and data["id"] == document["tle"]["history_id"]
                 and isinstance(data["id"], str) and 0 < len(data["id"]) <= 128
                 and isinstance(data["label"], str) and 0 < len(data["label"]) <= 256
                 and (data["norad_cat_id"] is None
                      or type(data["norad_cat_id"]) is int and 0 < data["norad_cat_id"] <= 339999)
                 and isinstance(data["pairs"], list) and 0 < len(data["pairs"]) <= MAX_PAIRS
                 and all(_pair(pair) for pair in data["pairs"]))
        records = data["records"] if valid else None
        if valid and records is not None:
            valid = isinstance(records, list) and len(records) <= 4 * MAX_PAIRS and all(
                isinstance(r, dict) and len(r) == 2 and _pair(r.get("tle"))
                and sum(source in r for source in SOURCES) == 1
                and all(isinstance(r[s], str) and _STAMP.fullmatch(r[s]) for s in SOURCES if s in r)
                for r in records)
    except (KeyError, TypeError):
        valid = False
    if not valid:
        raise ClusterError("unsupported_spec")
    return data


def _files(data):
    files = {"history.tle": "".join(f"{a}\n{b}\n" for a, b in data["pairs"]).encode("ascii")}
    if data["records"] is not None:
        files["history.json"] = json.dumps({"records": data["records"]}, ensure_ascii=False,
                                           separators=(",", ":")).encode("utf-8")
    return files


def _intact(folder, files):
    try:
        return (sorted(p.name for p in folder.iterdir()) == sorted(files)
                and all((folder / name).read_bytes() == body for name, body in files.items()))
    except OSError:
        return False


def materialize(data, root):
    """Write the copy once under a content-addressed folder and return it as a registered history."""
    from srcs.scenario.tle_catalog import TLEHistory

    files = _files(data)
    digest = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    root = Path(root)
    final = root / digest
    if not _intact(final, files):
        root.mkdir(parents=True, exist_ok=True)
        staged = root / f".{digest}-{uuid4().hex}"
        staged.mkdir()
        try:
            for name, body in files.items():
                (staged / name).write_bytes(body)
            # Windows can briefly refuse a folder rename while a scanner holds a handle.
            for attempt in range(40):
                if _intact(final, files):
                    break
                try:
                    if final.exists():
                        shutil.rmtree(final)
                    os.replace(staged, final)
                    break
                except OSError:
                    if attempt == 39:
                        raise
                    time.sleep(0.25)
        finally:
            shutil.rmtree(staged, ignore_errors=True)
    return TLEHistory(data["id"], data["label"], final / "history.tle", data["norad_cat_id"])


def pinned(history):
    from srcs.scenario.tle_catalog import pinned_histories

    return nullcontext() if history is None else pinned_histories({history.id: history})


def folder(store):
    return Path(store.folder) / "cluster" / "tle-histories"
