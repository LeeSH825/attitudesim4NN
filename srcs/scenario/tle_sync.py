"""Import daily Orbit history responses without changing existing TLE indices or saved runs."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4

from sgp4.alpha5 import to_alpha5
from sgp4.earth_gravity import wgs72
from sgp4.io import twoline2rv, verify_checksum

from .received_tle import _utc
from .tle import _element_epoch, _utc_text
from .tle_catalog import TLE_CATALOG_PATH, TLE_LIVE_DIR, current_history_paths, load_tle_histories

if "." in __package__:
    from ..configs.catalog_io import _publish_catalog, _writer_lock, read_catalog_document
else:
    from configs.catalog_io import _publish_catalog, _writer_lock, read_catalog_document


def _fetch(url):
    request = Request(url, headers={"Accept": "application/json", "User-Agent": "OrbitStudio/TLE"})
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def _stamp(value, field):
    return _utc_text(_utc(value, field))


def _record_key(record):
    # Providers can supply the same orbital solution independently. Keep their
    # dating/provenance, including a subsequently discovered earlier delivery.
    timestamps = tuple(_stamp(record[k], k) if record.get(k) else None
                       for k in ("received_at_utc", "fetched_utc", "published_utc"))
    if not any(timestamps):
        raise ValueError("TLE 기록에 수신·수집·공개 시각이 없습니다.")
    return tuple(record["tle"]), record.get("source_name"), str(record.get("gp_id") or ""), timestamps


def _validate_feed(doc, remote_id, norad):
    if (not isinstance(doc, dict) or str(doc.get("norad_cat_id")) != str(norad)
            or doc.get("satellite_id") != remote_id or not isinstance(doc.get("records"), list)
            or not doc["records"] or doc.get("count") != len(doc["records"])):
        raise ValueError(f"{remote_id} TLE 응답의 위성·기록 수를 확인하세요.")
    pairs = set()
    for i, record in enumerate(doc["records"]):
        try:
            if not isinstance(record, dict):
                raise ValueError("기록 형식 오류")
            lines = record.get("tle")
            if (not isinstance(lines, list) or len(lines) != 2 or
                    any(not isinstance(line, str) or len(line) != 69 or not line.isascii()
                        or not line.isprintable() or not line[-1].isdecimal() for line in lines)):
                raise ValueError("고정폭 69자의 두 줄과 체크섬이 필요합니다.")
            pair = tuple(lines)
            if pair not in pairs:
                if pair[0][2:7] != to_alpha5(norad) or pair[1][2:7] != pair[0][2:7]:
                    raise ValueError("TLE의 NORAD 번호가 응답과 다릅니다.")
                verify_checksum(*pair)
                sat = twoline2rv(*pair, wgs72)  # Checks fixed-column fields in both lines.
                if sat.error or not (sat.no_kozai > 0 and 0 <= sat.ecco < 1):
                    raise ValueError("SGP4 궤도 요소가 유효하지 않습니다.")
                pairs.add(pair)
            if _element_epoch(pair) != _utc(record.get("epoch_utc"), "epoch_utc"):
                raise ValueError("TLE 요소 기준 시각이 메타데이터와 다릅니다.")
            _record_key(record)
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
            raise ValueError(f"{remote_id} TLE 기록 #{i + 1}: {exc}") from exc
    if doc.get("unique_tle_count") != len(pairs):
        raise ValueError(f"{remote_id} TLE 응답의 고유 궤도 요소 수가 일치하지 않습니다.")


def _merge(history, incoming, source_url):
    pairs = history.read_pairs()
    previous = read_catalog_document(history.path.with_suffix(".json"))
    old_records = previous["records"]
    records = list(old_records)
    existing = {_record_key(record) for record in records}
    for record in incoming["records"]:
        key = _record_key(record)
        if key not in existing:
            records.append(record)
            existing.add(key)
    known = set(pairs)
    new_pairs = {tuple(r["tle"]) for r in incoming["records"]} - known
    pairs.extend(sorted(new_pairs, key=lambda p: (_element_epoch(p), p)))
    epochs = [_element_epoch(p) for p in set(pairs)]
    last_epoch = _utc_text(max(epochs))
    summary = {"rows": len(pairs), "unique_tles": len(epochs), "added_tles": len(new_pairs),
               "added_records": len(records) - len(old_records), "last_epoch_utc": last_epoch}
    # Keep the original sidecar's available dates, independent of today's
    # download. Receipt mode uses the earliest documented delivery per pair.
    document = {**previous, "sync_source_url": source_url,
                "sources": sorted(set(previous.get("sources", ())) | set(incoming.get("sources", ()))),
                "count": len(records), "unique_tle_count": len(epochs),
                "first_epoch_utc": _utc_text(min(epochs)), "last_epoch_utc": last_epoch, "records": records}
    return summary, pairs, document


def sync_histories(*, catalog_path=None, live_dir=None, fetch=None, api_url=None):
    """Fetch all configured histories and atomically publish any additions as a single version."""
    catalog_path = catalog_path or TLE_CATALOG_PATH
    live_dir = Path(live_dir or TLE_LIVE_DIR)
    catalog = read_catalog_document(catalog_path)
    if api_url is None:
        api_url = catalog.get("sync_api_url")
    if not isinstance(api_url, str) or not api_url.strip():
        raise ValueError("TLE 서버 주소를 설정하세요.")
    url = urlsplit(api_url)
    if url.scheme not in ("http", "https") or not url.netloc or url.query or url.fragment:
        raise ValueError("TLE 서버 주소를 확인하세요.")
    incoming = {}
    for item in catalog["histories"]:
        remote_id = item.get("source_satellite")
        if remote_id is None:
            continue
        norad = item.get("norad_cat_id")
        if not isinstance(remote_id, str) or not remote_id.strip() or type(norad) is not int:
            raise ValueError(f"{item['id']}의 source_satellite와 NORAD 번호가 필요합니다.")
        source_url = f"{api_url}?{urlencode({'satellite': remote_id})}"
        data = (fetch or _fetch)(source_url)
        _validate_feed(data, remote_id, norad)
        incoming[item["id"]] = (source_url, data)
    if not incoming:
        raise ValueError("동기화할 TLE 이력에 source_satellite를 지정하세요.")

    live_dir.mkdir(parents=True, exist_ok=True)
    pointer = live_dir / "current.json"
    summaries = {}
    with _writer_lock(pointer):
        # A concurrent download may have completed during the network reads.
        _, histories = load_tle_histories(catalog_path=catalog_path, live_dir=live_dir)
        paths = {key: path.relative_to(live_dir.resolve()).as_posix()
                 for key, path in current_history_paths(live_dir).items()}
        updates = {}
        for key, (source_url, data) in incoming.items():
            summary, pairs, document = _merge(histories[key], data, source_url)
            summaries[key] = summary
            if summary["added_records"] or summary["added_tles"]:
                updates[key] = (pairs, document)
        if updates:
            generation = "snapshot-" + uuid4().hex
            # Readers hold immutable paths. Publish the pointer only after
            # both files are durable. Creating the version under live_dir also
            # inherits that directory's ACL on Windows (mkdtemp is owner-only).
            staged = live_dir / generation
            staged.mkdir()
            try:
                for i, (key, (pairs, document)) in enumerate(updates.items()):
                    target = staged / f"{i}-{histories[key].norad_cat_id}.tle"
                    with target.open("w", encoding="ascii", newline="\n") as stream:
                        for line1, line2 in pairs:
                            stream.write(f"{line1}\n{line2}\n")
                        stream.flush()
                        os.fsync(stream.fileno())
                    _publish_catalog(target.with_suffix(".json"), document)
                    paths[key] = f"{generation}/{target.name}"
                _publish_catalog(pointer, {"updated_utc": _utc_text(datetime.now(timezone.utc)), "paths": paths})
            except Exception:
                for child in staged.iterdir():
                    child.unlink()
                staged.rmdir()
                raise
    return {"histories": summaries, "updated": bool(updates)}
