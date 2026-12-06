"""Recoverable storage migration, run while the server owns its runtime lock."""
from contextlib import closing, suppress
import errno
import hashlib
import os
from pathlib import Path
import re
import shutil
import sqlite3
import stat
import time
import uuid

from srcs.configs.catalog_io import _publish_catalog, read_catalog_document
from srcs.configs.paths import storage_layout

from .storage import (KINDS, LABELS, StorageStartupError, _nesting, _normalize, _values, _write, managed, measure,
                      nearest, plain)

CACHE_KINDS = {"training": "training_result", "generation": "dataset"}
SIDECARS = ("-wal", "-shm", "-journal")


def space_required(size):
    return size + max(1 << 30, (size + 49) // 50)


def _kinds(runtime):
    db = runtime / "cluster" / "agent.sqlite3"
    if not db.is_file():
        return {}
    suffix = "?mode=ro"
    if not any(Path(str(db) + ext).exists() for ext in ("-wal", "-journal")):
        suffix += "&immutable=1"
    with closing(sqlite3.connect(db.as_uri() + suffix, uri=True)) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        kinds = {}
        for table in ("transfer_assets", "cache_entries"):
            if table in tables:
                kinds.update(conn.execute(f"SELECT asset_id,kind FROM {table} WHERE kind IS NOT NULL"))
        return kinds


def _cache_entries(before, after):
    origins = {k: before.cache(v) for k, v in CACHE_KINDS.items()}
    targets = {k: after.cache(v) for k, v in CACHE_KINDS.items()}
    types = None
    for root in set(origins.values()):
        owners = [k for k, p in origins.items() if p == root]
        destinations = {targets[k] for k in owners}
        if destinations == {root} or not os.path.lexists(root):
            continue
        plain(root)
        if len(destinations) == 1 and (len(owners) == 2 or len(set(targets.values())) == 2):
            yield owners[-1], root, destinations.pop(), "cache"
            continue
        if types is None:
            types = _kinds(before.runtime)
        for folder in root.iterdir():
            plain(folder)
            # Keep each object together with its signatures and cached manifest.
            for entry in (folder.iterdir() if folder.is_dir() else (folder,)):
                key = entry.name[:64]
                owner = owners[0]
                if len(owners) > 1:
                    kind = types.get(key)
                    sidecar = root / "manifests" / (key + ".json")
                    if not kind and re.fullmatch("[0-9a-f]{64}", key) and sidecar.is_file():
                        plain(sidecar)
                        try:
                            document = read_catalog_document(sidecar)
                            kind = document.get("kind") if isinstance(document, dict) else None
                        except (ValueError, UnicodeError):
                            # Unregistered quarantined assets can have broken sidecars.
                            kind = None
                    owner = "training" if kind == "training_result" else "generation"
                if targets[owner] != root:
                    yield owner, entry, targets[owner] / entry.relative_to(root), "cache"


def _cache_dirs(before, after, items):
    """Preserve the containers, including empty ones, when splitting or merging caches."""
    whole = {(Path(row["src"]), Path(row["dst"])) for row in items if row["role"] == "cache"}
    directories = {}
    for kind in CACHE_KINDS.values():
        old, new = before.cache(kind), after.cache(kind)
        if old == new or (old, new) in whole or not old.exists():
            continue
        for src in (old, *old.iterdir()):
            plain(src)
            if src.is_dir():
                st = src.stat()
                directories[str(new / src.relative_to(old))] = [st.st_atime_ns, st.st_mtime_ns]
    return directories


def make_items(before, after):
    rows = []
    for kind, source_group in managed(before).items():
        for src, dst in zip(source_group, managed(after)[kind]):
            if src == dst or not os.path.lexists(src):
                continue
            role = "database" if src == before.experiments else "files"
            rows.append((kind, src, dst, role))
            if role == "database":
                for ext in SIDECARS:
                    if os.path.lexists(str(src) + ext):
                        rows.append((kind, Path(str(src) + ext), Path(str(dst) + ext), "sidecar"))
    rows.extend(_cache_entries(before, after))
    return [dict(kind=k, src=str(s), dst=str(d), role=role, method="rename")
            for k, s, d, role in rows]


def _rename(source, target):
    for delay in (.1, .2, .4, .8, 1.6, 3.2, 4, None):
        if os.path.lexists(target):
            raise FileExistsError("새 저장 위치에 같은 이름의 자료가 이미 있습니다.")
        try:
            source.rename(target)
            return
        except OSError as exc:
            if getattr(exc, "winerror", 0) not in (5, 32, 33) or delay is None:
                raise
            time.sleep(delay)


def _remove(path):
    plain(path)
    for delay in (.1, .2, .4, .8, 1.6, 3.2, 4, None):
        try:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
            return
        except OSError as exc:
            if getattr(exc, "winerror", 0) not in (5, 32, 33) or delay is None:
                raise
            time.sleep(delay)


def _checkpoint(journal_path, journal, phase=None):
    if phase:
        journal["phase"] = phase
    stages = {}
    for kind in KINDS:
        if journal["before"][kind] != journal["after"][kind]:
            current = journal["phase"]
            if current == "verified" and any(row["kind"] == kind and row["method"] == "copy" and not row.get("ready")
                                             for row in journal["items"]):
                current = "copying"
            stages[kind] = current
    journal["stages"] = stages
    _publish_catalog(journal_path, journal)


def _staging(item, journal, index):
    return Path(item["dst"]).parent / (".orbit-move-" + journal["id"]) / str(index)


def _retired(item, journal, index):
    src = Path(item["src"])
    return src.with_name(".orbit-moved-" + journal["id"] + "-" + str(index))


def _allowed(item, before, after):
    src, dst = Path(item["src"]), Path(item["dst"])
    kind = item["kind"]
    if kind not in KINDS or src == dst or item["method"] not in ("copy", "rename"):
        return False
    for old, new in zip(managed(before)[kind], managed(after)[kind]):
        if (src, dst) == (old, new):
            return item["role"] == ("database" if old == before.experiments else "files")
        if old == before.experiments and item["role"] == "sidecar":
            if any((str(src), str(dst)) == (str(old) + ext, str(new) + ext) for ext in SIDECARS):
                return True
    if kind not in CACHE_KINDS or item["role"] != "cache":
        return False
    old, new = before.cache(CACHE_KINDS[kind]), after.cache(CACHE_KINDS[kind])
    if old == new or not src.is_relative_to(old):
        return False
    rel = src.relative_to(old)
    return ".." not in rel.parts and len(rel.parts) <= 2 and dst == new / rel


def _validate_journal(settings, journal):
    if (not isinstance(journal, dict) or not isinstance(journal.get("id"), str)
            or not re.fullmatch("[0-9a-f]{32}", journal["id"])
            or journal.get("phase") not in ("copying", "verified", "switched", "cleaned", "rollback")
            or not isinstance(journal.get("items"), list) or not isinstance(journal.get("dirs"), dict)
            or not isinstance(journal.get("created"), list)
            or not all(isinstance(p, str) for p in journal["created"])
            or (journal["phase"] == "rollback" and not isinstance(journal.get("error"), str))):
        raise ValueError("저장 위치 이동 기록을 확인하세요.")
    layouts = []
    for side in ("before", "after"):
        values = _normalize(settings.runtime, settings.state, _values(journal[side], complete=True))
        layouts.append(storage_layout(settings.runtime, values, settings.state))
    if settings.doc["active"] not in (journal["before"], journal["after"]):
        raise ValueError("저장 위치 이동 기록과 현재 설정이 일치하지 않습니다.")
    _nesting(layouts[1], layouts[0])
    roots = {layouts[1].cache(k) for k in CACHE_KINDS.values() if layouts[0].cache(k) != layouts[1].cache(k)}
    for name, times in journal["dirs"].items():
        if not isinstance(times, list) or len(times) != 2 or any(type(t) is not int for t in times):
            raise ValueError("저장 위치 이동 기록의 시간이 올바르지 않습니다.")
        dest = Path(name)
        if ".." in dest.parts or not (dest in roots or dest.parent in roots):
            raise ValueError("저장 위치 이동 기록의 경로가 올바르지 않습니다.")
        plain(dest)
    for row in journal["items"]:
        if (not isinstance(row, dict) or type(row.get("size")) is not int or row["size"] < 0
                or any(type(row.get(flag, False)) is not bool
                       for flag in ("different_device", "ready", "publishing", "published"))
                or not _allowed(row, *layouts)):
            raise ValueError("저장 위치 이동 기록의 경로가 올바르지 않습니다.")
        plain(Path(row["src"]))
        plain(Path(row["dst"]))


def _copy_file(src, dst, progress):
    source_hash = hashlib.sha256()
    with src.open("rb") as reader, dst.open("xb") as writer:
        while block := reader.read(1 << 20):
            source_hash.update(block)
            writer.write(block)
            progress(len(block))
        writer.flush()
        os.fsync(writer.fileno())
    with dst.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").digest() != source_hash.digest():
            raise ValueError("복사한 파일의 내용 검증에 실패했습니다.")
    shutil.copystat(src, dst, follow_symlinks=False)


def _copy_tree(src, dst, progress):
    plain(src)
    mode = src.stat().st_mode
    if stat.S_ISDIR(mode):
        dst.mkdir()
        for child in src.iterdir():
            _copy_tree(child, dst / child.name, progress)
        shutil.copystat(src, dst, follow_symlinks=False)
    elif stat.S_ISREG(mode):
        _copy_file(src, dst, progress)
    else:
        raise ValueError("일반 파일과 폴더만 옮길 수 있습니다.")


def _backup(src, dst):
    plain(src)
    with closing(sqlite3.connect(src.as_uri() + "?mode=ro", uri=True)) as source:
        with closing(sqlite3.connect(dst)) as copy:
            source.backup(copy)
            if copy.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                raise ValueError("필터 분석 자료의 무결성 검증에 실패했습니다.")
            copy.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    with dst.open("rb+") as f:
        os.fsync(f.fileno())
    shutil.copystat(src, dst)


def _size(size):
    if size >= 1 << 30:
        return f"{size / (1 << 30):,.1f} GiB"
    if size >= 1 << 20:
        return f"{size / (1 << 20):,.1f} MiB"
    return f"{size:,}바이트"


def _progress(done, total, eta):
    remaining = f"{eta / 60:.1f}분" if eta >= 60 else f"{eta:.0f}초"
    return f"{_size(done)}/{_size(total)}, 예상 남은 시간 {remaining}"


def _prepare_copy(path, j, index):
    item = j["items"][index]
    stage = _staging(item, j, index)
    plain(stage)
    _discard_stage(item, stage)
    stage.parent.mkdir(parents=True, exist_ok=True)
    src = Path(item["src"])
    total = measure([src], strict=True)["bytes"]
    if shutil.disk_usage(stage.parent).free < space_required(total):
        raise ValueError("새 저장 위치의 남은 공간이 부족합니다.")
    start = time.monotonic()
    last = done = 0

    def progress(n, *, final=False):
        nonlocal last, done
        done += n
        now = time.monotonic()
        if final or now - last > 5:
            eta = (total - done) * (now - start) / done if done else 0
            print(f"{LABELS[item['kind']]} 이동 중 {_progress(done, total, eta)}",
                  flush=True)
            last = now

    if item["role"] == "database":
        _backup(src, stage)
        progress(total, final=True)
    else:
        _copy_tree(src, stage, progress)
        progress(0, final=True)
    item["ready"] = True
    _checkpoint(path, j)


def _companion_of_copy(item, j):
    return item["role"] == "sidecar" and any(row["role"] == "database" and row["method"] == "copy"
                                            for row in j["items"])


def _place(path, j, i):
    row = j["items"][i]
    src, dst = Path(row["src"]), Path(row["dst"])
    origin = src if row["method"] == "rename" else _staging(row, j, i)
    if os.path.lexists(dst):
        if not row.get("publishing") or origin.exists():
            raise ValueError("새 저장 위치에 같은 이름의 자료가 이미 있습니다.")
    else:
        plain(dst.parent)
        parent = dst.parent
        while not parent.exists():
            j["created"].append(str(parent))
            parent = parent.parent
        row["publishing"] = True
        _checkpoint(path, j)
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            _rename(origin, dst)
        except OSError as exc:
            if row["method"] != "rename" or (exc.errno != errno.EXDEV and getattr(exc, "winerror", 0) != 17):
                raise
            # No source was changed by an EXDEV failure.
            row["method"] = "copy"
            row.pop("publishing")
            _checkpoint(path, j)
            return
    row["published"] = True
    _checkpoint(path, j)


def _restore_renames(path, j):
    for row in reversed(j["items"]):
        if row["method"] != "rename" or not row.get("publishing"):
            continue
        src, dst = Path(row["src"]), Path(row["dst"])
        if not src.exists() and dst.exists():
            _rename(dst, src)
        row.pop("publishing", None)
        row.pop("published", None)
        _checkpoint(path, j)


def _prepare_all(path, j):
    # If the OS reports different volumes despite matching st_dev, restore any
    # earlier quick moves. Every original is then available throughout copying.
    _restore_renames(path, j)
    volumes = {}
    for row in j["items"]:
        if row["method"] == "copy":
            location = nearest(Path(row["dst"]).parent)
            device = location.stat().st_dev
            total, outstanding, _ = volumes.get(device, (0, 0, location))
            size = row["size"]
            volumes[device] = total + size, outstanding + (0 if row.get("ready") else size), location
    for total, outstanding, location in volumes.values():
        if shutil.disk_usage(location).free < space_required(total) - total + outstanding:
            raise ValueError("새 저장 위치의 남은 공간이 부족합니다.")
    for i, row in enumerate(j["items"]):
        if row["method"] == "copy" and not row.get("ready"):
            _prepare_copy(path, j, i)
    _checkpoint(path, j, "verified")


def _switch(path, j):
    if j["phase"] == "copying":
        # Probe predicted cross-volume moves first. Only an actual rename error
        # chooses the copy path. Same-volume entries normally move just once.
        for i, row in enumerate(j["items"]):
            if row.get("different_device") and row["method"] == "rename" and not row.get("published"):
                if not _companion_of_copy(row, j):
                    _place(path, j, i)
        _prepare_all(path, j)
    while True:
        for i, row in enumerate(j["items"]):
            if row["method"] == "rename" and not row.get("published") and not _companion_of_copy(row, j):
                _place(path, j, i)
        if all(row["method"] != "copy" or row.get("ready") for row in j["items"]):
            break
        _checkpoint(path, j, "copying")
        _prepare_all(path, j)
    for name in sorted(j["dirs"], key=lambda n: len(Path(n).parts)):
        dest = Path(name)
        plain(dest)
        if not dest.exists():
            if name not in j["created"]:
                j["created"].append(name)
                _checkpoint(path, j)
            dest.mkdir()
        if not dest.is_dir():
            raise ValueError("새 저장 위치에 같은 이름의 자료가 이미 있습니다.")
    # All copied trees have passed their read-back verification. Publication
    # only renames within the destination volume.
    for i, row in enumerate(j["items"]):
        if row["method"] == "copy" and not row.get("published"):
            _place(path, j, i)
        if not _companion_of_copy(row, j):
            size = row["size"]
            print(f"{LABELS[row['kind']]} 이동 완료 {_progress(size, size, 0)}", flush=True)

    for name, times in reversed(j["dirs"].items()):
        if name in j["created"]:
            os.utime(name, ns=tuple(times))


def _discard_stage(row, stage):
    if row["role"] == "database":
        for ext in SIDECARS:
            _remove(Path(str(stage) + ext))
    _remove(stage)


def _remove_staging(j, remaining=None):
    for i, row in enumerate(j["items"]):
        if row["method"] != "copy":
            continue
        stage = _staging(row, j, i)
        try:
            _discard_stage(row, stage)
        except (ValueError, OSError):
            if remaining is None:
                raise
            remaining.append(str(stage))
        # Multiple entries may share this directory.
        with suppress(OSError):
            stage.parent.rmdir()


def _rollback(j):
    for i, row in reversed(list(enumerate(j["items"]))):
        if not row.get("publishing"):
            continue
        src, dst = Path(row["src"]), Path(row["dst"])
        if row["method"] == "rename" and not src.exists() and dst.exists():
            _rename(dst, src)
        elif row["method"] == "copy" and (row.get("published") or
                row.get("ready") and not _staging(row, j, i).exists()) and dst.exists():
            _remove(dst)
    _remove_staging(j)
    # Only prune newly created cache containers directly above recorded targets.
    allowed = {p for row in j["items"] for p in Path(row["dst"]).parents}
    allowed.update(map(Path, j["dirs"]))
    for parent in sorted(map(Path, j["created"]), key=lambda p: len(p.parts), reverse=True):
        if parent in allowed:
            with suppress(OSError):
                parent.rmdir()


def _invalidate(settings, journal):
    path = settings.runtime / "cluster" / "agent.sqlite3"
    if not path.is_file():
        return
    prefixes = set()
    for kind in ("generation", "training"):
        if journal["before"][kind] == journal["after"][kind]:
            continue
        for values in (journal["before"], journal["after"]):
            layout = storage_layout(settings.runtime, values, settings.state)
            for child in managed(layout)[kind]:
                for label, root in layout.named_roots():
                    if child.is_relative_to(root):
                        prefixes.add(label + "/" + child.relative_to(root).as_posix())
    if prefixes:
        with closing(sqlite3.connect(path)) as conn, conn:
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "inventory_models" in tables and journal["before"]["training"] != journal["after"]["training"]:
                conn.execute("DELETE FROM inventory_models")
            if "inventory_hashes" in tables:
                conn.executemany("DELETE FROM inventory_hashes WHERE path=? OR substr(path,1,length(?)+1)=? || '/'",
                                 [(p, p, p) for p in prefixes])


def _finish(settings, path, j):
    try:
        _invalidate(settings, j)
    except sqlite3.Error:
        raise StorageStartupError(f"이동한 자료의 노드 목록을 갱신할 수 없습니다: {settings.runtime / 'cluster' / 'agent.sqlite3'}") from None
    remaining = []
    for i, row in enumerate(j["items"]):
        if row["method"] != "copy" and not _companion_of_copy(row, j):
            continue
        src = Path(row["src"])
        retired = _retired(row, j, i)
        try:
            if src.exists():
                _rename(src, retired)
            _remove(retired)
        except (OSError, ValueError):
            remaining.append(str(retired if retired.exists() else src))
    _remove_staging(j, remaining)
    # A split or merge leaves only empty cache containers at a retired root.
    old, new = (storage_layout(settings.runtime, j[k], settings.state) for k in ("before", "after"))
    new_roots = {new.cache(k) for k in CACHE_KINDS.values()}
    for root in {old.cache(k) for k in CACHE_KINDS.values()} - new_roots:
        if root.is_dir():
            with suppress(OSError):
                for folder in root.iterdir():
                    with suppress(OSError):
                        folder.rmdir()
            with suppress(OSError):
                root.rmdir()
            if root.exists() and not any(Path(s).is_relative_to(root) for s in remaining):
                remaining.append(str(root))
    doc = dict(settings.doc, active=j["after"], result=dict(status="success", message="자료를 옮겼습니다.",
                                                           remaining=remaining))
    doc.pop("pending", None)
    _write(settings.state, doc)
    _checkpoint(path, j, "cleaned")
    path.unlink()
    return doc


def _failure(settings, message):
    doc = dict(settings.doc, result=dict(status="failed", message=message, remaining=[]))
    doc.pop("pending", None)
    _write(settings.state, doc)
    return doc


def migrate(settings):
    from .cluster.storage_activity import disk_busy

    path = settings.runtime / "storage-move.json"
    pending = settings.doc.get("pending")
    try:
        j = read_catalog_document(path)
    except FileNotFoundError:
        if os.path.lexists(path):
            raise StorageStartupError(f"저장 위치 이동 기록을 읽을 수 없습니다: {path}") from None
        if not pending:
            return settings.doc
        settings.runtime.mkdir(parents=True, exist_ok=True)
        j = None
    except (ValueError, OSError, RecursionError):
        raise StorageStartupError(f"저장 위치 이동 기록을 읽을 수 없습니다: {path}") from None
    else:
        try:
            _validate_journal(settings, j)
        except (ValueError, OSError, KeyError, TypeError):
            raise StorageStartupError(f"저장 위치 이동 기록의 내용이 올바르지 않습니다: {path}") from None
        if settings.doc["active"] == j["after"] or j["phase"] in ("switched", "cleaned"):
            return _finish(settings, path, j)
        if j["phase"] == "rollback":
            _rollback(j)
            doc = _failure(settings, j["error"])
            path.unlink()
            return doc
    if j is None:
        try:
            from .cluster.ownership import storage_workers
            from .batch_delete import deletion_on_disk
            busy = disk_busy(settings.runtime) + storage_workers(settings.layout)
            if deletion_on_disk(settings.layout):
                busy.append("일괄 생성 데이터 삭제")
            if busy:
                doc = dict(settings.doc, result=dict(status="deferred", message="남은 작업이 있어 옮기기를 미뤘습니다.",
                                                     busy=busy, remaining=[]))
                _write(settings.state, doc)
                return doc
            values, target = settings._target(pending)
            for value in values.values():
                if value and not Path(value).is_dir():
                    raise ValueError("옮길 저장 위치를 찾을 수 없습니다.")
            items = make_items(settings.layout, target)
            directories = _cache_dirs(settings.layout, target, items)
            sizes = {}
            for row in items:
                src, dst = Path(row["src"]), Path(row["dst"])
                plain(src)
                plain(dst)
                if os.path.lexists(dst):
                    raise ValueError("새 저장 위치에 같은 이름의 자료가 이미 있습니다.")
                size = row["size"] = measure([src], strict=True)["bytes"]
                where = nearest(dst.parent)
                device = where.stat().st_dev
                row["different_device"] = src.stat().st_dev != device
                if row["different_device"]:
                    sizes[device] = (where, sizes.get(device, (None, 0))[1] + size)
            for where, size in sizes.values():
                if shutil.disk_usage(where).free < space_required(size):
                    raise ValueError("새 저장 위치의 남은 공간이 부족합니다.")
        except (OSError, ValueError, sqlite3.Error) as exc:
            return _failure(settings, str(exc) if isinstance(exc, ValueError) else "이동할 자료를 확인할 수 없습니다.")
        j = dict(id=uuid.uuid4().hex, before=settings.doc["active"], after=values,
                 items=items, dirs=directories, created=[], phase="copying")
        _checkpoint(path, j)
    try:
        _switch(path, j)
    except (OSError, ValueError, sqlite3.Error) as exc:
        j["error"] = str(exc) if isinstance(exc, ValueError) else "자료를 옮길 수 없습니다. 접근 권한과 사용 여부를 확인하세요."
        _checkpoint(path, j, "rollback")
        _rollback(j)
        doc = _failure(settings, j["error"])
        path.unlink()
        return doc
    # Publish active first; a crash before marking switched is resolved by the
    # active document, so a committed copy is never rolled back.
    doc = dict(settings.doc, active=j["after"])
    doc.pop("pending", None)
    _write(settings.state, doc)
    settings.doc = doc
    _checkpoint(path, j, "switched")
    return _finish(settings, path, j)
