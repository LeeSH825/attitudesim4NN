"""Local storage preferences, validation and disk usage for the running server."""
from contextlib import suppress
import os
from pathlib import Path
import shutil
import stat
import uuid
import threading
import time

from srcs.configs.catalog_io import _publish_catalog, read_catalog_document
from srcs.configs.paths import PROJECT_ROOT, RUNTIME_DIR, STATE_ROOT, storage_layout

KINDS = ("generation", "training", "analysis")
LABELS = dict(generation="생성 자료", training="학습 자료", analysis="필터 분석 자료")


class StorageStartupError(ValueError):
    pass


class StorageLocationMissing(StorageStartupError):
    pass


def _empty():
    return dict.fromkeys(KINDS)


def _values(obj, *, complete=False):
    if (not isinstance(obj, dict) or set(obj) - set(KINDS)
            or (complete and set(obj) != set(KINDS))
            or any(v is not None and (not isinstance(v, str) or not v.strip()) for v in obj.values())):
        raise ValueError("저장 위치 설정 형식을 확인하세요.")
    return dict(obj)


def _load(state):
    path = state / "settings" / "storage.json"
    try:
        doc = read_catalog_document(path)
    except FileNotFoundError:
        if os.path.lexists(path):
            raise StorageStartupError(f"저장 위치 설정 파일을 읽을 수 없습니다: {path}") from None
        return dict(format=1, active=_empty())
    except (OSError, ValueError, RecursionError):
        raise StorageStartupError(f"저장 위치 설정 파일을 읽을 수 없습니다: {path}") from None
    try:
        if not isinstance(doc, dict) or type(doc.get("format")) is not int or doc["format"] != 1:
            raise ValueError("지원하지 않는 저장 위치 설정 형식입니다.")
        _values(doc.get("active"), complete=True)
        if doc.get("pending") is not None:
            _values(doc["pending"])
    except ValueError as exc:
        raise StorageStartupError(f"{exc} 설정 파일: {path}") from None
    return doc


def _write(state, doc):
    path = state / "settings" / "storage.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    _publish_catalog(path, doc)


def nearest(path):
    while not path.exists() and path.parent != path:
        path = path.parent
    return path


def _windows_drive(path):
    if os.name != "nt":
        return
    import ctypes
    kernel = ctypes.windll.kernel32
    device = ctypes.create_unicode_buffer(32768)
    drive_type = kernel.GetDriveTypeW(str(path.anchor))
    if (drive_type in (0, 1, 4) or not kernel.QueryDosDeviceW(str(path.drive), device, len(device))
            or device.value.startswith("\\??\\")):
        raise ValueError("로컬 드라이브의 실제 경로를 입력하세요.")


def plain(path):
    # Inspect each component; a junction can point back inside the same tree.
    for part in (path, *path.parents):
        try:
            linked = part.is_symlink() or part.is_junction()
        except PermissionError:
            # Windows can grant traversal through a parent without attribute access.
            # The accessible object's final handle path still resolves all ancestors.
            if os.name != "nt":
                raise
            existing = nearest(path)
            if existing.resolve(strict=True) != existing:
                raise ValueError("연결된 폴더를 저장 위치로 사용할 수 없습니다.") from None
            continue
        if linked:
            raise ValueError("연결된 폴더를 저장 위치로 사용할 수 없습니다.")
    if os.path.normcase(str(path.resolve())) != os.path.normcase(str(path)):
        raise ValueError("저장 위치의 실제 전체 경로를 입력하세요.")


def _overlap(a, b):
    return a.is_relative_to(b) or b.is_relative_to(a)


def display_root(layout, kind):
    return getattr(layout, kind) or (layout.state if kind == "training" else layout.runtime)


def managed(layout):
    return dict(generation=(layout.jobs, layout.uploads, layout.batches, layout.collections, layout.flight),
                training=(layout.training_jobs, layout.runs),
                analysis=(layout.experiments, layout.experiments.parent / "internals"))


def _normalize(runtime, state, values):
    result = {}
    base = storage_layout(runtime, state=state)
    protected = [runtime / "cluster", *(state / n for n in ("cluster-keys", "settings", "config", "data"))]
    for name in ("ORBIT_STUDIO_CLUSTER_KEY_DIR", "ORBIT_STUDIO_CLUSTER_CACHE_DIR"):
        if os.environ.get(name):
            protected.append(Path(os.environ[name]).resolve())
    install = os.environ.get("ORBIT_STUDIO_INSTALL_ROOT")
    if install:
        root = Path(install).resolve()
        protected.extend((root / "versions", root / "envs"))
    else:
        protected.extend(PROJECT_ROOT / n for n in (".git", ".github", "checks", "config", "env_check",
                                                     "orbit_update", "scripts", "srcs", "stage2_web"))
    for kind, value in values.items():
        result[kind] = None
        if value is None:
            continue
        if value.startswith(("\\\\", "//")) or "\0" in value:
            raise ValueError("로컬 드라이브의 실제 경로를 입력하세요.")
        path = Path(value)
        if not path.is_absolute() or "." in value.replace("\\", "/").split("/") or ".." in path.parts:
            raise ValueError("저장 위치의 실제 전체 경로를 입력하세요.")
        _windows_drive(path)
        plain(path)
        path = path.resolve()
        if path == display_root(base, kind):
            continue
        if (any(_overlap(path, p) for p in protected)
                or install and path.is_relative_to(root) and any(
                    p.lower().startswith("preflight-") for p in path.relative_to(root).parts[:1])):
            raise ValueError("앱이나 노드 네트워크가 관리하는 위치와 겹칩니다.")
        ancestor = nearest(path)
        if not ancestor.is_dir():
            raise ValueError("저장 위치는 폴더여야 합니다.")
        if not path.exists() and not os.access(ancestor, os.W_OK):
            raise ValueError("선택한 폴더에 파일을 쓸 수 없습니다.")
        result[kind] = str(path)
    return result


def _nesting(layout, original):
    folders = [p for item in (original, layout) for group in managed(item).values() for p in group]
    folders.extend(item.cache(k) for item in (original, layout) for k in ("dataset", "training_result"))
    for kind in KINDS:
        path = getattr(layout, kind)
        if path is not None and any(path.is_relative_to(p) for p in folders):
            raise ValueError("다른 저장 위치의 관리 폴더 안에는 저장할 수 없습니다.")


def validate_active(state, runtime):
    state, runtime = Path(state), Path(runtime)
    return _active_layout(state, runtime, _load(state)["active"])


def _active_layout(state, runtime, values):
    active = {}
    config = state / "settings" / "storage.json"
    for kind, value in values.items():
        path = Path(value) if value else None
        try:
            # A disconnected local drive also fails the drive-type check.
            if (path and path.is_absolute() and not value.startswith(("//", "\\\\")) and "\0" not in value
                    and not path.exists()):
                raise StorageLocationMissing(
                    f"{LABELS[kind]} 저장 위치를 찾을 수 없습니다: {path}\n"
                    f"드라이브를 연결한 뒤 다시 시작하세요. 이 위치를 더 쓰지 않으려면 {config}에서 "
                    f"{kind} 값을 null로 바꾸세요. 그 위치의 자료는 앱에서 보이지 않게 됩니다.")
            active.update(_normalize(runtime, state, {kind: value}))
        except StorageLocationMissing:
            raise
        except (ValueError, OSError) as exc:
            raise StorageStartupError(f"{LABELS[kind]} 저장 위치를 확인하세요: {value}\n설정 파일: {config}") from exc
    layout = storage_layout(runtime, active, state)
    try:
        _nesting(layout, storage_layout(runtime, state=state))
    except ValueError as exc:
        raise StorageStartupError(f"{exc} 설정 파일: {config}") from None
    return layout


def _check_destinations(before, after):
    for kind, paths in managed(after).items():
        for old, new in zip(managed(before)[kind], paths):
            if new != old and os.path.lexists(new):
                raise ValueError("새 저장 위치에 같은 이름의 자료가 이미 있습니다.")
    if before.experiments != after.experiments and any(os.path.lexists(str(after.experiments) + s)
                                                       for s in ("-wal", "-shm", "-journal")):
        raise ValueError("새 저장 위치에 같은 이름의 자료가 이미 있습니다.")
    original = {before.cache(k) for k in ("dataset", "training_result")}
    for k in ("dataset", "training_result"):
        path = after.cache(k)
        if path not in original and os.path.lexists(path):
            raise ValueError("새 저장 위치에 같은 이름의 자료가 이미 있습니다.")


def _target_roots(before, after):
    roots = set()
    for kind in KINDS:
        path = getattr(after, kind)
        if path is not None:
            roots.add(path)
        elif getattr(before, kind) is not None:
            roots.add(display_root(after, kind))
            if kind == "training":
                roots.add(after.training_jobs.parent)
    return roots


def _writable(path):
    probe = path / (".orbit-write-" + uuid.uuid4().hex)
    temporary = getattr(os, "O_TEMPORARY", 0)
    try:
        fd = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL | temporary, 0o600)
        try:
            if not temporary:
                probe.unlink()
        finally:
            os.close(fd)
    except OSError:
        raise ValueError("선택한 폴더에 파일을 쓸 수 없습니다.") from None


def measure(paths, *, strict=False):
    files = size = 0
    folders = []

    def count(path, info):
        nonlocal files, size
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            if strict:
                raise ValueError("연결된 파일이나 폴더가 있어 옮길 수 없습니다.")
        elif stat.S_ISDIR(info.st_mode):
            folders.append(path)
        elif stat.S_ISREG(info.st_mode):
            files += 1
            size += info.st_size
        elif strict:
            raise ValueError("일반 파일과 폴더만 옮길 수 있습니다.")

    for path in paths:
        try:
            count(path, path.lstat())
        except FileNotFoundError:
            if strict:
                raise
    while folders:
        try:
            with os.scandir(folders.pop()) as entries:
                for entry in entries:
                    count(entry.path, entry.stat(follow_symlinks=False))
        except FileNotFoundError:
            if strict:
                raise
    return dict(files=files, bytes=size)


class StorageSettings:
    def __init__(self, runtime=RUNTIME_DIR, state=STATE_ROOT):
        self.runtime, self.state = Path(runtime).resolve(), Path(state).resolve()
        self.doc = _load(self.state)
        self.layout = self.active_layout()
        self.lock = threading.RLock()
        self._usage_lock = threading.Lock()
        self._usage = {}
        self._usage_time = 0
        self._thread = None
        self._closed = False

    def active_layout(self):
        return _active_layout(self.state, self.runtime, self.doc["active"])

    def _check_writable(self):
        for kind in KINDS:
            path = getattr(self.layout, kind)
            if path:
                try:
                    _writable(path)
                except ValueError:
                    raise StorageStartupError(f"{LABELS[kind]} 저장 위치에 쓸 수 없습니다: {path}\n"
                                              "폴더의 쓰기 권한을 확인한 뒤 다시 시작하세요.") from None

    def start(self):
        from .storage_move import migrate
        with self.lock:
            self._check_writable()
            previous = self.doc["active"]
            self.doc = migrate(self)
            if self.doc["active"] != previous:
                self.layout = self.active_layout()
                self._check_writable()
            return self.layout

    def _target(self, body, *, probe=True):
        if not _values(body):
            raise ValueError("바꿀 저장 위치를 선택하세요.")
        values = _normalize(self.runtime, self.state, {**self.doc["active"], **body})
        after = storage_layout(self.runtime, values, self.state)
        _nesting(after, self.layout)
        _check_destinations(self.layout, after)
        if probe:
            for path in _target_roots(self.layout, after):
                if path.exists():
                    _writable(path)
        return values, after

    def plan(self, body):
        from .storage_move import make_items, space_required
        with self.lock:
            _, target = self._target(body)
            items = []
            moves = make_items(self.layout, target)
            for kind in KINDS:
                source, dest = display_root(self.layout, kind), display_root(target, kind)
                if getattr(self.layout, kind) == getattr(target, kind):
                    continue
                entries = [m for m in moves if m["kind"] == kind]
                usage = measure([Path(m["src"]) for m in entries], strict=True)
                cross_bytes = 0
                same_drive = True
                for m in entries:
                    if os.stat(m["src"]).st_dev != nearest(Path(m["dst"]).parent).stat().st_dev:
                        same_drive = False
                        cross_bytes += measure([Path(m["src"])], strict=True)["bytes"]
                if not entries:
                    same_drive = nearest(source).stat().st_dev == nearest(dest).stat().st_dev
                items.append(dict(kind=kind, source=str(source), target=str(dest), **usage,
                                  same_drive=same_drive, required_bytes=0 if same_drive else space_required(cross_bytes),
                                  free_bytes=shutil.disk_usage(nearest(dest)).free, create=not dest.exists()))
            return {"items": items}

    def save(self, body):
        with self.lock:
            values, target = self._target(body, probe=False)
            created = []
            try:
                for target_root in _target_roots(self.layout, target):
                    missing = []
                    path = target_root
                    while not path.exists():
                        missing.append(path)
                        path = path.parent
                    for new in reversed(missing):
                        new.mkdir()
                        created.append(new)
                    _writable(target_root)
                doc = dict(self.doc)
                if values == self.doc["active"]:
                    doc.pop("pending", None)
                else:
                    doc["pending"] = values
                _write(self.state, doc)
                self.doc = doc
            except Exception as exc:
                for new in reversed(created):
                    with suppress(OSError):
                        new.rmdir()
                if isinstance(exc, OSError):
                    raise ValueError("저장 위치 설정을 쓸 수 없습니다. 폴더의 접근 권한을 확인하세요.") from None
                raise
        return self.status()

    def cancel(self):
        with self.lock:
            if "pending" in self.doc:
                doc = dict(self.doc)
                del doc["pending"]
                _write(self.state, doc)
                self.doc = doc
        return self.status()

    def _scan(self):
        try:
            locations = managed(self.layout)
            generation, training = self.layout.cache("dataset"), self.layout.cache("training_result")
            if generation == training:
                locations["shared"] = (generation,)
            else:
                locations["generation"] += (generation,)
                locations["training"] += (training,)
            locations["analysis"] += tuple(Path(str(self.layout.experiments) + ext) for ext in ("-wal", "-shm"))
            result = {k: measure(paths) for k, paths in locations.items()}
        except OSError:
            result = {}
        with self._usage_lock:
            self._usage, self._usage_time = result, time.monotonic()

    def status(self):
        with self._usage_lock:
            if (not self._closed and (not self._thread or not self._thread.is_alive())
                    and (not self._usage_time or time.monotonic() - self._usage_time > 30)):
                self._thread = threading.Thread(target=self._scan, name="storage-usage", daemon=True)
                self._thread.start()
            usage = self._usage.copy()
        locations = {}
        for kind in KINDS:
            path = display_root(self.layout, kind)
            try:
                available = shutil.disk_usage(nearest(path)).free
            except OSError:
                available = None
            locations[kind] = dict(path=str(path), default=getattr(self.layout, kind) is None,
                                   usage=usage.get(kind), free_bytes=available)
        shared = self.layout.cache("dataset") == self.layout.cache("training_result")
        return dict(locations=locations, shared_cache={"usage": usage.get("shared")} if shared else None, pending=self.doc.get("pending"), result=self.doc.get("result"))

    def close(self):
        with self._usage_lock:
            self._closed = True
            worker = self._thread
        if worker:
            worker.join()
