"""Read and atomically update the workbench's shared JSON catalogs."""

from contextlib import contextmanager
import errno
import json
from math import isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic, sleep
from unicodedata import normalize

from .paths import PROJECT_ROOT, STATE_ROOT


def catalog_name(value, error):
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ValueError(error)
    return normalize("NFC", value.strip())


def finite_number(value, field):
    if type(value) not in (int, float):
        raise ValueError(f"{field}에는 유한한 수를 입력하세요.")
    try:
        finite = isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{field}에는 유한한 수를 입력하세요.")
    return value


def vector3(value, field):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{field}에는 세 개의 수를 입력하세요.")
    return [finite_number(item, field) for item in value]


def _retry_sharing(operation, *args, **kwargs):
    # Windows may briefly deny a read or an atomic replace while another handle is open.
    for attempt in range(6):
        try:
            return operation(*args, **kwargs)
        except PermissionError:
            if os.name != "nt" or attempt == 5:
                raise
            sleep(0.02)


def read_catalog_document(path):
    return json.loads(_retry_sharing(Path(path).read_text, encoding="utf-8-sig"))


def writable_catalog(name):
    """Seed an editable catalog once, across concurrent processes and releases."""
    target = STATE_ROOT / "config" / name
    if STATE_ROOT == PROJECT_ROOT or target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with _writer_lock(target):
        if not target.exists():
            _publish_catalog(target, read_catalog_document(PROJECT_ROOT / "config" / name))
    return target


@contextmanager
def _writer_lock(path):
    # A stable sibling lock serializes writers even as the JSON file is replaced.
    with path.with_name("." + path.name + ".lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            # LK_LOCK retries only once per second. Writes are normally just a few ms.
            deadline = monotonic() + 10
            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK) or monotonic() >= deadline:
                        raise
                    sleep(0.02)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@contextmanager
def edit_catalog(path, load):
    """Lock, read the latest catalog, then persist only a successful change."""
    path = Path(path).resolve()
    with _writer_lock(path):
        catalog = load(path)
        yield catalog
        _publish_catalog(path, catalog)


def _publish_catalog(path, catalog):
    staged = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                prefix="." + path.name + ".", delete=False) as stream:
            staged = Path(stream.name)
            json.dump(catalog, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        _retry_sharing(staged.replace, path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
