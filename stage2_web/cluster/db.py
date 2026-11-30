"""클러스터 SQLite의 버전 검사와 요청 단위 트랜잭션."""
from contextlib import closing, contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
import sqlite3
from threading import Lock

_migration_lock = Lock()
_scoped = ContextVar("cluster_db_connection", default=None)


def read_only(path, *, backup=False, check_same_thread=True):
    """라이브 DB는 SQLite 잠금을 쓰고, 명시한 완결 백업만 WAL/SHM 생성 없이 읽는다."""
    path = Path(path).resolve()
    uri = path.as_uri() + "?mode=ro"
    # SQLite's mode=ro may create -shm and an empty -wal for a closed WAL-format
    # backup. Only use immutable for a checkpointed file with no journal to replay.
    if backup:
        if any(path.with_name(path.name + suffix).exists() for suffix in ("-wal", "-journal")):
            raise ValueError("원장 검증에는 SQLite backup으로 만든 완결 사본을 지정하세요.")
        uri += "&immutable=1"
    return sqlite3.connect(uri, uri=True, check_same_thread=check_same_thread)


def migrate(path, migrations):
    """이 DB에 남은 단계 전체를 한 번에 확정한다. 더 높은 버전은 읽기 전용으로 거부한다."""
    # own_storage excludes another process. SQLite's first WAL-mode switch
    # also needs serialization between initializing threads in this process.
    with _migration_lock:
        _migrate(Path(path), migrations)


def _migrate(path, migrations):
    target = len(migrations)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with closing(read_only(path)) as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
        if version > target:
            raise ValueError("현재 앱보다 높은 클러스터 DB 버전입니다.")
        if version == target:
            return
    with closing(sqlite3.connect(path, autocommit=True, timeout=10)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN IMMEDIATE")
        # An initializer may have completed while we waited for the writer.
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version > target:
            raise ValueError("현재 앱보다 높은 클러스터 DB 버전입니다.")
        for step in migrations[version:]:
            db.executescript(step)
        db.execute(f"PRAGMA user_version={target}")
        db.execute("COMMIT")


def _connection(path):
    db = sqlite3.connect(path, isolation_level=None, timeout=10)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA synchronous=FULL")
        return db
    except BaseException:
        db.close()
        raise


@contextmanager
def connection_scope(path):
    """Keep the WAL open across a sequence of independently durable file transactions."""
    with closing(_connection(path)) as connection:
        token = _scoped.set((path, connection))
        try:
            yield
        finally:
            _scoped.reset(token)


@contextmanager
def transaction(path, *, write=True):
    """BEGIN IMMEDIATE로 상태와 원장을 함께 확정한 뒤 반환한다."""
    scope = _scoped.get()
    reuse = scope and scope[0] == path and not scope[1].in_transaction
    with nullcontext(scope[1]) if reuse else closing(_connection(path)) as db:
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
