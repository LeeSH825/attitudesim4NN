"""Validate an installed release against isolated state and read-only identity keys."""
import argparse
from contextlib import closing, contextmanager, nullcontext
from http.client import HTTPConnection
from http.server import HTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import socket
import sqlite3
import ssl
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread

from cryptography import x509
from cryptography.hazmat.primitives import serialization

from . import db, ledger, pki
from .keys import check_private, read_secret


class PreflightError(ValueError):
    pass


@contextmanager
def verifying(label):
    try:
        yield
    except PreflightError:
        raise
    except Exception as exc:
        raise PreflightError(f"{label} ({type(exc).__name__})") from None


@contextmanager
def backup_source(source, scratch):
    wal = source.with_name(source.name + "-wal")
    if source.with_name(source.name + "-journal").exists():
        raise ValueError("SQLite 롤백 저널을 정상 종료 후 확인하세요.")
    if not wal.is_file():
        with closing(db.read_only(source,backup=True)) as con:
            yield con
        return
    if os.name != "nt":
        raise PreflightError("POSIX에서 라이브 WAL의 설치 사전 검사를 지원하지 않습니다. 정상 종료 후 다시 시도하세요.")
    # A mode=ro connection can still write read marks into the real -shm. Open
    # read-only links with a private WAL index on the same installation volume.
    # The store lock excludes application writers. Check both files in case an
    # independent SQLite writer ignored it. Only Connection.backup produces the copy.
    def identity(path):
        st = path.stat()
        return st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns

    signatures = (identity(source),identity(wal))
    with TemporaryDirectory(dir=scratch,prefix="sqlite-reader-") as folder:
        alias = Path(folder) / "source.sqlite3"
        os.link(source,alias)
        os.link(wal,alias.with_name(alias.name+"-wal"))
        with closing(db.read_only(alias)) as con:
            yield con
        if signatures != (identity(source),identity(wal)):
            raise ValueError("사전 검사 중 원본 데이터베이스가 변경되었습니다.")


def database_copy(source, dest, migrations):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if source.is_file():
        with backup_source(source, dest.parent) as src, closing(sqlite3.connect(dest)) as target:
            src.backup(target)
    db.migrate(dest, migrations)
    with closing(db.read_only(dest)) as con:
        if con.execute("PRAGMA user_version").fetchone()[0] != len(migrations):
            raise ValueError("클러스터 DB 마이그레이션 버전을 확인하세요.")
        if con.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("클러스터 DB 무결성을 확인하세요.")


def key_for(folder, name, pem):
    if not isinstance(name,str) or not re.fullmatch(r"(?:ca|server|node)-[a-f0-9]{32}\.pem",name):
        raise ValueError("신원 키 이름을 확인하세요.")
    path = folder / name
    key = serialization.load_pem_private_key(read_secret(path), password=None)
    if pem and pki.public_key_fingerprint(key.public_key()) != pki.public_key_fingerprint(pki.load_cert(pem).public_key()):
        raise ValueError("인증서와 개인 키가 일치하지 않습니다.")
    return path


def roundtrip(state, key, scratch):
    cert_file = scratch / "public-node.crt"
    cert_file.write_bytes(state["certificate"].encode("ascii"))
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    client = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    client.check_hostname = False  # Node URI SAN, checked in both directions below.
    for ctx in (server,client):
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.load_verify_locations(cadata=state["ca_certificate"])
        ctx.load_cert_chain(cert_file,key)

    def verify(sock):
        if not pki.matches_node(x509.load_der_x509_certificate(sock.getpeercert(binary_form=True)),state["node_id"]):
            raise ValueError("인증서 SAN의 노드 ID가 다릅니다.")

    with socket.socket() as listener:
        listener.settimeout(5)
        listener.bind(("127.0.0.1",0))
        listener.listen(1)
        errors = []

        def receive():
            try:
                with listener.accept()[0] as raw:
                    raw.settimeout(5)
                    with server.wrap_socket(raw,server_side=True) as tls:
                        verify(tls)
                        tls.sendall(b"1")
            except (OSError, ValueError) as exc:
                errors.append(type(exc).__name__)

        thread = Thread(target=receive)
        thread.start()
        try:
            with socket.create_connection(listener.getsockname(),timeout=5) as raw, client.wrap_socket(raw) as tls:
                verify(tls)
                if tls.recv(1) != b"1":
                    raise ValueError("노드 인증서 왕복 확인 실패")
        finally:
            thread.join()
        if errors:
            raise ValueError("노드 인증서 왕복 확인 실패")


def check(source, dest, keys):
    if source.resolve() == dest.resolve() or dest.exists():
        raise PreflightError("빈 임시 상태 폴더가 필요합니다.")
    from ..runs import own_storage
    runtime = source / "runtime"
    lock = own_storage(runtime) if (runtime/".server.lock").is_file() else nullcontext()
    with lock:
        _check(source, dest, keys)


def _check(source, dest, keys):
    from ..storage import StorageLocationMissing, validate_active
    from .agent import AGENT_MIGRATIONS
    from .coordinator import COORDINATOR_MIGRATIONS
    try:
        validate_active(source, source / "runtime")
    except StorageLocationMissing:
        raise PreflightError("지정한 저장 위치가 없습니다.") from None
    except (OSError, ValueError):
        raise PreflightError("저장 위치 설정 파일을 확인하세요.") from None
    # These two editable catalogues are read by configuration.options during restart.
    with verifying("로컬 카탈로그 복사"):
        for name in ("spacecraft.json", "ground_stations.json"):
            original = source / "config" / name
            if original.is_file():
                config_copy = dest / "config"
                config_copy.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, config_copy / name)
    copied = dest / "runtime" / "cluster"
    live = source / "runtime" / "cluster"
    state = {}
    network = {}
    for name, migrations in (("agent",AGENT_MIGRATIONS),("coordinator",COORDINATOR_MIGRATIONS)):
        filename = name + ".sqlite3"
        path = copied / filename
        with verifying(name + " DB 복사·마이그레이션"):
            database_copy(live / filename, path, migrations)
        with closing(db.read_only(path)) as con:
            con.row_factory = sqlite3.Row
            if name == "agent":
                row = con.execute("SELECT document FROM agent_state").fetchone()
                state = json.loads(row[0]) if row else {}
            else:
                row = con.execute("SELECT * FROM network").fetchone()
                network = dict(row) if row else {}
                if not ledger.verify_chain(ledger.read_ledger(con))["ok"]:
                    raise PreflightError("조정자 보안 원장 검증 실패")
    if keys.exists():
        with verifying("키 폴더 접근 권한"):
            check_private(keys,directory=True)
    for field,pem in (("key_name",state.get("certificate")),("next_key_name",state.get("next_certificate")),
                      ("ca_key_name",network.get("ca_certificate")),("server_key_name",network.get("server_certificate"))):
        if state.get(field):
            with verifying("인증서·키 대응"):
                path = key_for(keys,state[field],pem)
            if field == "key_name" and pem:
                with verifying("노드 인증서 mTLS 왕복"):
                    roundtrip(state,path,copied)
        elif pem:
            raise ValueError("인증서의 개인 키 등록이 없습니다.")
    if network and state.get("role") != "coordinator":
        raise ValueError("조정자 신원 기록을 확인하세요.")
    with verifying("임시 상태 서버 재기동"):
        env = {**os.environ, "ORBIT_STUDIO_STATE_DIR": str(dest)}
        env.pop("ORBIT_STUDIO_WORKER_LAYOUT", None)
        subprocess.run([sys.executable,"-B","-m","stage2_web","--port","0","--preflight"],
                       env=env, check=True, timeout=90, capture_output=True)


def serve(folder):
    from ..configuration import options
    from ..runs import RunStore
    from ..server import Handler, own_storage

    class Probe(Handler):
        def _route(self):
            if self.command == "GET" and self.path == "/api/cluster/status":
                super()._route()
            else:
                self.send_error(404)

    options()
    with own_storage(folder), HTTPServer(("127.0.0.1",0), lambda *a,**k: Probe(*a,store=store,**k)) as server:
        store = RunStore(folder,start=False)
        server.timeout = 5
        thread = Thread(target=server.handle_request)
        thread.start()
        try:
            with closing(HTTPConnection("127.0.0.1",server.server_port,timeout=5)) as client:
                client.request("GET","/api/cluster/status")
                response = client.getresponse()
                if response.status != 200 or json.load(response) != {"enabled":False}:
                    raise ValueError("사전 검사 서버의 준비 확인 실패")
        finally:
            thread.join()
            store.close()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    args = parser.parse_args(argv)
    # The app resolves its state folder (srcs.configs.paths.STATE_ROOT), so an installation whose
    # state folder is a junction keeps its keys at the resolved path. Check the same folder.
    # A link at the key folder itself is still refused by check_private.
    source = args.source.resolve()
    try:
        check(source,Path(os.environ["ORBIT_STUDIO_STATE_DIR"]),
              Path(os.environ.get("ORBIT_STUDIO_CLUSTER_KEY_DIR",source / "cluster-keys")))
    except PreflightError as exc:
        sys.exit(f"사전 검사 실패 · {exc}")
    except Exception as exc:
        sys.exit(f"사전 검사 실패 · 상태 검사 ({type(exc).__name__})")


if __name__ == "__main__":
    main()
