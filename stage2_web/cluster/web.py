"""로컬 Host 검사를 통과한 요청과 이 PC의 운영자 세션을 연결한다."""

from contextlib import contextmanager
from http.cookies import CookieError, SimpleCookie
import json
import re
import sys
from threading import Condition

from .errors import ClusterError, MESSAGES
from .keys import PrivateAccessError
from .operator import OperatorSessions


class LocalCluster:
    def __init__(self, settings, store, port):
        self.runtime = self.sessions = None
        self.startup = getattr(store, "startup", None)
        self.requests = Condition()
        self.closing = False
        self.active = 0
        self.start_error = None
        self.key_dir_notice = None
        try:
            from .runtime import Runtime
            if settings.key_dir is None:
                self.key_dir_notice = "소스에서 실행할 때 노드 네트워크를 쓰려면 ORBIT_STUDIO_CLUSTER_KEY_DIR에 전용 키 폴더를 지정하세요."
            else:
                self.sessions = OperatorSessions(settings.key_dir, port)
                print("운영자 로그인 파일을 키 폴더에 썼습니다.", flush=True)
            self.runtime = Runtime(settings, store, store.training)
            self.runtime.start()
        except Exception as exc:
            # Only controlled diagnostics cross the unauthenticated status boundary.
            self.start_error = str(exc) if isinstance(exc, ClusterError) else "분산 노드 시작에 실패했습니다."
            if isinstance(exc, PrivateAccessError):
                print("키 폴더의 소유자와 전용 접근 권한을 확인하세요.", file=sys.stderr, flush=True)

    def status(self, authenticated):
        data = {}
        if self.runtime:
            try:
                data = self.runtime.status()
            except Exception:
                # Damaged stored documents or activity tables can also prevent
                # detailed status reads. Publish only a controlled diagnostic.
                data = {"network": self.runtime.in_network(), "reason": "cluster_state_incomplete",
                        "error": MESSAGES["cluster_state_incomplete"]}
        diagnostic = data.pop("key_diagnostic", None)
        if not authenticated:
            data = {k: data[k] for k in ("role", "error", "reason", "execution_state", "network", "protection_warning") if k in data}
            if data.get("role") not in ("coordinator", "agent", "unconfigured"):
                data.pop("role", None)
            if data.get("reason") and data["reason"] not in MESSAGES:
                data.update(reason="cluster_unavailable", error=MESSAGES["cluster_unavailable"])
        elif diagnostic:
            data["error"] = "키 폴더의 소유자와 전용 접근 권한을 확인하세요."
        if self.start_error:
            data["error"] = self.start_error
        if self.startup:
            issue = self.startup.status()
            data["protection_warning"] = issue["protection_warning"]
            if issue["state"] == "blocked":
                data.update(execution_state="blocked", reason=issue["reason"], error=issue["error"])
        return {"role": "unconfigured", "network": self.startup.network_at_start if self.startup else False,
                "protection_warning": None, "key_dir_notice": self.key_dir_notice,
                **data, "enabled": True, "session": authenticated}

    @contextmanager
    def serving(self):
        with self.requests:
            if self.closing:
                raise ClusterError("cluster_unavailable", 503)
            self.active += 1
        try:
            yield
        finally:
            with self.requests:
                self.active -= 1
                self.requests.notify_all()

    def close(self):
        with self.requests:
            self.closing = True
            self.requests.wait_for(lambda: self.active == 0)
        if self.runtime:
            self.runtime.close()


def _cookie(handler):
    try:
        parsed = SimpleCookie(handler.headers.get("Cookie", ""))
        entry = parsed.get("orbit_operator")
        return entry.value if entry else None
    except CookieError:
        return None


def _body(handler, limit=65536):
    if handler.headers.get_content_type() != "application/json":
        raise ClusterError("invalid_request", 415)
    if handler.headers.get("Transfer-Encoding") or len(handler.headers.get_all("Content-Length", [])) != 1:
        raise ClusterError("invalid_request", 400)
    try:
        length = int(handler.headers["Content-Length"])
        if not 0 < length <= limit:
            raise ClusterError("invalid_request", 413)
        handler.body_consumed = True
        value = json.loads(handler.rfile.read(length).decode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError
    except (UnicodeError, ValueError, RecursionError):
        raise ClusterError("invalid_request") from None
    return value


def _dispatch(handler, cluster, name):
    method = handler.command
    if cluster is None:
        if (method, name) == ("GET", "status"):
            return {"enabled": False}
        raise ClusterError("not_found", 404)
    mutation = method in ("POST", "DELETE")
    recover_session = (method, name) == ("GET", "session")
    if mutation or recover_session:
        if handler.headers.get_all("Sec-Fetch-Site", []) not in ([], ["same-origin"]):
            raise ClusterError("origin_rejected", 403)
    if recover_session:
        origin = handler.headers.get_all("Origin", [])
        if origin and origin != ["http://" + handler.headers["Host"].lower()]:
            raise ClusterError("origin_rejected", 403)
    if mutation:
        origins = {f"http://{host}:{handler.server.server_port}" for host in ("localhost", "127.0.0.1")}
        supplied = handler.headers.get_all("Origin", [])
        if len(supplied) != 1 or supplied[0] not in origins:
            raise ClusterError("origin_rejected", 403)
        if handler.headers.get_content_type() != "application/json":
            raise ClusterError("invalid_request", 415)
    if (method, name) == ("POST", "session"):
        if not cluster.sessions:
            raise ClusterError("cluster_unavailable", 503)
        body = _body(handler)
        if set(body) != {"code"}:
            raise ClusterError("invalid_request")
        cookie, csrf = cluster.sessions.login(body["code"])
        handler._json(200, {"csrf": csrf}, cookie=f"orbit_operator={cookie}; HttpOnly; SameSite=Strict; Path=/api/cluster")
        return None
    token = cluster.sessions and cluster.sessions.authenticate(
        _cookie(handler), handler.headers.get("X-Orbit-CSRF"), mutation=mutation)
    if (method, name) == ("GET", "status"):
        return cluster.status(bool(token))
    if not token:
        raise ClusterError("operator_session_required", 401)
    if recover_session:
        return {"csrf": token}
    if (method == "GET" and name in ("recovery", "backups")
            or method == "POST" and name in ("backup", "rejoin", "recovery/resume", "recovery/reset", "recovery/resolve")):
        if not cluster.runtime or cluster.start_error:
            raise ClusterError("cluster_unavailable", 503)
        return cluster.runtime.action(name, _body(handler) if method == "POST" else {})
    if method == "GET" and re.fullmatch(r"jobs/[0-9a-f]{32}/result(?:/(?:[0-9a-f]{32}/)?(?:settings|summary|download|model|config|curve))?", name):
        if not cluster.runtime or cluster.start_error:
            raise ClusterError("cluster_unavailable", 503)
        cluster.runtime.require_network()
        from .result_views import handle
        return handle(handler, cluster.runtime, name.split("/"))
    if method == "GET" and name in ("catalog", "jobs"):
        if name == "jobs":
            name = "list_jobs"
        from urllib.parse import urlsplit
        body = {"query": urlsplit(handler.path).query}
    elif method == "GET" and re.fullmatch(r"placement/trajectory/[0-9a-f]{32}", name):
        body = {}
    elif method == "GET" and (name == "execution" or re.fullmatch(r"jobs/[0-9a-f]{32}", name)):
        body = {}
    elif method == "POST" and (name in ("clone/rejoin", "clone/confirm-original", "previous-workers/terminate",
                                        "clear_session_warning") or re.fullmatch(r"jobs/[0-9a-f]{32}/(retry|cancel|home-copy)", name)
                               or re.fullmatch(r"submissions/[0-9a-f]{32}/resend", name)):
        body = _body(handler)
    elif method == "GET" and name in ("nodes", "enrollments", "inventory", "shares", "provider", "transfers", "cache",
                                      "imports"):
        body = {}
    elif method == "POST" and name in ("network", "join", "invite", "approve", "reject", "permissions",
                                       "revoke", "renew", "renew-tls", "drain", "jobs", "invite_revoke", "rescan", "shares",
                                       "provider", "transfers", "cache/settings", "cache/remove", "import",
                                       "import/remove", "test_arrays", "leave"):
        body = _body(handler, 1 << 20 if name == "jobs" else 65536)
        name = {"shares": "set_shares", "provider": "set_provider", "transfers": "request_transfer"}.get(name, name)
    else:
        raise ClusterError("not_found", 404)
    if not cluster.runtime or cluster.start_error:
        raise ClusterError("cluster_unavailable", 503)
    return cluster.runtime.action(name, body)


def _public_reply(name, result):
    """Keep local management values on their designated routes. Peer text can contain arbitrary labels."""
    from .result_views import PRIVATE

    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k,v in value.items() if not PRIVATE.search(k)}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return "비공개" if isinstance(value,str) and PRIVATE.search(value) else value

    paths = {"state_dir","key_dir","cache_dir","backup_dir","backups_dir"}
    allowed = set()
    if name == "status" and result.get("session"):
        allowed.update(paths)
    if name in ("status","network","provider","clone/rejoin","clone/confirm-original") and (
        name == "provider" or result.get("role") == "coordinator"
    ):
        allowed.add("endpoint")
    if name == "status" and result.get("session"):
        allowed.add("provider")  # The agent's own listener configuration.
    return {k: v if k in allowed else clean(v) for k,v in result.items()
            if (k not in paths or k in allowed) and k != "key_diagnostic"}


def dispatch(handler, cluster, name):
    try:
        if cluster is None:
            result = _dispatch(handler, None, name)
        else:
            # Drain in-flight enrollment and operator writes before releasing own_storage.
            handler.connection.settimeout(10)
            with cluster.serving():
                result = _dispatch(handler, cluster, name)
        if result is not None:
            handler._json(202 if handler.command == "POST" and (name in ("transfers", "jobs") or name.endswith("/resend")) else 200,
                          _public_reply(name,result) if cluster is not None else result)
    except ClusterError as exc:
        # Signed revocation notices and enrollment challenges belong to the TLS peer.
        visible = {k: v for k, v in exc.details.items() if k in ("received_fingerprint", "ca_fingerprint", "request_id", "expected_seq", "supply_reason", "last_confirmed_at")}
        if exc.reason == "recovery_not_latest":
            visible.update({k: exc.details[k] for k in ("cause","missing") if k in exc.details})
        error = {**visible, "error": str(exc), "reason": exc.reason}
        handler._json(exc.status, _public_reply("error", error) if cluster is not None else error)
    except PrivateAccessError:
        handler._json(403, {"error": "키 폴더의 전용 접근 권한을 확인하세요.", "reason": "insecure_key_permissions"})
    except Exception:
        handler._json(500, {"error": "노드 요청 처리 중 오류가 발생했습니다.", "reason": "internal_error"})
