"""브라우저로 전달한 자격은 SHA-256 해시로만 보관한다."""

from hashlib import sha256
from hmac import compare_digest, digest as hmac_digest
import os
from secrets import token_bytes, token_urlsafe
from threading import Lock
from time import time
from uuid import uuid4

from .errors import ClusterError
from .keys import check_private, ensure_key_dir, write_secret


def _digest(text):
    return sha256(text.encode("utf-8")).digest()


class OperatorSessions:
    def __init__(self, key_dir, port, clock=time):
        self.key_dir = ensure_key_dir(key_dir)
        self.file = self.key_dir / "operator-login.txt"
        self.port = port
        self.clock = clock
        self.lock = Lock()
        self.csrf_key = token_bytes(32)
        self.sessions = {}
        self._rotate()

    def _rotate(self):
        code = token_urlsafe(32)
        link = f"http://127.0.0.1:{self.port}/#cluster/login/{code}\n"
        staged = self.key_dir / (".login-" + uuid4().hex)
        write_secret(staged, link.encode("ascii"))
        try:
            os.replace(staged, self.file)
            check_private(self.file)
        finally:
            staged.unlink(missing_ok=True)
        self.login_hash = _digest(code)

    def _csrf(self, cookie_hash):
        return hmac_digest(self.csrf_key, cookie_hash, "sha256").hex()

    def login(self, code):
        with self.lock:
            if not isinstance(code, str) or not compare_digest(self.login_hash, _digest(code)):
                raise ClusterError("login_invalid", 403)
            self._rotate()
            cookie = token_urlsafe(32)
            key = _digest(cookie)
            now = self.clock()
            self.sessions = {k: expiry for k, expiry in self.sessions.items() if expiry > now}
            self.sessions[key] = now + 12 * 3600
            return cookie, self._csrf(key)

    def authenticate(self, cookie, csrf=None, *, mutation=False):
        """Return the session's stable CSRF token after checking credentials and idle expiry."""
        if not cookie:
            return None
        with self.lock:
            key, now = _digest(cookie), self.clock()
            expiry = self.sessions.get(key)
            if expiry is None or expiry <= now:
                self.sessions.pop(key, None)
                return None
            token = self._csrf(key)
            if mutation and (not csrf or not compare_digest(token.encode("ascii"), csrf.encode("utf-8"))):
                raise ClusterError("csrf_failed", 403)
            self.sessions[key] = now + 12 * 3600
            return token
