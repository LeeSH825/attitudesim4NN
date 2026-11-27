"""Check installed releases and leave update requests for the next launcher run."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from time import monotonic


class ReleaseUpdates:
    def __init__(self, install_root):
        self.root = Path(install_root) if install_root else None
        self.lock = Lock()
        self.checked_at = None
        self.latest = {}

    def status(self, *, refresh=False):
        if self.root is None:
            return {"enabled": False}
        with self.lock:
            now = monotonic()
            interval = 15 if refresh else (60 if "error" in self.latest else 900)
            if self.checked_at is None or now - self.checked_at >= interval:
                from orbit_update.client import check, UpdateError
                try:
                    self.latest = check(self.root)
                except UpdateError as exc:
                    self.latest = {"error": str(exc)}
                self.checked_at = monotonic()
            pending = self.root / "update-request.json"
            try:
                queued = json.loads(pending.read_bytes())["tag"]
            except FileNotFoundError:
                queued = None
            return {**self.latest, "enabled": True, "pending": queued}

    def request(self, tag):
        status = self.status()
        if not status.get("available") or status.get("tag") != tag:
            raise ValueError("새 버전을 다시 확인한 후 업데이트를 예약하세요.")
        with self.lock:
            pending = self.root / "update-request.json"
            temp = None
            try:
                with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.root, delete=False) as stream:
                    temp = Path(stream.name)
                    json.dump({"tag": tag}, stream)
                temp.replace(pending)
            finally:
                if temp:
                    temp.unlink(missing_ok=True)
        return {**status, "pending": tag}
