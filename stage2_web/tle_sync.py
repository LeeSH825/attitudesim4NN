"""Daily TLE synchronization shared by the web server and the one-shot scheduler."""

from contextlib import ExitStack
from datetime import datetime, time, timedelta, timezone
import json
import re
from pathlib import Path
import sys
from threading import Event, Thread
from urllib.parse import urlsplit

from srcs.configs.catalog_io import read_catalog_document
from srcs.configs.paths import STATE_ROOT

from .runs import own_storage, write_json
from .tle_server import get_tle_server


KST = timezone(timedelta(hours=9))
DAILY_TIME = time(9, tzinfo=KST)
RETRY_DELAY = timedelta(hours=1)


def _timestamp(value):
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _due(state, now):
    if state.get("phase") == "unconfigured":
        return now
    success = state.get("last_success_utc")
    due = now
    if success:
        # The next 09:00 KST after the last success: a catch-up at 08:00 still checks at 09:00.
        last = datetime.fromisoformat(success).astimezone(KST)
        slot = datetime.combine(last.date(), DAILY_TIME)
        due = (slot if last < slot else slot + timedelta(days=1)).astimezone(timezone.utc)
    if state.get("last_error") and state.get("last_finished_utc"):
        retry = datetime.fromisoformat(state["last_finished_utc"]) + RETRY_DELAY
        due = max(due, retry) if success else retry
    return due


def _public_error(message, *urls):
    message = re.sub(r"https?://[^\s<>\"']+", "TLE 서버", message, flags=re.I)
    for url in urls:
        if isinstance(url, str):
            try:
                parts = urlsplit(url)
                for value in (parts.netloc, parts.hostname):
                    if value:
                        message = re.sub(r"(?<![\w.-])" + re.escape(value) + r"(?![\w.-])",
                                         "TLE 서버", message, flags=re.I)
            except ValueError:
                continue
    return message


def _public_state(receipt, url):
    state = receipt.copy()
    result = state.get("result")
    previous_url = None
    if isinstance(result, dict) and "source_url" in result:
        state["result"] = result.copy()
        previous_url = state["result"].pop("source_url")
    if state.get("last_error"):
        state["last_error"] = _public_error(state["last_error"], url, previous_url)
    return state


class DailyTleSync:
    def __init__(self, directory=None, *, fetch=None, clock=None):
        self.directory = Path(directory) if directory is not None else STATE_ROOT / "data" / "tle" / "live"
        self.status_path = self.directory / "sync-status.json"
        self.fetch = fetch
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.stopped = Event()
        self.worker = None

    def _read(self):
        try:
            state = read_catalog_document(self.status_path)
        except FileNotFoundError:
            return {}
        if not isinstance(state, dict):
            raise ValueError("동기화 상태 파일 형식이 올바르지 않습니다.")
        for key in ("last_success_utc", "last_attempt_utc", "last_finished_utc"):
            stamp = state.get(key)
            if stamp is not None and (not isinstance(stamp, str) or datetime.fromisoformat(stamp).utcoffset() is None):
                raise ValueError(f"동기화 상태 파일의 {key} 값을 확인하세요.")
        if not isinstance(state.get("last_error") or "", str) or not isinstance(state.get("phase") or "", str):
            raise ValueError("동기화 상태 파일의 오류·단계 값을 확인하세요.")
        return state

    def status(self):
        try:
            server = get_tle_server()
        except (OSError, ValueError):
            server = {"server_url": None, "source": None}
            state = {"phase": "failed", "last_error": "TLE 서버 주소 설정을 읽을 수 없습니다."}
        else:
            try:
                state = _public_state(self._read(), server["server_url"])
            except (OSError, ValueError):
                state = {"phase": "failed", "last_error": "동기화 상태 파일을 읽을 수 없습니다."}
            if not server["server_url"]:
                state.update(phase="unconfigured", last_error=None)
        due = _due(state, self.clock())
        if server["server_url"] and state.get("phase") == "unconfigured":
            state["phase"] = "waiting"
        return {**state, "server_configured": server["server_url"] is not None, "server_source": server["source"],
                "daily_time_kst": DAILY_TIME.strftime("%H:%M"),
                "retry_minutes": int(RETRY_DELAY.total_seconds() // 60),
                "next_due_utc": _timestamp(due)}

    def run_due(self):
        # The OS releases this shared lock if either a server or a scheduled process dies.
        # The persisted success timestamp is re-read while holding the lock.
        with ExitStack() as stack:
            try:
                stack.enter_context(own_storage(self.directory))
            except RuntimeError:
                return "busy"
            try:
                receipt = self._read()
            except ValueError:
                # Catalog snapshots are independent of the scheduling receipt.
                # Reconfirm the remote catalog once to rebuild a corrupt receipt.
                receipt = {}
            now = self.clock()
            try:
                url = get_tle_server()["server_url"]
            except (OSError, ValueError):
                state = _public_state(receipt, None)
                state.update(phase="failed", last_finished_utc=_timestamp(now),
                             last_error="TLE 서버 주소 설정을 읽을 수 없습니다.")
                write_json(self.status_path, state)
                return "failed"
            state = _public_state(receipt, url)
            if url is None:
                state.update(phase="unconfigured", last_error=None)
                state.pop("last_finished_utc", None)
                if state != receipt:
                    write_json(self.status_path, state)
                return "unconfigured"
            if now < _due(state, now):
                if state != receipt:
                    write_json(self.status_path, state)
                return "waiting"
            state.update(phase="running", last_attempt_utc=_timestamp(now), last_error=None)
            write_json(self.status_path, state)
            try:
                fetch = self.fetch
                if fetch is None:
                    from srcs.scenario.tle_sync import sync_histories
                    fetch = sync_histories
                result = fetch(api_url=url)
            except Exception as exc:
                state.update(phase="failed", last_finished_utc=_timestamp(self.clock()),
                             last_error=_public_error(str(exc) or type(exc).__name__, url))
                write_json(self.status_path, state)
                return "failed"
            finished = _timestamp(self.clock())
            state.update(phase="success", last_success_utc=finished, last_finished_utc=finished, result=result)
            write_json(self.status_path, _public_state(state, url))
            return "success"

    def _loop(self):
        while not self.stopped.is_set():
            try:
                self.run_due()
            except (OSError, ValueError) as exc:
                print(f"TLE 동기화 상태 저장소 오류: {_public_error(str(exc))}", file=sys.stderr, flush=True)
            except Exception as exc:
                # Keep the daily thread alive; the next minute retries.
                print(f"TLE 동기화 오류: {type(exc).__name__}", file=sys.stderr, flush=True)
            # Recheck the clock after system sleep or a time correction.
            self.stopped.wait(60)

    def start(self):
        self.worker = Thread(target=self._loop, name="daily-tle-sync", daemon=True)
        self.worker.start()

    def close(self):
        self.stopped.set()
        if self.worker:
            self.worker.join(timeout=1)


def main():
    sync = DailyTleSync()
    outcome = sync.run_due()
    print(json.dumps({"outcome": outcome, **sync.status()}, ensure_ascii=True))
    return int(outcome == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
