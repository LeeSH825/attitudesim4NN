"""Daily TLE synchronization shared by the web server and the one-shot scheduler."""

from contextlib import ExitStack
from datetime import datetime, time, timedelta, timezone
import json
from pathlib import Path
import sys
from threading import Event, Thread

from srcs.configs.catalog_io import read_catalog_document
from srcs.configs.paths import STATE_ROOT

from .runs import own_storage, write_json


KST = timezone(timedelta(hours=9))
DAILY_TIME = time(9, tzinfo=KST)
RETRY_DELAY = timedelta(hours=1)


def _timestamp(value):
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _due(state, now):
    success = state.get("last_success_utc")
    due = now
    if success:
        next_day = datetime.fromisoformat(success).astimezone(KST).date() + timedelta(days=1)
        due = datetime.combine(next_day, DAILY_TIME).astimezone(timezone.utc)
    if state.get("last_error") and state.get("last_finished_utc"):
        retry = datetime.fromisoformat(state["last_finished_utc"]) + RETRY_DELAY
        due = max(due, retry) if success else retry
    return due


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
        return state

    def status(self):
        try:
            state = self._read()
        except (OSError, ValueError) as exc:
            state = {"phase": "failed", "last_error": f"동기화 상태 파일을 읽을 수 없습니다. {exc}"}
        return {**state, "daily_time_kst": DAILY_TIME.strftime("%H:%M"),
                "retry_minutes": int(RETRY_DELAY.total_seconds() // 60),
                "next_due_utc": _timestamp(_due(state, self.clock()))}

    def run_due(self):
        # The OS releases this shared lock if either a server or a scheduled process dies.
        # The persisted success timestamp is re-read while holding the lock.
        with ExitStack() as stack:
            try:
                stack.enter_context(own_storage(self.directory))
            except RuntimeError:
                return "busy"
            try:
                state = self._read()
            except ValueError:
                # Catalog snapshots are independent of the scheduling receipt.
                # Reconfirm the remote catalog once to rebuild a corrupt receipt.
                state = {}
            now = self.clock()
            if now < _due(state, now):
                return "waiting"
            state.update(phase="running", last_attempt_utc=_timestamp(now), last_error=None)
            write_json(self.status_path, state)
            try:
                fetch = self.fetch
                if fetch is None:
                    from srcs.scenario.tle_sync import sync_histories
                    fetch = sync_histories
                result = fetch()
            except Exception as exc:
                state.update(phase="failed", last_finished_utc=_timestamp(self.clock()),
                             last_error=str(exc) or type(exc).__name__)
                write_json(self.status_path, state)
                return "failed"
            finished = _timestamp(self.clock())
            state.update(phase="success", last_success_utc=finished, last_finished_utc=finished, result=result)
            write_json(self.status_path, state)
            return "success"

    def _loop(self):
        while not self.stopped.is_set():
            try:
                self.run_due()
            except (OSError, ValueError) as exc:
                print(f"TLE 동기화 상태 저장소 오류: {exc}", file=sys.stderr, flush=True)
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
