/* Orbit-history synchronization status in the shared single / batch editor. */
const tleSyncKst = new Intl.DateTimeFormat("ko-KR", {
  timeZone: "Asia/Seoul", dateStyle: "short", timeStyle: "short",
});

function renderTleSyncStatus(status) {
  const field = get("tle-sync-status");
  const picker = get("tle-history");
  const format = (utc) => tleSyncKst.format(new Date(utc)) + " KST";
  const parts = [`매일 ${status.daily_time_kst} KST에 TLE 이력을 확인합니다.`];
  if (status.last_success_utc) {
    const data = status.result?.histories?.[picker.value];
    const changes = data ? ` · ${selectedTleHistory().label} 신규 TLE ${fmt(data.added_tles)}개` : "";
    parts.push(`최근 성공 ${format(status.last_success_utc)}${changes}.`);
  }
  if (status.phase === "running") parts.push("현재 동기화 중입니다.");
  if (status.last_error) {
    parts.push(`최근 오류 · ${status.last_error}`);
    if (status.next_due_utc) parts.push(`다음 확인 ${format(status.next_due_utc)}.`);
  }
  field.textContent = parts.join(" ");
  field.hidden = false;
}

function watchTleSync(initial) {
  let status = initial;
  let loaded = initial.last_success_utc;
  let timer;
  let pending = false;

  async function refresh() {
    if (pending) return;
    clearTimeout(timer);
    pending = true;
    try {
      if (document.hidden) return;
      status = await api("/api/tle-sync");
      state.options.tle_sync = status;
      if (status.last_success_utc && status.last_success_utc !== loaded) {
        const options = await api("/api/options");
        const picker = get("tle-history");
        const selected = picker.value;
        state.options.tle_histories = options.tle_histories;
        state.options.tle_records = options.tle_records;
        picker.innerHTML = tleHistories().map((h) =>
          opt(h.id, `${h.label} · ${fmt(h.records.length)}개 기록`, selected)).join("");
        updateTleRecords();
        sync();
        loaded = status.last_success_utc;
      }
      renderTleSyncStatus(status);
    } catch (err) {
      const field = get("tle-sync-status");
      field.textContent = "TLE 동기화 상태를 확인할 수 없습니다. " + err.message;
      field.hidden = false;
    } finally {
      pending = false;
      timer = setTimeout(refresh, status.phase === "running" || !status.phase ? 5000 : 60000);
    }
  }

  document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
  timer = setTimeout(refresh, initial.phase === "success" ? 60000 : 3000);
}
