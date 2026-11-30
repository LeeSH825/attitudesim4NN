/* Orbit-history synchronization status in the shared single / batch editor. */
const tleSyncKst = new Intl.DateTimeFormat("ko-KR", {
  timeZone: "Asia/Seoul", dateStyle: "short", timeStyle: "short",
});

function renderTleSyncStatus(status) {
  const field = get("tle-sync-status");
  const picker = get("tle-history");
  const format = (utc) => tleSyncKst.format(new Date(utc)) + " KST";
  const parts = status.phase === "unconfigured" ? ["서버 주소 미설정 · 매일 TLE 갱신을 건너뜁니다."] : [`매일 ${status.daily_time_kst} KST에 TLE 이력을 확인합니다.`];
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
  let refreshRequested = false;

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
      const delay = status.phase === "running" || !status.phase ? 5000 : 60000;
      timer = setTimeout(refresh, refreshRequested ? 0 : delay);
      refreshRequested = false;
    }
  }

  document.addEventListener("tle-server-changed", () => {
    if (pending) refreshRequested = true;
    else refresh();
  });
  document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
  timer = setTimeout(refresh, initial.phase === "success" ? 60000 : 3000);
}

const tleServerUrlError = "호스트와 경로가 있는 HTTP(S) 주소를 공백 없이 ASCII 2048자 이내로 입력하세요. 포트는 1~65535이며 사용자 정보·쿼리·프래그먼트는 사용할 수 없습니다.";

function validTleServerUrl(value) {
  if (value.length > 2048 || !/^[!-~]+$/.test(value) || /[?#\\]/.test(value)) return false;
  const match = /^https?:\/\/(\[[0-9a-f:.]+\]|[a-z0-9.-]+)(?::([0-9]+))?\//i.exec(value);
  if (!match || (match[2] && !(Number(match[2]) >= 1 && Number(match[2]) <= 65535))) return false;
  const host = match[1];
  if (host.startsWith("[")) {
    try { return Boolean(new URL(value).hostname); }
    catch { return false; }
  }
  return host.replace(/\.$/, "").split(".").every(label => /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/i.test(label));
}

customElements.define("tle-server-settings", class extends HTMLElement {
  connectedCallback() {
    if (this.firstElementChild) return;
    this.innerHTML = [
      '<label class="field"><span>TLE 서버 주소</span><input id="tle-server-url" type="text" inputmode="url" form=""',
      ' autocomplete="off" spellcheck="false" placeholder="예: http://192.168.0.10:8765/api/orbit"></label>',
      '<button type="button" class="mini-button" data-save>저장</button> ',
      '<button type="button" class="mini-button" data-clear>지우기</button>',
      '<p class="hint" role="status" aria-live="polite"></p>',
    ].join("");
    const input = this.querySelector("input");
    const save = this.querySelector("[data-save]");
    const clear = this.querySelector("[data-clear]");
    const note = this.querySelector("[role=status]");
    const busy = value => { input.disabled = save.disabled = clear.disabled = value; };
    function showSetting(setting, message = "") {
      input.value = setting.server_url ?? "";
      if (setting.source === "catalog") message = "이전 설정 파일의 주소를 사용 중입니다. 저장하면 이 PC의 설정으로 옮깁니다.";
      else if (setting.server_url && !message) message = "이 PC에 저장된 주소를 사용 중입니다.";
      note.textContent = message;
    }
    async function write(value) {
      if (value !== null && !validTleServerUrl(value)) {
        note.textContent = tleServerUrlError;
        input.focus();
        return;
      }
      busy(true);
      try {
        const setting = await api("/api/tle-server", {
          method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({server_url: value}),
        });
        showSetting(setting, value === null ? "주소를 지웠습니다." : "주소를 저장했습니다.");
        document.dispatchEvent(new Event("tle-server-changed"));
      } catch (err) {
        note.textContent = "주소 변경 실패 · " + err.message;
      } finally {
        busy(false);
      }
    }
    save.onclick = () => write(input.value.trim());
    clear.onclick = () => write(null);
    input.onkeydown = event => {
      if (event.key === "Enter") {
        event.preventDefault();
        save.click();
      }
    };
    busy(true);
    api("/api/tle-server").then(setting => showSetting(setting)).catch(err => {
      note.textContent = "주소 설정을 읽을 수 없습니다. " + err.message;
    }).finally(() => busy(false));
  }
});
