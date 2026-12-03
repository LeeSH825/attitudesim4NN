(() => {
  "use strict";

  const root = document.getElementById("storage-settings");
  const kinds = { generation: "생성 자료", training: "학습 자료", analysis: "필터 분석 자료" };
  const find = (id) => root.querySelector("#" + id);
  let session = 0;
  let timer;
  let status;
  let sending = false;
  let plan;
  let stopping = false;
  let connected = false;

  function size(bytes) {
    if (!Number.isFinite(bytes)) return "확인할 수 없음";
    for (const [unit, factor] of [["TiB", 2 ** 40], ["GiB", 2 ** 30], ["MiB", 2 ** 20], ["KiB", 1024]]) {
      if (bytes >= factor) return (bytes / factor).toLocaleString("ko-KR", { maximumFractionDigits: 1 }) + " " + unit;
    }
    return bytes.toLocaleString("ko-KR") + " B";
  }

  function section(kind, title) {
    return '<fieldset class="storage-location"><legend>' + title + '</legend>' +
      '<p>현재 위치 <code id="current-' + kind + '"></code></p><p id="usage-' + kind + '"></p>' +
      '<label><input id="default-' + kind + '" type="checkbox"> 기본 위치로</label>' +
      '<label for="path-' + kind + '">새 위치</label><input id="path-' + kind + '" type="text" spellcheck="false"></fieldset>';
  }

  function formValue() {
    return Object.fromEntries(Object.keys(kinds).map((k) => [
      k, find("default-" + k).checked ? null : find("path-" + k).value,
    ]));
  }

  function updateControls() {
    const locked = !connected || sending || stopping;
    const blocked = locked || Boolean(status.busy?.length);
    for (const kind of Object.keys(kinds)) {
      find("default-" + kind).disabled = locked;
      find("path-" + kind).disabled = locked || find("default-" + kind).checked;
    }
    find("storage-plan").disabled = blocked;
    find("storage-save").disabled = blocked;
    find("storage-cancel").disabled = locked;
    find("storage-restart").disabled = blocked;
  }

  function list(element, lines) {
    element.replaceChildren(...lines.map((value) => {
      const li = document.createElement("li");
      li.textContent = value;
      return li;
    }));
  }

  function renderStatus(data, initialize) {
    status = data;
    connected = true;
    for (const k of Object.keys(kinds)) {
      const entry = data.locations[k];
      find("current-" + k).textContent = entry.path + (entry.default ? " (기본 위치)" : "");
      const usage = entry.usage ? "파일 " + entry.usage.files.toLocaleString("ko-KR") + "개 · " + size(entry.usage.bytes) : "계산 중";
      find("usage-" + k).textContent = "사용량 " + usage + " · 남은 공간 " + size(entry.free_bytes);
      if (initialize) {
        const configured = data.pending && Object.hasOwn(data.pending, k) ? data.pending[k] : (entry.default ? null : entry.path);
        find("default-" + k).checked = configured === null;
        find("path-" + k).value = configured || "";
      }
    }
    find("storage-shared").hidden = !data.shared_cache;
    if (data.shared_cache) {
      const usage = data.shared_cache.usage;
      find("storage-shared").textContent = "생성·학습 공용 전송 자료 · " + (usage ?
        "파일 " + usage.files.toLocaleString("ko-KR") + "개 · " + size(usage.bytes) : "계산 중");
    }
    find("storage-busy").textContent = data.busy?.length ? "남은 작업 · " + data.busy.join(", ") : "";
    find("storage-pending").hidden = !data.pending;
    if (data.pending) {
      list(find("storage-changes"), Object.entries(data.pending).map(([k, path]) => kinds[k] + " · " + (path || "기본 위치")));
    }
    find("storage-restart").hidden = !data.restart;
    find("storage-guidance").textContent = data.restart === "systemd" ?
      "다시 켜지지 않으면 systemctl --user restart orbit-studio-node를 실행하세요." :
      (data.restart ? "" : "앱을 닫고 다시 시작하면 옮깁니다.");
    find("storage-result").hidden = !data.result;
    if (data.result) {
      find("storage-outcome").textContent = data.result.message;
      list(find("storage-remaining"), [
        ...(data.result.busy || []).map((task) => "남은 작업 · " + task),
        ...(data.result.remaining || []).map((path) => "남은 원본 · " + path),
      ]);
    }
    updateControls();
  }

  async function api(path, body) {
    const options = body === undefined ? {} : {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    };
    let response, data;
    try {
      response = await fetch("/api/" + path, { ...options, cache: "no-store" });
      data = await response.json();
    } catch {
      throw new Error("서버 응답을 확인할 수 없습니다.");
    }
    if (!response.ok) {
      const error = new Error(data.error || "저장 위치 요청을 처리하지 못했습니다.");
      error.busy = data.busy;
      throw error;
    }
    return data;
  }

  async function refresh(token, initialize = false) {
    clearTimeout(timer);
    try {
      const data = await api("storage");
      if (token === session) {
        if (!connected || stopping) find("storage-error").textContent = "";
        renderStatus(data, initialize || !status || stopping);
        stopping = false;
        updateControls();
      }
    } catch (error) {
      if (token === session) {
        if (!stopping) find("storage-error").textContent = error.message;
        connected = false;
        updateControls();
      }
    } finally {
      if (token === session) timer = setTimeout(() => refresh(token), 2000);
    }
  }

  function clearPlan() {
    plan = null;
    find("storage-preview").hidden = true;
    updateControls();
  }

  async function act(action) {
    if (sending || stopping || !status) return;
    const token = ++session;
    clearTimeout(timer);
    sending = true;
    find("storage-error").textContent = "";
    updateControls();
    try {
      if (action === "plan") {
        const values = formValue();
        const data = await api("storage/plan", values);
        if (token !== session) return;
        plan = values;
        list(find("storage-items"), data.items.map((item) => {
          const method = item.same_drive ? "같은 드라이브에서 바로 옮깁니다." : "다른 드라이브로 복사하고 검증합니다.";
          return kinds[item.kind] + " · " + item.source + " → " + item.target + (item.create ? " (새로 만듭니다)" : "") +
            " · 파일 " + item.files.toLocaleString("ko-KR") + "개 · " + size(item.bytes) + " · " + method +
            " 필요한 공간 " + size(item.required_bytes) + " · 남은 공간 " + size(item.free_bytes);
        }));
        find("storage-preview").hidden = false;
        find("storage-save").hidden = !data.items.length;
        if (!data.items.length) list(find("storage-items"), ["바뀌는 위치가 없습니다."]);
      } else if (action === "restart") {
        await api("restart", {});
        if (token !== session) return;
        stopping = true;
        find("storage-guidance").textContent = "서버를 다시 시작합니다. " + find("storage-guidance").textContent;
      } else {
        const data = action === "save" ? await api("storage", plan) : await api("storage/cancel", {});
        if (token !== session) return;
        clearPlan();
        renderStatus(data, true);
      }
    } catch (error) {
      if (token !== session) return;
      find("storage-error").textContent = error.message;
      if (error.busy) renderStatus({ ...status, busy: error.busy }, false);
    } finally {
      if (token === session) {
        sending = false;
        updateControls();
        timer = setTimeout(() => refresh(token), 2000);
      }
    }
  }

  function leave() {
    ++session;
    clearTimeout(timer);
  }

  function open() {
    leave();
    status = null;
    plan = null;
    sending = false;
    stopping = false;
    connected = false;
    root.innerHTML = '<div class="history-header"><h1 id="settings-title">설정</h1></div>' +
      '<section class="card storage-card"><h2>저장 위치</h2><p>기본 제공 데이터는 앱 폴더에 남습니다.</p>' +
      '<div class="storage-locations">' + Object.entries(kinds).map(([k, title]) => section(k, title)).join("") + '</div>' +
      '<p id="storage-shared" hidden></p><p id="storage-busy" role="status"></p><p id="storage-error" role="alert"></p>' +
      '<button type="button" class="button secondary" id="storage-plan">옮기기 계획 보기</button>' +
      '<section id="storage-preview" hidden><h3>옮기기 계획</h3><ul id="storage-items"></ul>' +
      '<button type="button" class="button" id="storage-save">저장</button></section>' +
      '<section id="storage-pending" hidden><h3>다음 시작 때 옮깁니다</h3><ul id="storage-changes"></ul>' +
      '<button type="button" class="button" id="storage-restart">지금 다시 시작</button> ' +
      '<button type="button" class="button secondary" id="storage-cancel">예약 취소</button><p id="storage-guidance"></p></section>' +
      '<section id="storage-result" hidden><h3>마지막 옮기기 결과</h3><p id="storage-outcome"></p><ul id="storage-remaining"></ul></section></section>';
    root.oninput = clearPlan;
    for (const action of ["plan", "save", "cancel", "restart"]) {
      find("storage-" + action).onclick = () => act(action);
    }
    updateControls();
    refresh(session, true);
  }

  function route() {
    const active = location.hash === "#settings";
    const link = document.getElementById("settings-link");
    root.hidden = !active;
    link.classList.toggle("active", active);
    if (active) {
      // The workspace router has already closed the previous page and stopped its polling.
      document.getElementById("workspace").hidden = true;
      for (const id of ["studio-link", "single-mode-link"]) {
        const previous = document.getElementById(id);
        previous.removeAttribute("aria-current");
        previous.classList.remove("active");
      }
      link.setAttribute("aria-current", "page");
      open();
    } else {
      link.removeAttribute("aria-current");
      leave();
    }
  }

  window.addEventListener("hashchange", route);
  route();
})();
