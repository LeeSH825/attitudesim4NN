(() => {
  "use strict";
  const root = document.getElementById("cluster-nodes");
  const states = {queued: "접수", preparing: "준비 중", waiting: "대기", granted: "승인",
    downloading: "수신 중", transferring: "수신 중", verifying: "검증 중", verified: "검증 완료",
    local: "로컬 사본", failed: "실패", invalid: "검증 무효", missing: "파일 없음", quarantined: "격리됨"};
  const reasons = {no_provider: "공급 가능한 노드가 없습니다.", unknown_asset: "목록에 없는 자산입니다.",
    unsupported_kind: "이 종류의 입력은 전송할 수 없습니다.", provider_unreachable: "공급자에 연결할 수 없습니다.",
    provider_not_authorized: "공급자가 비활성 상태이거나 전송할 권한이 없습니다.",
    revocation_unknown: "조정자에서 폐기 상태를 확인할 수 없습니다.", coordinator_unreachable: "조정자에 연결할 수 없습니다.",
    asset_changed: "원본이 변경되어 다시 스캔합니다.", asset_busy: "공급자가 원본 파일을 여는 중입니다.",
    cache_busy: "캐시 파일이 사용 중입니다.", insufficient_space: "저장 공간이 부족합니다.",
    hash_mismatch: "파일 해시가 일치하지 않습니다.", protocol_error: "공급자 응답이 전송 명세와 다릅니다.",
    split_mismatch: "멤버의 원래 분할 해시가 다릅니다.", limit_exceeded: "파일 수 또는 크기가 상한을 넘었습니다.",
    grant_expired: "전송권이 만료되었습니다.", permission_denied: "권한이 없습니다.",
    grant_unknown: "조정자에 등록된 전송권이 없습니다.", grant_mismatch: "전송권의 대상이 일치하지 않습니다.",
    certificate_revoked: "인증서가 폐기되었습니다.", unsupported_path: "입력 경로를 확인할 수 없습니다.",
    missing_dependency: "검증된 멤버를 기다립니다.", source_mismatch: "원본 기록의 해시와 다릅니다.",
    invalid_manifest: "전송 명세가 손상되었습니다.", invalid_asset: "검증할 수 없는 사본입니다.",
    transfer_failed: "전송 작업이 실패했습니다.", interrupted: "전송이 중단되었습니다.",
    preparing: "같은 자산의 수신을 기다립니다.", coordinator_untrusted: "조정자 인증서를 확인할 수 없습니다.",
    network_unconfigured: "네트워크 참가를 완료하세요.",
    provider_unavailable: "설정한 수신 주소를 열 수 없습니다.", provider_certificate_outdated: "노드 인증서를 갱신하세요.",
    provenance_missing: "새 묶음 구성 제한 · 출처 정보 누락", provenance_conflict: "새 묶음 구성 제한 · 출처 정보 충돌"};
  let view;

  function el(tag, text, cls) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  }
  function link(name, href) {
    const a = el("a", name);
    a.href = href;
    return a;
  }
  function card(label) {
    const section = el("section", null, "card cluster-card");
    section.append(el("h2", label));
    return section;
  }
  function field(form, key, name, caption, value, number = false) {
    const label = el("label", null, "field");
    const input = el("input");
    window.ClusterHelp.mark(input, key);
    input.name = name;
    input.type = number ? "number" : "text";
    input.value = value;
    if (number) input.min = "0";
    label.append(el("span", caption), input);
    form.append(label);
    return input;
  }
  async function api(v, path, data) {
    const options = {signal: v.abort.signal, credentials: "same-origin", cache: "no-store", redirect: "error"};
    if (data !== undefined) {
      options.method = "POST";
      options.headers = {"Content-Type": "application/json", "X-Orbit-CSRF": v.csrf};
      options.body = JSON.stringify(data);
    }
    const response = await fetch("/api/cluster/" + path, options);
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "요청에 실패했습니다.");
    return result;
  }
  function button(v, key, label, run, form) {
    const control = el("button", label, form ? "button" : "mini-button");
    window.ClusterHelp.mark(control, key);
    control.type = form ? "submit" : "button";
    (form || control).addEventListener(form ? "submit" : "click", async event => {
      event.preventDefault();
      if (view !== v || control.disabled) return;
      control.disabled = true;
      try {
        await run();
        if (view === v) await refresh(v);
      } catch (err) {
        if (view === v) v.alert.textContent = err.message;
      } finally { control.disabled = false; }
    });
    if (form) form.append(control);
    return control;
  }
  const bytes = n => Number(n || 0).toLocaleString("ko-KR") + " B";
  function table(headers, rows) {
    const table = el("table");
    const head = table.createTHead().insertRow();
    for (const [key, value] of headers) head.append(window.ClusterHelp.mark(el("th", value), key));
    const body = table.createTBody();
    for (const row of rows) {
      const tr = body.insertRow();
      for (const value of row) tr.insertCell().textContent = value;
    }
    return table;
  }
  function render(v, transfer, cache, provider) {
    const rows = transfer.transfers.map(t => {
      const row = el("article", null, "cluster-row");
      const bar = el("progress");
      bar.max = Math.max(1, t.total_bytes || 0);
      bar.value = t.received_bytes || 0;
      window.ClusterHelp.mark(bar, "transfer");
      bar.setAttribute("aria-label", "받은 바이트");
      row.append(el("code", t.asset_id), el("p", [states[t.state] || t.state, reasons[t.reason] || t.reason,
        t.provider_node_id && "공급자 " + t.provider_node_id, t.member_id && "멤버 " + t.member_id].filter(Boolean).join(" · ")),
        bar, el("p", bytes(t.received_bytes) + " / " + bytes(t.total_bytes)));
      if (t.reason === "insufficient_space") row.append(el("p", "필요 " + bytes(t.required_bytes) + " · 가용 " + bytes(t.available_bytes)));
      return row;
    });
    window.ClusterHelp.refreshContents(v.progress, ...(rows.length ? rows : [el("p", "전송 중인 자산이 없습니다.")]));
    const meter = transfer.metric_totals.map(m => [m.peer_node_id, m.direction === "sent" ? "보냄" : "받음",
      m.kind === "payload" ? "파일" : m.kind === "view" ? "결과 열람" : "전송 명세", bytes(m.bytes)]);
    window.ClusterHelp.refreshContents(v.metrics, table([["peer", "상대 노드"], ["direction", "방향"], ["transfer-kind", "종류"], ["bytes", "본문 바이트"]], meter));
    v.cacheInfo.textContent = "가용 " + bytes(cache.available_bytes);
    v.evictions.replaceChildren(...(cache.evictions || []).map(r => el("p","자동 제거 · " + r.asset_id + " · " +
      (reasons[r.reason] || r.reason) + " · " + new Date(r.removed_at * 1000).toLocaleString("ko-KR"))));
    const items = cache.items.map(item => {
      const row = el("article", null, "cluster-row");
      const kinds = {evaluation_result:"평가 결과", test_evaluation_result:"TEST 결과", test_evaluation_arrays:"TEST 그래프 자료", test_windows:"TEST 창", original_copy:"원본 사본"};
      row.append(el("strong", item.origin?.display_name || kinds[item.kind] || item.kind), el("p", item.asset_id),
        el("p", [states[item.state] || item.state, bytes(item.bytes), reasons[item.restriction] || item.restriction].filter(Boolean).join(" · ")),
        button(v, "remove-cache", "제거", () => api(v, "cache/remove", {asset_id: item.asset_id})));
      if (item.kind === "dataset" && item.state === "verified") {
        const openResult = el("button", "센서 교란 기록 보기", "mini-button");
        window.ClusterHelp.mark(openResult, "disturbance-record");
        openResult.type = "button";
        openResult.onclick = async () => {
          const record = el("div", "센서 교란 기록을 불러오는 중입니다.");
          v.datasetResult.replaceChildren(el("h3", item.origin?.display_name || "데이터셋"), record);
          v.datasetResult.scrollIntoView({block: "nearest"});
          try { await window.Disturbances.assetResult(record, item.asset_id); }
          catch (error) { record.textContent = error.message; }
        };
        row.append(openResult);
      }
      return row;
    });
    window.ClusterHelp.refreshContents(v.items, ...items);
    v.providerInfo.textContent = provider.listening ? "수신 중 · " + provider.endpoint :
      (reasons[provider.reason] || provider.reason || "수신 중지");
    if (!v.initialized) {
      v.auto.checked = cache.auto_cleanup !== false;
      v.limit.value = cache.cache_max_bytes ?? "";
      v.host.value = provider.advertise_host || "127.0.0.1";
      v.bind.value = provider.bind_host || "127.0.0.1";
      v.port.value = provider.port ?? 8444;
      v.initialized = true;
    }
  }
  async function refresh(v) {
    const seq = ++v.seq;
    try {
      if (!v.csrf) v.csrf = (await api(v, "session")).csrf;
      const result = await Promise.all(["transfers", "cache", "provider"].map(name => api(v, name)));
      if (view === v && seq === v.seq) {
        v.alert.textContent = "";
        render(v, ...result);
      }
    } catch (err) {
      if (view === v && seq === v.seq) v.alert.textContent = err.message;
    }
  }
  function leave() {
    if (!view) return;
    clearTimeout(view.timer);
    view.abort.abort();
    view = null;
    root.replaceChildren();
  }
  async function open() {
    leave();
    const v = {abort: new AbortController(), seq: 0};
    view = v;
    const title = el("h1", "노드 네트워크");
    title.id = "cluster-title";
    const tabs = el("nav", null, "generation-modes");
    const active = link("전송", "#cluster/transfers");
    active.setAttribute("aria-current", "page");
    tabs.append(link("노드", "#cluster"), link("공유 목록", "#cluster/catalog"), link("작업", "#cluster/jobs"), active);
    v.alert = el("p");
    v.alert.setAttribute("role", "status");
    root.replaceChildren(title, tabs, v.alert);
    try {
      const status = await api(v, "status");
      if (view !== v) return;
      if (!status.network) { window.ClusterHelp.networkNotice(v.alert); return; }
    } catch (error) { if (view === v) v.alert.textContent = error.message; return; }
    const request = card("자산 받기");
    const form = el("form");
    const id = field(form, "asset-id", "asset_id", "자산 SHA-256", "");
    Object.assign(id, {required: true, pattern: "[0-9a-f]{64}", maxLength: 64});
    button(v, "receive", "받기", () => api(v, "transfers", {asset_id: id.value}), form);
    request.append(form);
    const progress = card("자산별 진행");
    progress.append(v.progress = el("div"));
    const metrics = card("전송 바이트");
    metrics.append(v.metrics = el("div"));
    const cache = card("검증 캐시");
    const settings = el("form");
    v.limit = field(settings, "cache-max", "cache_max_bytes", "캐시 상한 (바이트, 빈 값은 제한 없음)", "", true);
    v.auto = field(settings, "auto-clean", "auto_cleanup","임대 없는 검증 사본 자동 정리","");
    v.auto.type = "checkbox";
    button(v, "save-cache", "캐시 설정 저장", () => api(v, "cache/settings", {auto_cleanup:v.auto.checked,cache_max_bytes: v.limit.value === "" ? null : Number(v.limit.value)}), settings);
    cache.append(v.cacheInfo = window.ClusterHelp.mark(el("p"), "cache-free"), settings, v.items = el("div"),v.evictions = el("div"));
    v.datasetResult = el("div");
    v.datasetResult.setAttribute("aria-live", "polite");
    cache.append(v.datasetResult);
    const provider = card("이 PC의 공급자");
    const config = el("form");
    v.host = field(config, "provider-host", "advertise_host", "다른 노드에 알릴 주소", "");
    v.bind = field(config, "provider-bind", "bind_host", "수신 주소", "");
    v.port = field(config, "provider-port", "port", "수신 포트", 8444, true);
    v.host.required = v.bind.required = v.port.required = true;
    v.port.max = "65535";
    button(v, "save-provider", "공급자 설정 저장", () => api(v, "provider", {advertise_host: v.host.value,
      bind_host: v.bind.value, port: Number(v.port.value)}), config);
    provider.append(v.providerInfo = window.ClusterHelp.mark(el("p"), "provider-state"), config, button(v, "stop-provider", "공급 중지", () => api(v, "provider", {enabled: false})));
    const content = el("div", null, "cluster-content");
    content.append(request, progress, metrics, cache, provider);
    root.replaceChildren(title, tabs, v.alert, content);
    async function poll() {
      if (view !== v) return;
      if (!document.hidden) await refresh(v);
      if (view === v) v.timer = setTimeout(poll, 3000);
    }
    poll();
  }
  window.ClusterTransfers = {open, leave};
})();
