(() => {
  "use strict";
  const container = document.getElementById("cluster-nodes");
  const kinds = {dataset: "데이터셋", collection: "묶음 버전", training_result: "학습 결과",
    test_windows: "TEST 창", test_evaluation_result: "TEST 결과", test_evaluation: "TEST 결과",
    test_evaluation_arrays: "TEST 그래프 자료", test_arrays: "TEST 그래프 자료", original_copy: "원본 사본",
    evaluation_result: "평가 결과", evaluation: "평가", training_curve: "학습 곡선", generation_result: "생성 결과", trajectory: "궤적", training: "학습 이력", generation: "생성 이력"};
  const scopes = {generation: "웹 생성", project_dataset: "프로젝트 데이터", sample_dataset: "예제 데이터",
    collection: "묶음 버전", training: "웹 학습", stage9_model: "기존 모델"};
  const states = {queued: "대기", running: "진행 중", done: "완료", failed: "실패", cancelled: "취소",
    online: "온라인", offline: "오프라인", revoked: "폐기", confirmed: "확인됨", read_failed: "읽기 실패",
    hashing: "해시 계산 중", absent: "부재 확인", READY: "준비됨", available: "발견됨", unknown: "미상"};
  const reasons = {provenance_missing: "출처 없음", provenance_conflict: "출처 상충", collection_only: "묶음에서만 사용",
    not_ready: "준비 중", missing_input: "입력 누락", source_mismatch: "원천 해시 불일치",
    missing_dependency: "의존 자산 누락", unsupported_path: "지원하지 않는 경로", invalid_model: "모델 검증 실패",
    metadata_too_large: "메타데이터 크기 한도 초과", read_failed: "읽기 실패",
    limit_exceeded: "전송 크기 한도 초과", unsupported_original: "원본 실행 폴더가 없는 자료"};
  let view;
  function el(tag, value, className) {
    const out = document.createElement(tag);
    if (value != null) out.textContent = value;
    if (className) out.className = className;
    return out;
  }
  function card(title) {
    const out = el("section", null, "cluster-card card");
    out.append(el("h2", title));
    return out;
  }
  function link(label, route) {
    const a = el("a", label);
    a.href = route;
    return a;
  }
  function button(key, label, fn) {
    const b = el("button", label, "button secondary");
    window.ClusterHelp.mark(b, key);
    b.type = "button";
    b.onclick = async () => {
      b.disabled = true;
      try { await fn(); } catch (e) { if (view) view.alert.textContent = e.message; }
      finally { b.disabled = false; }
    };
    return b;
  }
  async function request(v, route, body) {
    const options = {signal: v.abort.signal, cache: "no-store", credentials: "same-origin", redirect: "error"};
    if (body !== undefined) Object.assign(options, {method: "POST", body: JSON.stringify(body),
      headers: {"Content-Type": "application/json", "X-Orbit-CSRF": v.csrf}});
    const res = await fetch("/api/cluster/" + route, options);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "목록을 읽을 수 없습니다.");
    return data;
  }
  function field(form, label, input) {
    const wrap = el("label", null, "field");
    wrap.append(el("span", label), input);
    form.append(wrap);
    return input;
  }
  function options(select, values) {
    const prior = select.value;
    select.replaceChildren();
    for (const [value, label] of [["", "전체"], ...Object.entries(values)]) {
      const option = el("option", label);
      option.value = value;
      select.append(option);
    }
    select.value = prior;
  }
  const date = x => x == null ? "미상" : new Date(typeof x === "number" ? x * 1000 : x).toLocaleString("ko-KR");
  const nodeName = (v, id) => v.nodes.get(id)?.label || id;
  function origin(v, alias) {
    const id = encodeURIComponent(alias.local_id);
    const label = nodeName(v, alias.origin_node_id) + " · " + alias.local_id;
    if (alias.origin_node_id !== v.self) return el("span", label);
    let route;
    if (alias.kind === "dataset") route = "#filter/" + id;
    if (alias.kind === "collection") route = "#collections/version/" + id;
    if (alias.kind === "generation") route = "#history/" + id;
    if (alias.kind === "trajectory") route = "#workspace/orbit";
    if (alias.kind === "training") {
      if (alias.group_id || alias.children) route = "#filters/group/" + encodeURIComponent(alias.group_id || alias.local_id);
      else if (alias.input?.kind === "dataset") route = "#filter/" + encodeURIComponent(alias.input.id);
      else if (alias.input?.kind === "collection") route = "#filter/collection/" + encodeURIComponent(alias.input.id);
      else route = "#filter";
    }
    return route ? link(label, route) : el("span", label);
  }
  function showDetails(row, alias) {
    for (const [key, label] of [["files", "관련 파일"], ["unverified_files", "원천 검증 불가 파일"]]) {
      const paths = alias[key];
      if (!paths?.length) continue;
      const remaining = (alias[key + "_total"] ?? paths.length) - paths.length;
      row.append(el("p", label + " · " + paths.join(", ") + (remaining > 0 ? " 외 " + remaining + "개" : "")));
    }
    for (const m of alias.members || []) row.append(el("p", ["멤버", m.local_id, states[m.status] || m.status,
      reasons[m.reason] || m.reason, m.last_success_at == null ? "" : "마지막 성공 " + date(m.last_success_at)]
      .filter((part, i, all) => part && all.indexOf(part) === i).join(" · ")));
  }
  function showAsset(v, value) {
    const row = el("article", null, "cluster-row");
    row.append(window.ClusterHelp.mark(el("h3", value.aliases.map(a => a.display_name).filter((n, i, all) => all.indexOf(n) === i).join(" · ")), "catalog-asset"),
      el("p", [kinds[value.kind], value.schema, value.bytes.toLocaleString("ko-KR") + " 바이트",
        value.file_count + "개 파일"].join(" · ")));
    const hash = el("code", value.asset_id.slice(0, 16));
    hash.title = value.asset_id;
    row.append(hash, button("copy-id", "전체 ID 복사", () => navigator.clipboard.writeText(value.asset_id)));
    row.append(el("p", "학습 입력 가능 " + (value.usable_for_training ? "예" : "아니요") +
      " · 다운로드 가능 " + (value.downloadable ? "예" : "아니요")));
    if (value.restrictions.length) row.append(el("p", "새 묶음 구성 제한 · " + value.restrictions.map(x => reasons[x] || x).join(", ")));
    for (const a of value.aliases) {
      const p = el("p", "원본 ");
      p.append(origin(v, a), el("span", " · 버전 " + a.revision + " · " + (states[a.status] || a.status)));
      row.append(p);
      showDetails(row, a);
    }
    if (v.supportsEvaluation && value.kind === "training_result") {
      const alias = value.aliases.find(a => a.kind === "training" && a.origin_node_id === v.self)
        || value.aliases.find(a => a.kind === "training");
      if (alias) window.ModelEvaluation.actions(row, [{asset:value.asset_id, origin:alias.origin_node_id, label:alias.display_name,
        run:alias.scope === "training" && alias.origin_node_id === v.self ? "web_stage9/" + alias.local_id : null,
        summary:alias.summary, settings:alias.summary, gracefo:alias.summary?.gracefo}]);
    }
    for (const r of value.replicas) row.append(el("p", [nodeName(v, r.node_id), states[r.node_state], states[r.availability],
      "검증 " + date(r.verified_at), "마지막 성공 " + date(r.last_success_at), "마지막 관측 " + date(r.last_seen), r.error].filter(Boolean).join(" · ")));
    return row;
  }
  function showRecord(v, a) {
    const row = el("article", null, "cluster-row");
    row.append(window.ClusterHelp.mark(el("h3", a.display_name), "catalog-record"), origin(v, a), el("p", [kinds[a.kind], states[a.status] || a.status,
      reasons[a.reason] || a.reason, a.via === "collection" ? "묶음 멤버" : "", a.error].filter(Boolean).join(" · ")));
    if (a.kind === "training") {
      const sensors = a.methods?.length ? a.methods.some(method => method !== "c3")
        : a.method !== "c3" && a.mode !== "raw" && a.sensor_nn !== false;
      row.append(el("p", "학습 옵션 · " + window.Stage9Training.sensorStartLabel(a, sensors)));
      if (a.origin_node_id === v.self && a.scope === "training" && !a.children) {
        row.append(link("로컬 작업 기록", "/api/stage9/jobs/" + encodeURIComponent(a.local_id)));
      }
    }
    for (const [label, val] of [["방법", a.method || a.mode], ["입력", a.input?.label], ["프로파일", a.profile],
      ["검증 지표", a.metrics], ["최근 로그", a.last_record], ["결과 자산", a.result_asset_id]]) {
      if (val != null) row.append(el("p", label + " · " + (typeof val === "object" ? JSON.stringify(val) : val)));
    }
    showDetails(row, a);
    return row;
  }
  async function loadCatalog(v) {
    const version = ++v.version;
    const f = v.fields;
    const q = new URLSearchParams({limit: "100"});
    for (const k of ["kind", "node", "origin"]) if (f[k].value) q.set(k, f[k].value);
    const prefix = f.hash.value.trim().toLowerCase();
    const since = f.since.value ? new Date(f.since.value).getTime() / 1000 : null;
    const selected = f.status.value;
    const matches = (hash, statuses, times) => (!prefix || (hash || "").startsWith(prefix)) &&
      (!selected || statuses.includes(selected)) && (since == null || times.some(t => t != null && t >= since));
    const rows = document.createDocumentFragment();
    do {
      const page = await request(v, "catalog?" + q);
      if (view !== v || version !== v.version) return;
      v.nodes = new Map(page.nodes.map(n => [n.node_id, n]));
      const labels = Object.fromEntries(page.nodes.map(n => [n.node_id, n.display_no + "번 · " + n.label]));
      options(f.node, labels);
      options(f.origin, labels);
      for (const a of page.assets) {
        if (matches(a.asset_id, [...a.aliases.map(x => x.status), ...a.replicas.flatMap(r => [r.node_state, r.availability])],
          a.replicas.map(r => r.verified_at))) rows.append(showAsset(v, a));
      }
      for (const a of [...page.histories, ...page.items]) {
        if (matches(a.result_asset_id, [a.status, a.availability, v.nodes.get(a.origin_node_id)?.state], [a.observed_at])) rows.append(showRecord(v, a));
      }
      if (!page.next_cursor) break;
      q.set("cursor", page.next_cursor);
    } while (view === v);
    if (!rows.childNodes.length) rows.append(el("p", "조건에 맞는 공유 항목이 없습니다."));
    window.ClusterHelp.refreshContents(v.rows, rows);
  }
  function renderShares(v, data) {
    if (window.ClusterHelp.reading(v.choices) || v.dirty || v.shareSignature === JSON.stringify(data)) return;
    v.shareSignature = JSON.stringify(data);
    v.choices.replaceChildren();
    v.selection = new Map(data.selected.map(x => [JSON.stringify([x.scope, x.local_id ?? null]), x.enabled !== false]));
    for (const [scope, label] of Object.entries(scopes)) {
      const block = el("fieldset", null, "cluster-permissions");
      block.append(el("legend", label));
      const inputs = [];
      const key = id => JSON.stringify([scope, id]);
      const effective = id => v.selection.get(key(id)) ?? v.selection.get(key(null)) ?? false;
      function add(id, text) {
        const cb = el("input");
        window.ClusterHelp.mark(cb, id === null ? "share-all" : "share-one");
        cb.type = "checkbox";
        cb.checked = effective(id);
        const wrap = el("label");
        wrap.append(cb, el("span", text));
        block.append(wrap);
        cb.onchange = () => {
          v.dirty = true;
          ++v.edits;
          if (id === null) {
            if (cb.checked) v.selection.set(key(null), true); else v.selection.delete(key(null));
            for (const item of inputs) {
              v.selection.delete(key(item.id));
              item.cb.checked = cb.checked;
            }
          } else if (cb.checked === effective(null)) v.selection.delete(key(id));
          else v.selection.set(key(id), cb.checked);
        };
        if (id !== null) inputs.push({id, cb});
      }
      add(null, "이 종류 전체");
      const candidates = new Map(data.candidates.filter(c => c.scope === scope).map(c => [c.local_id, c]));
      for (const x of data.selected.filter(c => c.scope === scope && c.local_id)) {
        if (!candidates.has(x.local_id)) candidates.set(x.local_id, {local_id: x.local_id, status: "unknown"});
      }
      for (const x of candidates.values()) {
        add(x.local_id, [x.display_name, x.local_id, states[x.status] || x.status].filter(Boolean).join(" · "));
      }
      v.choices.append(block);
    }
  }
  async function refresh(v) {
    const status = await request(v, "status");
    if (view !== v) return;
    if (status.enabled && !status.network) {
      v.main.hidden = true;
      window.ClusterHelp.networkNotice(v.alert);
      return;
    }
    if (!status.enabled || !status.session) {
      v.main.hidden = true;
      v.alert.replaceChildren(el("span", status.enabled ? "공유 목록을 보려면 운영자 로그인이 필요합니다. " : "분산 모드가 꺼져 있습니다. "));
      if (status.enabled) v.alert.append(link("노드에서 로그인", "#cluster"));
      return;
    }
    const supportsEvaluation = status.evaluation_version === 1;
    if (v.supportsEvaluation !== supportsEvaluation) {
      v.supportsEvaluation = supportsEvaluation;
      options(v.fields.kind, Object.fromEntries(Object.entries(kinds).filter(([kind]) =>
        !["evaluation", "test_evaluation", "test_arrays"].includes(kind) && (supportsEvaluation || kind !== "evaluation_result"))));
      if (!v.fields.kind.value) v.fields.kind.value = "";
    }
    v.self = status.node_id;
    v.csrf = (await request(v, "session")).csrf;
    const [shares, state] = await Promise.all([request(v, "shares"), request(v, "inventory")]);
    if (view !== v) return;
    renderShares(v, shares);
    v.main.hidden = false;
    v.state.textContent = ["세대 " + state.epoch, "변경 순번 " + state.seq + " · 조정자 확인 " + state.acked_seq,
      "해시 대기 " + state.hash_pending + " · 진행 " + state.hash_active,
      "전체 스캔 " + date(state.last_scan), "스냅샷 " + date(state.last_snapshot),
      state.sync_error ? "동기화 오류 " + state.sync_error : ""].filter(Boolean).join(" / ");
    v.scopeState.replaceChildren(...state.scopes.map(s => el("p", [scopes[s.scope], states[s.status] || s.status, s.error].filter(Boolean).join(" · "))));
    await loadCatalog(v);
    if (view === v) v.alert.textContent = "";
  }
  function leave() {
    if (!view) return;
    clearTimeout(view.timer);
    view.abort.abort();
    view = null;
    container.replaceChildren();
  }
  function open() {
    leave();
    const v = {abort: new AbortController(), version: 0, edits: 0, fields: {}};
    view = v;
    const title = el("h1", "노드 네트워크");
    title.id = "cluster-title";
    const tabs = el("nav", null, "generation-modes");
    const tab = link("공유 목록", "#cluster/catalog");
    tab.setAttribute("aria-current", "page");
    tabs.append(link("노드", "#cluster"), tab, link("작업", "#cluster/jobs"), link("전송", "#cluster/transfers"));
    v.alert = el("p");
    v.alert.setAttribute("role", "status");
    v.main = el("div", null, "cluster-content");
    v.main.hidden = true;
    const catalog = card("공유 목록");
    const filters = el("div", null, "cluster-columns");
    for (const [key, help, label, choices] of [["kind", "catalog-kind", "종류", kinds], ["node", "catalog-node", "보유 노드", {}], ["origin", "catalog-origin", "원본 노드", {}],
      ["status", "catalog-state", "상태", states], ["hash", "catalog-hash", "자산 ID 접두사"], ["since", "catalog-time", "확인 시각 이후"]]) {
      const input = field(filters, label, el(choices ? "select" : "input"));
      window.ClusterHelp.mark(input, help);
      if (choices) options(input, choices);
      if (key === "since") input.type = "datetime-local";
      v.fields[key] = input;
      input.onchange = () => loadCatalog(v).catch(e => { if (view === v) v.alert.textContent = e.message; });
    }
    v.rows = el("div");
    catalog.append(filters, v.rows);
    const local = card("이 PC의 공유 범위");
    v.choices = el("div");
    v.state = window.ClusterHelp.mark(el("p"), "inventory-state");
    v.scopeState = el("div");
    local.append(v.choices, button("share-save", "선택 저장", async () => {
      const edits = v.edits;
      const selected = [...v.selection].map(([key, enabled]) => {
        const [scope, local_id] = JSON.parse(key);
        return {scope, local_id, enabled};
      });
      await request(v, "shares", {selected});
      if (v.edits === edits) v.dirty = false;
      v.shareSignature = null;
      await refresh(v);
    }), button("rescan", "다시 스캔", async () => { await request(v, "rescan", {}); await refresh(v); }), v.state, v.scopeState);
    v.main.append(catalog, local);
    container.replaceChildren(title, tabs, v.alert, v.main);
    async function poll() {
      try { if (!document.hidden) await refresh(v); }
      catch (e) { if (view === v) { v.rows.replaceChildren(); v.alert.textContent = e.message; } }
      if (view === v) v.timer = setTimeout(poll, 4000);
    }
    poll();
  }
  window.ClusterCatalog = {open, leave};
})();
