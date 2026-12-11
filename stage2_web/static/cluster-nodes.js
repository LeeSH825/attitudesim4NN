(() => {
  "use strict";
  const container = document.getElementById("cluster-nodes");
  const menuLink = document.getElementById("cluster-link");
  const permissionNames = {"read": "읽기", "submit": "제출", "execute": "실행", "serve": "파일 제공", "admin": "관리"};
  const states = {pending: "승인 대기", online: "온라인", offline: "오프라인", revoked: "폐기",
    rejected: "가입 거절", approved: "승인", active: "등록됨", unconfigured: "미구성", initializing: "네트워크 구성 중"};
  const roles = {unconfigured: "미구성", coordinator: "조정자", agent: "에이전트"};
  const warnings = {invalid_witness: "폐기 통지의 원장 서명을 확인하지 못했습니다.",
    witness_ahead: "노드가 조정자보다 높은 원장 순번을 보고했습니다.",
    witness_conflict: "같은 원장 순번의 해시가 서로 다릅니다.", ledger_regressed: "조정자의 원장 순번이 저장된 증인보다 낮습니다."};
  const jobNames = {generate: "데이터 생성", generate_batch: "묶음 생성", train_single: "단일 학습", train_group: "그룹 학습",
    evaluate_valid: "이전 실행의 검증 기록", evaluate_model: "저장된 모델 평가", evaluate_test: "노드 TEST 평가"};
  let view = null;
  let csrf = "";

  function el(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
  }
  function section(title) {
    const card = el("section", undefined, "card cluster-card");
    card.append(el("h2", title));
    return card;
  }
  function field(form, key, name, label, type = "text", value = "", required = true) {
    const wrap = el("label", undefined, "field");
    const input = el("input");
    window.ClusterHelp.mark(input, key);
    Object.assign(input, {name, type, required, value});
    if (type === "password") input.autocomplete = "off";
    wrap.append(el("span", label), input);
    form.append(wrap);
    return input;
  }
  function button(key, text, action, className = "button secondary") {
    const control = el("button", text, className);
    window.ClusterHelp.mark(control, key);
    control.type = "button";
    control.addEventListener("click", () => perform(control, action));
    return control;
  }
  function message(node, text) {
    node.textContent = text || "";
    node.hidden = !text;
  }
  async function perform(control, action) {
    const target = view;
    if (!target || control.disabled) return;
    message(target.feedback, "");
    control.disabled = true;
    try {
      await action();
      if (view === target) await refresh(target);
    } catch (error) {
      if (view === target) message(target.feedback, error.message);
    } finally {
      control.disabled = false;
    }
  }
  function submit(form, key, title, run, disabled = false) {
    const control = el("button", title, "button");
    window.ClusterHelp.mark(control, key);
    control.disabled = disabled;
    control.type = "submit";
    form.append(control);
    form.addEventListener("submit", event => {
      event.preventDefault();
      perform(control, () => run(Object.fromEntries(new FormData(form))));
    });
  }
  async function request(name, body) {
    const options = {credentials: "same-origin", cache: "no-store", redirect: "error"};
    if (body !== undefined) {
      options.method = "POST";
      options.headers = {"Content-Type": "application/json"};
      if (csrf) options.headers["X-Orbit-CSRF"] = csrf;
      options.body = JSON.stringify(body);
    }
    const response = await fetch("/api/cluster/" + name, options);
    const data = await response.json();
    if (!response.ok) {
      if (data.reason === "operator_session_required" || data.reason === "csrf_failed") csrf = "";
      const fingerprint = data.received_fingerprint || data.ca_fingerprint;
      const detail = data.reason === "ca_fingerprint_mismatch" && fingerprint ? " 받은 지문 " + fingerprint : "";
      const error = new Error((data.error || "요청을 처리할 수 없습니다.") + detail);
      error.reason = data.reason;
      throw error;
    }
    return data;
  }
  async function login(code) {
    const raw = code.trim();
    const token = raw.includes("#cluster/login/") ? raw.split("#cluster/login/").pop() : raw;
    const result = await request("session", {code: token});
    csrf = result.csrf;
  }
  function loginCard() {
    const card = section("운영자 로그인");
    card.append(el("p", "로그인 파일의 주소를 붙여 넣으세요."));
    const form = el("form");
    const input = field(form, "login-code", "code", "일회용 로그인 주소 또는 코드", "password");
    submit(form, "login", "로그인", ({code}) => { input.value = ""; return login(code); });
    card.append(form);
    return card;
  }
  function createNetwork(disabled) {
    const create = section("네트워크 만들기");
    const form = el("form");
    field(form, "network-name", "name", "네트워크 이름");
    field(form, "pc-label", "label", "이 PC의 표시명");
    field(form, "advertise", "advertise_host", "광고 주소 (IP 또는 DNS)");
    field(form, "bind", "bind_host", "바인드 주소", "text", "127.0.0.1");
    const port = field(form, "control-port", "port", "제어 포트", "number", "8443");
    port.min = 0; port.max = 65535;
    submit(form, "create", "네트워크 만들기", data => request("network", {...data, port: Number(data.port)}), disabled);
    create.append(form);
    return create;
  }
  function setup(status) {
    const rejoining = !!status.node_id;
    const disabled = !!status.protection_warning;
    const join = section(rejoining ? "네트워크에 다시 참가" : "네트워크에 참가");
    const joinForm = el("form");
    field(joinForm, "pc-label", "label", "이 PC의 표시명");
    field(joinForm, "join-endpoint", "endpoint", "조정자 주소 (호스트:포트)");
    field(joinForm, "join-ca", "ca_fingerprint", "별도로 받은 CA SHA-256 지문");
    const code = field(joinForm, "join-code", "invite_code", "초대 코드", "password");
    submit(joinForm, rejoining ? "rejoin" : "join", "참가 요청", async data => {
      if (rejoining && !confirm("별도로 확인한 새 CA와 초대로 이 노드를 다시 등록할까요?")) return;
      await request(rejoining ? "rejoin" : "join", data);
      code.value = "";
    }, disabled);
    join.append(joinForm);
    if (status.network) return join;
    const panels = el("div", undefined, "cluster-columns");
    panels.append(createNetwork(disabled), join);
    return panels;
  }
  function date(value) {
    if (value == null) return "아직 없음";
    return new Date(typeof value === "number" ? value * 1000 : value).toLocaleString("ko-KR");
  }
  function invitation() {
    const card = section("일회용 초대");
    const form = el("form");
    field(form, "memo", "memo", "표시용 메모", "text", "", false);
    const ttl = field(form, "ttl", "ttl_s", "유효 시간 (초)", "number", "86400");
    ttl.min = 1; ttl.max = 604800;
    const result = el("div");
    submit(form, "issue", "초대 발급", async data => {
      const invite = await request("invite", {memo: data.memo, ttl_s: Number(data.ttl_s)});
      const code = el("code", invite.invite_code);
      code.dataset.secret = "invite";
      window.ClusterHelp.mark(code, "invited");
      result.replaceChildren(el("p", "이 화면에서만 확인할 수 있습니다. 만료 " + date(invite.expires_at)),
        code, button("copy-code", "코드 복사", () => navigator.clipboard.writeText(code.textContent), "mini-button"));
    });
    card.append(form, result);
    return card;
  }
  function permissionEditor(values) {
    const box = el("fieldset", undefined, "cluster-permissions");
    box.append(el("legend", "권한 선택"));
    for (const [name, label] of Object.entries(permissionNames)) {
      const item = el("label");
      const check = el("input");
      window.ClusterHelp.mark(check, name);
      Object.assign(check, {type: "checkbox", value: name, checked: values.includes(name)});
      item.append(check, document.createTextNode(label));
      box.append(item);
    }
    return box;
  }
  function selected(box) {
    return Array.from(box.querySelectorAll("input:checked"), input => input.value);
  }
  function pendingRow(record) {
    const row = el("article", undefined, "cluster-row");
    const permissions = permissionEditor([]);
    row.append(el("h3", record.label), window.ClusterHelp.mark(el("p", "공개 키 SHA-256 지문"), "join-fingerprint"), el("code", record.public_key_sha256), permissions,
      button("approve", "가입 승인", () => request("approve", {enrollment_id: record.enrollment_id, permissions: selected(permissions)})),
      button("reject", "가입 거절", () => request("reject", {enrollment_id: record.enrollment_id})));
    if (record.previous_node_id) {
      const previous = typeof record.previous_permissions === "string" ? JSON.parse(record.previous_permissions) : record.previous_permissions;
      row.append(window.ClusterHelp.mark(el("p","이전 권한 · " + ((previous || []).map(p => permissionNames[p] || p).join(" · ") || "없음")), "prior-permissions"),
        button("reuse", "기존 노드 " + (record.previous_label || "") + " · " + record.previous_node_id + " 재승인",
          () => request("approve",{enrollment_id:record.enrollment_id,permissions:selected(permissions),reuse_node_id:true})));
    }
    return row;
  }
  function details(rows) {
    const list = el("dl", undefined, "cluster-details");
    for (const [key, label, value] of rows) {
      if (value === null || value === undefined || value === "") continue;
      list.append(window.ClusterHelp.mark(el("dt", label), key), el("dd", String(value)));
    }
    return list;
  }
  function dataSize(bytes) {
    return bytes == null ? "미상" : (bytes / 1024 ** 3).toLocaleString("ko-KR", {maximumFractionDigits: 2}) + " GiB";
  }
  function describeNode(node) {
    const c = node.capabilities || {};
    const slot = key => c.slots?.[key] ? c.slots[key].used + " / " + c.slots[key].total : "미상";
    const referenceStates = {ready: "준비됨", missing: "누락", unknown: "확인 필요"};
    const ref = c.reference_data;
    const resources = c.resources;
    const waits = {target_resources: "계산 자원 부족", target_busy: "학습 큐 사용 중", target_training_unavailable: "학습 불가"};
    const training = c.training ? window.Stage9Training.errorText(c.training.reason) :
      c.job_kinds?.some(kind => kind === "train_single" || kind === "train_group") ? "준비됨" : null;
    const kinds = {generate: "생성", training: "학습", evaluation: "실험 평가", sensor_replay: "센서 재평가"};
    const waiting = resources?.waiting.map(item => {
      const holders = item.holders.map(h => (kinds[h.kind] || h.kind) + " " + h.local_id).join(", ");
      return (kinds[item.kind] || item.kind) + " " + item.local_id +
        " · 필요 CPU " + item.cpu_needed + "개, 메모리 " + item.memory_needed_mib +
        " MiB · 여유 CPU " + item.cpu_free + "개, 메모리 " + item.memory_free_mib +
        " MiB" + (holders ? " · 점유 작업 " + holders : "");
    });
    return details([
      ["node-id", "고정 노드 ID", node.node_id], ["connection", "연결 상태", states[node.state] || node.state],
      ["last-seen", "조정자 마지막 수신", date(node.last_seen)], ["permissions", "권한", node.permissions.map(p => permissionNames[p]).join(" · ") || "없음"],
      ["versions", "앱 · 프로토콜 버전", c.app_version ? c.app_version + " · v" + c.protocol_version : "미상"],
      ["job-kinds", "지원 작업", c.job_kinds?.map(k => jobNames[k] || k).join(" · ")],
      ["training-environment", "학습 실행 환경", training],
      ["generate-slots", "생성 슬롯 (사용 / 전체)", slot("generate")], ["train-slots", "학습 슬롯 (사용 / 전체)", slot("train")],
      ["eval-workers", "평가 워커 (사용 / 예약)", c.evaluation ? c.evaluation.used + " / " + c.evaluation.reserved : "미상"],
      ["cpu-budget", "CPU 예산 (예약 / 전체)", resources && resources.cpu_reserved + " / " + resources.cpu_total],
      ["memory-budget", "메모리 예산 (예약 / 전체)", resources && resources.memory_reserved_mib + " / " + resources.memory_total_mib + " MiB"],
      ["train-wait", "학습 수령 대기", waits[node.train_wait_reason]], ["resource-wait", "계산 자원 대기", waiting?.join(" · ")],
      ["cpu", "논리 CPU · 사용률", c.cpu_count ? c.cpu_count + "개 · " + c.cpu_percent + "%" : "미상"],
      ["ram", "사용 가능 메모리", dataSize(c.memory_available)], ["disk", "디스크 여유", dataSize(c.disk_free)],
      ["references", "참조 데이터", ref ? [referenceStates[ref.state] || ref.state, ref.reason].filter(Boolean).join(" · ") : "미상"],
      ...window.ClusterOperations.nodeRows(node),
      ["witness-seq", "보고한 원장 순번", node.witness_seq], ["witness-warning", "증인 경고", warnings[node.witness_warning] || node.witness_warning],
    ]);
  }
  function nodeRow(node, coordinator) {
    const row = el("article", undefined, "cluster-row");
    const info = el("div");
    row.append(el("h3", node.display_no + "번 · " + node.label), info);
    let controls;
    let lastPermissions;
    return {row, update(value) {
      if (!window.ClusterHelp.reading(info)) {
        info.replaceChildren(describeNode(value));
        if (value.duplicate_session) {
          info.append(el("p", "중복 실행 세션 감지 · " + date(value.last_session_conflict_at), "alert"));
          if (coordinator) info.append(button("clear-conflict", "경고 지우기", () => request("clear_session_warning", {node_id: node.node_id})));
        }
      }
      const permissions = JSON.stringify([value.permissions,value.admin_drain]);
      if (coordinator && value.state !== "revoked" && lastPermissions !== permissions) {
        controls?.remove();
        controls = el("div");
        const editor = permissionEditor(value.permissions);
        controls.append(button(value.admin_drain ? "admin-resume" : "admin-stop", value.admin_drain ? "관리자 접수 중지 해제" : "관리자 신규 접수 중지",
          () => request("drain",{node_id:node.node_id,enabled:!value.admin_drain})),editor, button("save-permissions", "권한 저장", () => request("permissions", {node_id: node.node_id, permissions: selected(editor)})));
        // Node 1 is the coordinator itself, and the coordinator refuses to revoke it.
        if (node.display_no !== 1) controls.append(button("revoke", "노드 폐기", async () => {
          if (window.confirm(node.label + " 노드의 모든 인증서를 폐기할까요?")) await request("revoke", {node_id: node.node_id});
        }));
        row.append(controls);
        lastPermissions = permissions;
      }
      if (value.state === "revoked") { controls?.remove(); lastPermissions = null; }
    }};
  }
  function syncRows(block, records, key, make) {
    const keep = new Set();
    for (const record of records) {
      const id = record[key];
      keep.add(id);
      let item = block.items.get(id);
      if (!item) {
        item = make(record);
        block.items.set(id, item);
        block.card.append(item.row);
      }
      item.update?.(record);
    }
    for (const [id, item] of block.items) {
      if (!keep.has(id)) { item.row.remove(); block.items.delete(id); }
    }
    block.empty.hidden = records.length > 0;
  }
  function listing(title, emptyText) {
    const card = section(title);
    const empty = el("p", emptyText);
    card.append(empty);
    return {card, empty, items: new Map()};
  }
  function build(target, status, mode) {
    const {content} = target;
    content.replaceChildren();
    if (mode === "off") { content.append(el("p", "분산 모드가 꺼져 있습니다.")); return; }
    if (mode === "source") return;
    if (mode === "login") { content.append(loginCard()); return; }
    const local = section("이 PC");
    target.identity = el("div");
    local.append(target.identity);
    content.append(local);
    if (status.execution_state === "blocked") return;
    if (status.node_id && !["revoked", "rejected"].includes(status.state)) {
      local.append(button("renew", "인증서 갱신", () => request("renew", {})));
    }
    if (status.network && status.role !== "unconfigured" && status.execution_state !== "clone_suspected"
        && !status.binding_confirmation_pending) {
      // Archives this PC's identity and network state, so it can create or join a network afresh.
      local.append(button("leave", "이 PC를 네트워크에서 빼기", async () => {
        const warning = status.role === "coordinator"
          ? "이 PC는 조정자입니다. 네트워크에서 빼면 이 네트워크가 없어지고, 다른 노드는 새 네트워크에 다시 참가해야 합니다. 계속할까요?"
          : "이 PC를 네트워크에서 뺄까요? 다시 쓰려면 초대를 받아 새로 참가해야 합니다.";
        const archive = "키와 네트워크 기록은 지우지 않고 보관 폴더로 옮깁니다. 다른 노드에서 가져온 묶음은 목록에서 빠지고, 가져온 모델은 남습니다. 정말 뺄까요?";
        if (!window.confirm(warning) || !window.confirm(archive)) return;
        try {
          await request("leave", {confirm: true});
        } catch (error) {
          const discard = "보고하지 못한 결과나 끝나지 않은 전송이 있습니다. 조정자에 연결할 수 없으면 끝나지 않습니다. 이것들을 버리고 뺄까요?";
          if (error.reason !== "leave_busy" || !window.confirm(discard)) throw error;
          await request("leave", {confirm: true, discard: true});
        }
      }));
    }
    if (status.execution_state === "clone_suspected" || status.binding_confirmation_pending) {
      window.ClusterJobs.cloneActions(local, request, button, status.binding_confirmation_pending);
      return;
    }
    if (status.execution_state === "waiting_previous_workers") {
      const jobs = el("a", "이전 워커 확인");
      jobs.href = "#cluster/jobs";
      local.append(jobs);
    }
    if (!status.network || status.state === "rejected") {
      content.append(setup(status));
      return;
    }
    if (status.role === "agent" && status.node_id) content.append(setup(status));
    if (status.role === "coordinator") {
      target.pending = listing("승인 대기", "승인 대기 중인 요청이 없습니다.");
      content.append(invitation(), target.pending.card);
    }
    target.nodes = listing("등록 노드", "표시할 노드가 없습니다.");
    content.append(target.nodes.card);
  }
  async function refresh(target) {
    const generation = ++target.generation;
    const current = () => view === target && generation === target.generation;
    try {
      const status = await request("status");
      if (!current()) return;
      menuLink.hidden = !status.enabled;
      let sessionError = "";
      if (!status.session) csrf = "";
      if (status.session && !csrf) {
        try {
          const session = await request("session");
          if (!current()) return;
          csrf = session.csrf;
        } catch (error) {
          if (!current()) return;
          sessionError = error.message;
        }
      }
      const mode = !status.enabled ? "off" : status.key_dir_notice ? "source" : (!status.session || !csrf) ? "login" : "nodes";
      const layout = [mode, status.role, status.network, !!status.protection_warning, status.execution_state, !!status.node_id, status.state === "revoked", status.state === "rejected"].join("/");
      if (layout !== target.layout) {
        target.layout = layout;
        target.pending = target.nodes = target.identity = null;
        build(target, status, mode);
      }
      message(target.warning, [status.key_dir_notice, status.protection_warning, sessionError, status.error, warnings[status.witness_warning] || status.witness_warning].filter(Boolean).join(" · "));
      if (mode !== "nodes") return;
      window.ClusterHelp.refreshContents(target.identity, details([
        ["role", "역할", roles[status.role] || status.role], ["name", "네트워크 이름", status.name],
        ...(status.role === "coordinator" ? [["coordinator", "이 PC의 조정자 주소", status.endpoint]] : []),
        ["ca", "CA SHA-256 지문", status.ca_fingerprint],
        ["local-state", "이 PC의 상태", states[status.state] || status.state], ["local-id", "이 PC의 노드 ID", status.node_id],
        ["public-key", "가입 공개 키 SHA-256 지문", status.public_key_sha256],
        ["state-path", "클러스터 상태 경로", status.state_dir], ["key-path", "개인 키 폴더", status.key_dir],
      ]));
      if (!status.network || status.execution_state === "blocked") return;
      await window.ClusterOperations.refresh(target,status,{el,section,details,button,request},current);
      if (!current()) return;
      if (target.pending) {
        const {enrollments} = await request("enrollments");
        if (!current()) return;
        syncRows(target.pending, enrollments, "enrollment_id", r => ({row: pendingRow(r)}));
      }
      if (target.nodes) {
        const readable = status.role === "coordinator" || (status.state !== "revoked" && status.permissions?.includes("read"));
        target.nodes.card.hidden = !readable;
        if (readable) {
          const {nodes} = await request("nodes");
          if (current()) syncRows(target.nodes, nodes, "node_id", r => nodeRow(r, status.role === "coordinator"));
        }
      }
    } catch (error) {
      if (current()) message(target.warning, error.message);
    }
  }
  function leave() {
    if (!view) return;
    clearTimeout(view.timer);
    view = null;
    container.replaceChildren();
  }
  async function open(mode, id) {
    if (mode === "login") history.replaceState(history.state, "", "#cluster");
    leave();
    const title = el("h1", "노드 네트워크");
    title.id = "cluster-title";
    const tabs = el("nav", undefined, "generation-modes");
    tabs.setAttribute("aria-label", "노드 네트워크");
    const tab = el("a", "노드");
    tab.href = "#cluster";
    tab.setAttribute("aria-current", "page");
    const catalog = el("a", "공유 목록");
    catalog.href = "#cluster/catalog";
    const transfers = el("a", "전송");
    transfers.href = "#cluster/transfers";
    const jobs = el("a", "작업");
    jobs.href = "#cluster/jobs";
    tabs.append(tab, catalog, jobs, transfers);
    const warning = el("p", "", "alert");
    const feedback = el("p", "", "alert");
    for (const item of [warning, feedback]) { item.hidden = true; item.setAttribute("role", "alert"); }
    const content = el("div", undefined, "cluster-content");
    container.replaceChildren(title, tabs, warning, feedback, content);
    const target = {warning, feedback, content, generation: 0};
    view = target;
    if (mode === "login" && id) {
      try { await login(id); } catch (error) { message(feedback, error.message); }
    }
    async function poll() {
      if (view !== target) return;
      if (!document.hidden) await refresh(target);
      if (view === target) target.timer = setTimeout(poll, 3500);
    }
    await poll();
  }
  const initialStatus = request("status").then(status => { menuLink.hidden = !status.enabled; return status; }).catch(() => null);
  window.ClusterNodes = {open, leave, initialStatus};
})();
