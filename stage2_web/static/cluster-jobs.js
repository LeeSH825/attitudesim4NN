(() => {
  "use strict";
  const root = document.getElementById("cluster-nodes");
  const labels = {
    generate:"생성", generate_batch:"묶음 생성", collection:"묶음 작업", target_no_collection:"원격 묶음 미지원", generation_failed:"생성 실패", queued:"배정 대기", preparing:"준비 중", running:"실행 중", publishing:"결과 게시 중",
    failed:"실패", cancelled:"취소", succeeded:"완료", unknown:"미확정", abandoned:"포기한 시도",
    waiting_claim:"대상 노드의 수령 대기", target_offline:"대상 오프라인", target_busy:"대상 작업 슬롯 사용 중", target_resources:"대상 계산 자원 부족",
    evaluate_model:"저장된 모델 평가", train_single:"단일 필터 학습", train_group:"여러 필터 학습", training_queue:"앞선 로컬 학습 대기",
    training_failed:"학습 실패", training_unavailable:"학습 실행 환경을 사용할 수 없습니다.",
    target_training_unavailable:"대상 노드에서 학습을 실행할 수 없습니다.", training_check:"학습 실행 환경 확인 중",
    unsupported_spec:"이 노드에서 실행할 수 없는 작업 명세입니다.",
    resource_wait:"계산 자원 대기", resource_exceeds_budget:"노드 자원 예산 초과", done:"완료",
    target_draining:"대상이 신규 작업 접수를 중지했습니다", target_not_permitted:"대상에 실행 권한 없음", target_incompatible:"대상 버전 또는 작업 종류 비호환",
    target_no_test_evaluation:"TEST 평가 미지원", target_no_evaluation:"이 노드는 학습 뒤 평가를 지원하지 않습니다", target_session_conflict:"대상 실행 세션 충돌", delivered:"수령 확인 대기", input_check:"입력 확인",
    input_transfer:"입력 전송", local_queue:"로컬 큐 대기", blocked:"차단", open:"열림", reconciling:"기록 대조 중",
    waiting_previous_workers:"이전 워커 종료 대기", clone_suspected:"상태 폴더 복제 의심", no_provider:"공급 노드 대기",
    reference_data_missing:"참조 자료 누락", reference_mismatch:"참조 파일 불일치", config_mismatch:"설정 불일치",
    interrupted:"실행 중단", accepted:"수령 확인", registered:"로컬 등록", stale:"지난 시도", reserved:"예약 완료"
  };
  let view;
  const label = value => labels[value] || value || "—";
  function el(tag, text, cls) {
    const n = document.createElement(tag);
    if (text != null) n.textContent = text;
    if (cls) n.className = cls;
    return n;
  }
  function link(text, href) {
    const a = el("a", text);
    a.href = href;
    return a;
  }
  function card(title) {
    const c = el("section", null, "card cluster-card");
    c.append(el("h2", title)); return c;
  }
  function line(parent, key, title, value) {
    parent.append(window.ClusterHelp.mark(el("p", title + " · " + (value ?? "—")), key));
  }
  async function api(v, path, body) {
    const options = {signal:v.abort.signal, credentials:"same-origin", cache:"no-store", redirect:"error"};
    if (body !== undefined) Object.assign(options, {method:"POST",
      headers:{"Content-Type":"application/json","X-Orbit-CSRF":v.csrf},body:JSON.stringify(body)});
    const res = await fetch("/api/cluster/" + path, options);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "작업 정보를 읽을 수 없습니다.");
    return data;
  }
  function button(key, title, fn) {
    const b = el("button", title, "mini-button"), v = view;
    window.ClusterHelp.mark(b, key);
    b.type = "button";
    b.onclick = async () => {
      b.disabled = true;
      try { await fn(); if (view === v) await refresh(v); }
      catch (e) { if (view === v) v.warning.textContent = e.message; }
      finally { b.disabled = false; }
    };
    return b;
  }
  function cloneActions(parent, request, control, pending = false) {
    if (pending) {
      parent.append(el("p","조정자가 이 설치의 실행 세션을 확인하기를 기다리고 있습니다."),
        control("new-identity", "새 노드로 재가입", () => {
          if (confirm("현재 신원을 보관하고 새 초대로 가입할까요?")) return request("clone/rejoin",{});
        }));
      return;
    }
    parent.append(el("p","이 노드 상태 폴더가 다른 PC 또는 다른 위치에서 복사되었습니다. 원래 PC를 확인한 뒤 이 PC는 새 노드로 등록하세요."),
      control("new-identity", "새 노드로 재가입", () => {
        if (confirm("현재 신원을 보관하고 새 초대로 가입할까요?")) return request("clone/rejoin",{});
      }), control("original", "옮긴 원래 노드로 확인", () => {
        if (confirm("원래 노드를 옮긴 것이 맞습니까?")) return request("clone/confirm-original",{});
      }));
  }
  function local(v, data) {
    const section = card("이 노드의 실행 상태");
    line(section,"queue", "큐",label(data.state));
    if (data.error) section.append(el("p",data.error,"alert"));
    if (data.state === "clone_suspected" || data.binding_confirmation_pending) {
      cloneActions(section,(p,b) => api(v,p,b),button,data.binding_confirmation_pending);
    }
    for (const w of data.previous_workers || []) {
      const owned = w.ownership === "owned_previous";
      line(section,owned ? "worker" : "unowned", owned ? "이전 워커" : "소유 미확인", [w.pid,w.kind,w.record_id].filter(Boolean).join(" · "));
      if (owned) section.append(button("terminate", "이전 워커 종료", () => {
        if (confirm("이전 워커를 종료할까요?")) return api(v,"previous-workers/terminate",{pid:w.pid});
      }));
    }
    for (const r of data.inbox) line(section,"inbox",r.local_id,[r.state,r.phase,r.reason].filter(Boolean).map(label).join(" · "));
    v.local.replaceChildren(section);
  }
  function listing(jobs) {
    const section = card("분산 작업");
    if (!jobs.length) { section.append(el("p","접수한 작업이 없습니다.")); return section; }
    const t = el("table"), h = t.createTHead().insertRow(), body = t.createTBody();
    const columns = [
      ["job-id", "작업 ID"], ["job-kind", "종류"], ["issuer", "제출 노드"],
      ["target", "대상 노드"], ["job-state", "상태"], ["wait", "대기 원인"],
      ["attempt", "시도"],
    ];
    for (const [key, name] of columns) h.append(window.ClusterHelp.mark(el("th", name), key));
    for (const j of jobs) {
      const tr = body.insertRow();
      tr.insertCell().append(link(j.job_id.slice(0,12),"#cluster/jobs/" + j.job_id));
      for (const value of [label(j.kind),j.issuer_node_id,j.target_node_id,label(j.status),label(j.wait_reason),j.current_attempt]) {
        tr.insertCell().textContent = value;
      }
    }
    section.append(t); return section;
  }
  function trainingRows(part, job, attempt, self) {
    const result = attempt.result || {};
    const events = attempt.number === job.current_attempt ? job.events : [];
    const summary = [...events].reverse().find(e => e.summary?.children || e.summary?.training)?.summary || {};
    const progress = summary.children || [];
    const single = job.kind !== "train_group";
    const methods = {c2:"C2 · 센서 NN + MEKF", c3:"C3 · 원시 센서 + Split", c4:"C4 · 센서 고정 + Split",
      c5:"C5 · 센서 고정 + Split FiLM", c6:"C6 · 센서 연계 + Split", c7:"C7 · 센서 연계 + Split FiLM"};
    const settings = job.spec.params.training || {};
    const method = {sensor:"c2", raw:"c3", frozen:settings.features ? "c5" : "c4",
      joint:settings.features ? "c7" : "c6"}[settings.mode];
    const rows = single ? [{...summary.training, ...result.run, local_id:attempt.local_id}]
      : (result.children || progress).map(r => ({...progress.find(p => p.local_id === r.local_id), ...r}));
    if (!rows.length) return;
    const table = el("table"), header = table.createTHead().insertRow(), body = table.createTBody();
    const columns = [
      ["method", "방법"], ["dependency", "의존 전용"], ["parent", "부모"],
      ["job-state", "상태"], ["steps", "스텝 / 라운드"],
      ["chosen", "선택 스텝 / 라운드"], ["weights", "체크포인트 SHA"], ["result-id", "결과 자산 ID"],
      ["error", "오류"],
    ];
    const showTest = rows.some(r => r.test || r.test_total != null || (r.result_asset_id && job.spec.inputs?.test_windows));
    const localTest = showTest && window.ModelEvaluation.tableTests(attempt.node_id, self, attempt.local_id);
    if (showTest) columns.push(["progress","TEST 평가"]);
    for (const [key, name] of columns) header.append(window.ClusterHelp.mark(el("th", name), key));
    const titles = window.Stage9Training.trainingRowLabels(rows, settings, r => methods[r.method || method] || "저장된 모델");
    for (const [index, r] of rows.entries()) {
      const row = body.insertRow();
      for (const value of [titles[index], r.dependency_only ? "예" : "—",
                           r.depends_on, label(r.status || attempt.state), r.round ?? r.pretrain_step ?? r.rounds,
                           r.selected_round ?? r.selected_step,
                           r.checkpoint_sha256?.slice(0,16), r.result_asset_id, window.Stage9Training.errorText(r.error)]) {
        row.insertCell().textContent = value ?? "—";
      }
      if (showTest) window.ModelEvaluation.testStatus(row.insertCell(), r, localTest);
    }
    part.append(table);
  }
  function detail(v, j) {
    const part = card(j.spec.params.name || "작업 상세");
    line(part,"job-id", "작업 ID",j.job_id);
    line(part,"request-hash", "요청 해시",j.request_sha256);
    part.append(window.ClusterHelp.mark(link("결과 열기","#cluster/jobs/" + j.job_id + "/result"), "open-result"));
    window.ClusterResults?.locationInfo(part,j);
    if (j.wait_reason) line(part,"wait", "대기 원인",label(j.wait_reason));
    if (j.kind === "generate") line(part,"orbit", "궤도 · 기간",label(j.spec.params.document.orbit_source) + " · " + j.spec.params.document.duration_s + "초");
    if (j.kind === "generate_batch") {
      const r = j.spec.params.request, done = j.summary?.batch;
      line(part,"orbit", "궤도 · 기간",label(r.base_config.orbit_source) + " · " + r.duration_s + "초");
      line(part,"batch-runs", "실행 수",`${Number(j.spec.params.total_runs).toLocaleString("ko-KR")}개 (시나리오 ${r.count}개 × 반복 ${r.replicas}회)`
        + (done ? ` · 완료 ${done.done.toLocaleString("ko-KR")} · 실패 ${done.failed.toLocaleString("ko-KR")}` : ""));
    }
    if (j.kind === "train_single" || j.kind === "train_group") {
      const {training, methods} = j.spec.params;
      const sensors = methods ? methods.some(method => method !== "c3") : training.mode !== "raw";
      line(part, "training-options", "학습 옵션", window.Stage9Training.optionLabel(training, true, sensors));
      if (methods && training.filter_variants) {
        part.append(el("h3", "같은 센서를 쓰는 필터 조합"));
        const variants = el("ol");
        for (const v of training.filter_variants) variants.append(el("li", window.Stage9Training.variantLabel(v)));
        part.append(variants);
      }
    }
    line(part,"job-state", "상태",j.cancel_requested ? "취소 확인 중" : label(j.status));
    for (const a of j.attempts) {
      const row = el("article",null,"cluster-row");
      row.append(el("h3","시도 " + a.number));
      line(row,"attempt-id", "시도 ID",a.attempt_id);
      line(row,"fence", "노드 · fence",a.node_id + " · " + a.fence);
      line(row,"phase", "상태 · 단계",[a.state,a.phase].filter(Boolean).map(label).join(" · "));
      line(row,"lease", "임대 만료",new Date(a.lease_until * 1000).toLocaleString("ko-KR"));
      line(row,"run-id", "로컬 ID",a.local_id);
      const cause = a.cause || (a.number === j.current_attempt && a.state === "failed" && j.summary?.cause);
      const failure = a.summary?.error || (a.number === j.current_attempt && a.state === "failed" && j.summary?.error);
      line(row,"progress", "진행률 · 이유",[a.progress == null ? "" : a.progress + "%", a.reason && label(a.reason),
        cause && window.Stage9Training.errorText(cause), failure && window.Stage9Training.errorText(failure)].filter(Boolean).join(" · "));
      if (a.result) {
        line(row,"result-location", "결과 위치",a.result.node_id + " · " + a.result.local_id);
        const kinds = {model:"선택 모델", source:"학습 입력", test_windows:"TEST 창", generation_result:"생성 결과",dataset:"데이터셋",trajectory:"외부 궤적",collection:"데이터셋 묶음",original_copy:"원본 사본"};
        for (const [kind,id] of Object.entries(a.result.assets || {})) line(row,"attempt-asset",kinds[kind] || kind,id);
        if (a.result.assets_reason === "inventory_pending") line(row,"published", "공유 목록","게시 확인 대기");
      }
      if (!["generate","generate_batch","collection"].includes(j.kind)) trainingRows(row,j,a,v.self);
      part.append(row);
    }
    const stop = button("cancel-job", "취소", () => api(v,"jobs/" + j.job_id + "/cancel",{}));
    stop.disabled = !(["queued","preparing"].includes(j.status) || (j.kind !== "generate" && j.status === "running")) || j.cancel_requested;
    part.append(stop);
    if (j.kind === "generate" && ["running","publishing"].includes(j.status)) part.append(el("span"," 실행 중인 생성은 취소할 수 없습니다."));
    if (["failed","cancelled","unknown"].includes(j.status)) {
      const check = el("input");
      if (j.status === "unknown") {
        window.ClusterHelp.mark(check, "confirm-ended");
        check.type = "checkbox";
        const wrap = el("label"); wrap.append(check,el("span","이전 실행이 끝났음을 확인했습니다")); part.append(wrap);
      }
      const retry = button("retry", "재시도", () => {
        if (j.status === "unknown" && !check.checked) return;
        const key = "orbit-retry-" + j.job_id + "-" + j.current_attempt;
        const retryKey = sessionStorage.getItem(key) || crypto.randomUUID().replaceAll("-","");
        sessionStorage.setItem(key,retryKey);
        return api(v,"jobs/" + j.job_id + "/retry",{retry_key:retryKey,expected_attempt:j.current_attempt,abandon_unknown:check.checked});
      });
      if (j.status === "unknown") { retry.disabled = true; check.onchange = () => { retry.disabled = !check.checked; }; }
      part.append(retry);
    }
    part.append(el("h3","최근 이벤트"));
    for (const ev of j.events) {
      const rows = ev.summary?.children || [ev.summary?.training];
      const progress = rows.filter(r => r?.evaluation_done != null).map(r =>
        [r.method?.toUpperCase(), window.Stage9Training.evaluationText(r)].filter(Boolean).join(" · "));
      for (const r of rows) if (r?.test_total != null) progress.push(window.ModelEvaluation.progress(r.test_done, r.test_total));
      line(part,"event",ev.seq,[label(ev.state),ev.phase && label(ev.phase),ev.stage,ev.reason && label(ev.reason),
        progress.length ? progress.join(", ") : ev.summary && JSON.stringify(ev.summary)].filter(Boolean).join(" · "));
    }
    return part;
  }
  async function refresh(v) {
    const version = ++v.version, current = () => view === v && v.version === version;
    const data = await api(v,"execution");
    if (!current()) return;
    v.receipts = data.submissions;
    v.requests.replaceChildren(...v.receipts.map(r => el("option",r.request_id)));
    if (!window.ClusterHelp.reading(v.local)) local(v,data);
    if (data.state === "clone_suspected" || data.binding_confirmation_pending) return;
    const jobs = [];
    let cursor;
    do {
      const page = await api(v,"jobs" + (cursor ? "?cursor=" + encodeURIComponent(cursor) : ""));
      if (!current()) return;
      jobs.push(...page.jobs); cursor = page.next_cursor;
    } while (cursor);
    const job = v.id && await api(v,"jobs/" + v.id);
    if (current() && job?.kind?.startsWith("train_")) await window.Stage9Training.loadOptionDefaults();
    if (!current()) return;
    window.ClusterHelp.refreshContents(v.list, listing(jobs));
    if (job && !window.ClusterHelp.reading(v.detail) && JSON.stringify(job) !== v.lastJob) {
      v.lastJob = JSON.stringify(job); v.detail.replaceChildren(detail(v,job));
    }
    v.warning.textContent = "";
  }
  function leave() {
    if (!view) return;
    clearTimeout(view.timer); view.abort.abort(); view = null; root.replaceChildren();
  }
  async function open(id) {
    leave();
    const v = view = {abort:new AbortController(), id, receipts:[], version:0, warning:el("p","","alert"),
      list:el("div"),local:el("div"),detail:el("div")};
    const tabs = el("nav",null,"generation-modes");
    tabs.append(link("노드","#cluster"),link("공유 목록","#cluster/catalog"),link("작업","#cluster/jobs"),link("전송","#cluster/transfers"));
    tabs.children[2].setAttribute("aria-current","page");
    root.replaceChildren(el("h1","노드 네트워크"), tabs, v.warning);
    try {
      const status = await api(v, "status");
      if (view !== v) return;
      v.self = status.node_id;
      if (!status.network) { window.ClusterHelp.networkNotice(v.warning); return; }
    } catch (error) { if (view === v) v.warning.textContent = error.message; return; }
    if (/^#cluster\/jobs\/[0-9a-f]{32}\/result$/.test(location.hash)) {
      root.replaceChildren(el("h1","노드 네트워크"),tabs,v.warning,v.detail);
      try { await window.ClusterResults.open(v.detail,id,v.abort.signal,v.self); }
      catch (error) { if (view === v) v.warning.textContent = error.message; }
      return;
    }
    const receipt = card("기존 요청 확인"), input = el("input"), result = el("p");
    v.requests = el("datalist"); v.requests.id = "cluster-request-ids";
    window.ClusterHelp.mark(input, "request-id");
    input.placeholder = "요청 ID"; input.setAttribute("aria-label","요청 ID"); input.setAttribute("list",v.requests.id);
    receipt.append(input,v.requests,button("check-request", "확인", () => {
      const r = v.receipts.find(row => row.request_id === input.value.trim());
      result.replaceChildren();
      if (!r) result.textContent = "이 노드에 해당 제출 영수증이 없습니다.";
      else if (r.state === "evaluated") result.append(el("span","평가 완료"));
      else if (r.job_id) result.append(link(r.job_id,"#cluster/jobs/" + r.job_id));
      else result.append(el("span","접수 확인 대기 "),button("resend", "저장한 요청 재전송",async () => {
        const job = await api(v,"submissions/" + r.request_id + "/resend",{});
        if (job.job_id) location.hash = "#cluster/jobs/" + job.job_id;
        else if (job.state === "complete") result.replaceChildren(el("span","평가 완료"));
      }));
    }),result);
    root.replaceChildren(el("h1","노드 네트워크"),tabs,v.warning,v.local,receipt,v.detail,v.list);
    async function poll() {
      if (view !== v) return;
      try {
        if (!document.hidden) { v.csrf ||= (await api(v,"session")).csrf; await refresh(v); }
      } catch(e) { if (view === v) v.warning.textContent = e.message; }
      if (view === v) v.timer = setTimeout(poll,3500);
    }
    await poll();
  }
  window.ClusterJobs = {open,leave,cloneActions};
})();
