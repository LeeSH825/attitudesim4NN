"use strict";

window.FilterExperiments = (() => {
  const el = name => document.getElementById("exp-" + name);
  const root = "/api/experiments";
  const post = (url, data) => api(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)});
  const states = {queued: "대기", running: "평가 중", paused: "일시 정지", done: "완료", failed: "실패"};
  const statusName = state => states[state] || state;
  const option = (label, value) => new Option(label, value);
  const button = (id, title) => `<button type="button" class="button secondary" id="exp-${id}">${title}</button>`;
  const field = (id, title) => `<label class="field"><span>${title}</span><select id="exp-${id}"></select></label>`;
  const ruleLabel = "규칙 배율 (크기·변화 검사)";
  let visit = 0, scopeRequest = 0, matrixRequest = 0, previewRequest = 0;
  let timer, snapshot, matrix = [], current, busy = false, lastCreate, savedSelection, trainingGroup;
  let scaleDescriptions = {}, rawNoise, noiseQuery;
  function notice(message, error = false) {
    el("notice").textContent = message;
    el("notice").classList.toggle("error", error);
  }
  function leave() {
    visit++;
    scopeRequest++;
    matrixRequest++;
    previewRequest++;
    clearTimeout(timer);
    window.ExperimentReport?.leave();
    if (el("training")) window.Stage9Training?.unmount(el("training"));
    current = null;
  }
  function layout(isRun, mode, id) {
    get("filter-experiments").innerHTML = `
      <div class="history-header"><div><h1 id="exp-title">실험 비교</h1>
        <p class="fw-lede">같은 TEST 창에서 필터의 자세 오차를 비교합니다.</p></div>
        ${isRun ? '<a class="button secondary" href="#experiments">새 실험</a>' : ""}</div>
      <nav class="generation-modes" aria-label="필터 분석 방식"><a id="exp-single" href="#filter">단일 필터</a>
        <a id="exp-groups" href="#filters">여러 필터</a>
        <a href="#experiments" aria-current="page">실험 비교</a></nav>
      <p class="history-notice" id="exp-notice" role="status" aria-live="polite"></p>
      <section class="card dc-card exp-section"><div class="exp-saved">
        ${field("saved", "저장된 실험")}${button("refresh", "새로고침")}
        <test-graph-arrays data-id="all"></test-graph-arrays>
        ${isRun ? '<button type="button" id="exp-delete" class="delete-trigger" disabled>실험 삭제</button>' : ""}</div></section>
      <div id="exp-gracefo-pairs" class="card dc-card exp-section"></div>
      <div id="exp-content"></div>`;
    window.GracefoPairs.mount(el("gracefo-pairs"));
    el("saved").onchange = () => {
      const id = el("saved").value;
      location.hash = id ? "#experiments/run/" + encodeURIComponent(id) : "#experiments";
    };
    el("refresh").onclick = () => mode === "group" || isRun ? open(mode, id) : open("collection", el("collection")?.value);
  }
  async function listRuns(selected, v) {
    let data;
    try { data = await api(root); }
    catch (error) {
      if (error.status === 404 || error.message.includes("HTTP 404")) {
        throw new Error("현재 실행 중인 Orbit Studio 서버에는 실험 비교 기능이 로드되지 않았습니다. 이 기능을 적용하려면 서버를 다시 시작해야 합니다.");
      }
      throw error;
    }
    if (v !== visit) return;
    el("saved").replaceChildren(option("새 실험", ""), ...data.experiments.map(r => {
      const badge = Disturbances.badge(r.disturbance_windows);
      const item = option(`${r.name} · ${r.split} · ${statusName(r.status)}${badge}`, r.id);
      item.dataset.disturbanceBadge = badge;
      return item;
    }));
    el("saved").value = selected || "";
  }
  async function open(mode, id) {
    leave();
    const v = visit;
    const isRun = mode === "run" && Boolean(id);
    snapshot = null; matrix = []; busy = false; lastCreate = null; savedSelection = null; trainingGroup = null;
    layout(isRun, mode, id);
    notice("데이터를 불러오는 중…");
    try {
      if (isRun) {
        await Promise.all([listRuns(id, v), showRun(id, v)]);
        return;
      }
      const [{collections}, group] = await Promise.all([api("/api/collections"),
        mode === "group" ? api("/api/stage9/groups/" + encodeURIComponent(id)) : null, listRuns("", v)]);
      if (v !== visit) return;
      trainingGroup = group;
      builder();
      remoteInputs(v);
      el("collection").replaceChildren(...collections.map(c => option(
        `${c.name} · v${c.version}${Disturbances.badge(c.disturbance_windows)}`, c.id)));
      if (!collections.length) {
        notice("평가할 묶음이 없습니다. 데이터셋 관리에서 평가용 묶음과 분할을 저장한 뒤 이 화면을 새로고침하세요.");
        return;
      }
      if (group?.source.kind === "dataset") {
        el("collection").prepend(option("평가 묶음 선택", ""));
        el("collection").selectedIndex = 0;
        notice("단일 데이터셋에서 학습한 모델입니다. 비교에 사용할 평가 묶음을 선택하세요.");
        return;
      }
      const preferred = group?.source.id || (mode === "collection" ? id : "");
      if (preferred) {
        if (!collections.some(c => c.id === preferred)) throw new Error("요청한 묶음 버전을 찾을 수 없습니다.");
        el("collection").value = preferred;
      }
      await loadCollection();
    } catch (error) {
      if (v === visit) notice(error.message, true);
    }
  }
  // Collections and trained models shared by other nodes. An experiment runs on this PC, so
  // importing fetches the verified files here and adds them to this page's lists.
  const clusterApi = async (path, body) => {
    const options = {credentials: "same-origin", cache: "no-store", redirect: "error"};
    if (body) {
      const {csrf} = await clusterApi("session");
      Object.assign(options, {method: "POST", headers: {"Content-Type": "application/json", "X-Orbit-CSRF": csrf},
        body: JSON.stringify(body)});
    }
    const response = await fetch("/api/cluster/" + path, options);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "다른 노드의 자료를 확인하지 못했습니다.");
    return data;
  };
  const bytes = n => n >= 1073741824 ? (n / 1073741824).toFixed(1) + " GB" : n >= 1048576 ? (n / 1048576).toFixed(1) + " MB"
    : Math.max(1, Math.round(n / 1024)) + " KB";
  async function sharedAssets(kind) {
    const found = [], nodes = new Map();
    let cursor;
    do {
      const query = new URLSearchParams({limit: "100", kind});
      if (cursor) query.set("cursor", cursor);
      const page = await clusterApi("catalog?" + query);
      for (const node of page.nodes || []) nodes.set(node.node_id, node);
      found.push(...page.assets.filter(a => a.kind === kind));
      cursor = page.next_cursor;
    } while (cursor);
    return {found, nodes};
  }
  async function remoteInputs(v) {
    const box = el("imports");
    if (!box) return;
    try {
      const status = await clusterApi("status");
      if (v !== visit || !status.enabled || !status.network) return;
      box.hidden = false;
      if (!status.session) {
        box.innerHTML = '<p class="hint">다른 노드의 학습 모델을 가져오려면 <a href="#cluster">노드 네트워크에 로그인</a>하세요.</p>';
        return;
      }
      const [models, {imports}] = await Promise.all([sharedAssets("training_result"), clusterApi("imports")]);
      if (v !== visit) return;
      const done = new Map(imports.filter(i => i.local_id).map(i => [i.asset_id, i]));
      const missingTest = new Set();
      if (models.found.some(model => done.has(model.asset_id))) {
        const tests = (await sharedAssets("test_evaluation_result")).found;
        if (v !== visit) return;
        for (const test of tests) missingTest.add(test.dependencies.training_result);
        for (const test of tests) if (done.has(test.asset_id)) missingTest.delete(test.dependencies.training_result);
      }
      const row = (asset, kind, nodes) => {
        const alias = asset.aliases.find(a => a.origin_node_id !== status.node_id);
        if (!alias) return "";
        const node = nodes.get(alias.origin_node_id);
        const place = node ? `${node.label} · ${node.display_no}번` : "다른 노드";
        const action = done.has(asset.asset_id) && !missingTest.has(asset.asset_id) ? '<span class="hint">가져옴</span>'
          : `<button type="button" class="mini-button" data-import="${esc(asset.asset_id)}" data-kind="${kind}">가져오기</button>`;
        return `<li><span>${esc(alias.display_name || asset.asset_id.slice(0, 12))} · ${esc(place)} · ${esc(bytes(asset.bytes))}</span>${action}</li>`;
      };
      const list = (title, {found, nodes}, kind) => {
        const rows = found.map(a => row(a, kind, nodes)).filter(Boolean);
        return rows.length ? `<h3>${title}</h3><ul class="dc-list">${rows.join("")}</ul>` : "";
      };
      const body = list("학습된 모델", models, "training_result");
      box.innerHTML = `<details class="dc-groups"><summary>다른 노드의 학습 모델 가져오기</summary>
        <p class="hint">실험은 이 PC에서 실행합니다. 가져오기를 누르면 검증된 파일을 받아 이 화면의 묶음 버전과 학습된 모델 목록에 추가합니다.</p>
        ${body || '<p class="hint">가져올 수 있는 다른 노드의 묶음이나 모델이 없습니다.</p>'}<p class="hint" id="exp-import-note" role="status"></p></details>`;
      box.onclick = event => {
        const button = event.target.closest("[data-import]");
        if (button) bringIn(button, v);
        const removing = event.target.closest("[data-remove-import]");
        if (removing && confirm("가져온 묶음을 이 PC의 목록에서 뺄까요? 받은 파일은 캐시 정리 때 지워질 수 있습니다.")) {
          removing.disabled = true;
          clusterApi("import/remove", {asset_id: removing.dataset.removeImport})
            .then(() => open("collection", ""), error => { el("import-note").textContent = error.message; removing.disabled = false; });
        }
      };
    } catch (error) {
      if (v === visit) { box.hidden = false; box.textContent = error.message; }
    }
  }
  const importReasons = {no_provider:"공급 노드 대기", provider_unreachable:"공급 노드 연결 실패",
    provider_not_authorized:"공급 노드 권한 없음", insufficient_space:"저장 공간 부족", cache_busy:"캐시 사용 중",
    limit_exceeded:"전송 한도(실행 2만 개) 초과", permission_denied:"권한 없음", hash_mismatch:"파일 해시 불일치",
    split_mismatch:"분할 기록 불일치", transfer_failed:"전송 실패", queued:"대기", preparing:"준비 중"};
  async function bringIn(button, v) {
    const note = el("import-note");
    const retry = button.dataset.failed === "true";
    button.disabled = true;
    try {
      for (let first = true;; first = false) {
        const body = {asset_id: button.dataset.import, kind: button.dataset.kind, ...(retry && first ? {retry: true} : {})};
        const result = await clusterApi("import", body);
        if (v !== visit) return;
        if (result.state === "failed") {
          // A failed transfer is asked for again only when the user presses the button again.
          note.textContent = `받지 못했습니다 · ${importReasons[result.reason] || result.reason || "원인 미상"}`;
          button.dataset.failed = "true";
          button.textContent = "다시 받기";
          button.disabled = false;
          return;
        }
        if (result.state === "transferring") {
          const total = result.total_bytes ? ` ${bytes(result.received_bytes)} / ${bytes(result.total_bytes)}` : "";
          const why = importReasons[result.reason] || importReasons[result.transfer_state] || "";
          note.textContent = `받는 중${total}${why ? " · " + why : ""}`;
          await new Promise(resolve => setTimeout(resolve, 2000));
          if (v !== visit) return;
          continue;
        }
        note.textContent = "학습된 모델을 가져왔습니다.";
        open("collection", el("collection")?.value);
        return;
      }
    } catch (error) {
      if (v === visit) { note.textContent = error.message; button.disabled = false; }
    }
  }
  function builder() {
    el("content").innerHTML = `<section class="card dc-card exp-section"><h2>평가 데이터</h2>
      <div class="exp-fields">${field("collection", "묶음 버전")}${field("split", "분할")}
        ${field("gyro", "Gyro 평가 프로파일")}${field("mag", "Mag 평가 프로파일")}
        <div id="exp-noise-field" hidden></div>
        <label class="field"><span>기본 제공 가중치의 학습 창</span><select id="exp-weights">
          <option value="600s">600초 가중치</option><option value="3600s">3600초 가중치</option></select></label>
        <label class="field"><span>동시 평가 프로세스</span><select id="exp-workers" disabled></select></label>
        <label class="field"><span>실험 이름</span><input id="exp-name" maxlength="100" placeholder="예: 자세 필터 비교"></label>
      </div><div id="exp-imports" class="exp-imports" hidden></div></section><div id="exp-training"></div>
      <section class="card dc-card exp-section"><h2>비교할 기법</h2>
      <div class="exp-presets" id="exp-presets" aria-label="비교 조합 선택">
        ${[["all","전체 조합"],["baseline","기준 필터"],["initial","초기화"],["stage9","학습된 모델 비교"]].map(([id,title]) =>
          `<button type="button" class="button secondary" data-preset="${id}">${title}</button>`).join("")}</div>
      <p class="hint" id="exp-stage9-note"></p>
      <p class="hint" id="exp-initial-note">보정값 60초 초기화는 처음 60초의 측정값에 센서 보정을 적용합니다. 자이로나 자력계에 보정 NN을 쓰는 조건에서 선택할 수 있습니다.</p>
      <div id="exp-matrix" class="exp-matrix" aria-describedby="exp-initial-note"></div>
      <div id="exp-raw-start">${window.Stage9Training.initialStateFields()}</div>
      <p id="exp-rule-status" class="hint" role="status" hidden></p>
      <div class="exp-fields">${field("reference", "차이를 계산할 기준 기법")}</div>
      <p class="hint" id="exp-plan" role="status"></p><ul id="exp-warnings" class="dc-warnings" hidden></ul>
      <div class="dc-actions">${button("preview","실행 가능 여부 확인")}
        <button type="button" class="button" disabled id="exp-start">실험 시작</button></div></section>`;
    el("collection").onchange = loadCollection;
    el("split").onchange = splitChanged;
    rawNoise = window.EvaluationNoise.mount(el("noise-field"), {onChange: () => {
      invalidate();
      if (rawNoise.manual()) loadNoiseHints();
    }});
    for (const key of ["gyro","mag","weights"]) el(key).onchange = loadMatrix;
    el("matrix").onchange = syncSelection;
    el("raw-start").oninput = invalidate;
    el("reference").onchange = invalidate;
    el("workers").onchange = invalidate;
    el("presets").onclick = event => {
      const key = event.target.closest("[data-preset]")?.dataset.preset;
      if (!key) return;
      for (const toggle of el("matrix").querySelectorAll("[data-model]")) {
        toggle.checked = key === "all" || key === "stage9";
      }
      for (const input of el("matrix").querySelectorAll("[data-condition]")) {
        const item = matrix.find(item => item.id === input.value);
        const c = item.config;
        if (c.stage9_run) {
          if (key === "all" || key === "stage9") input.checked = key === "all" ||
            (!c.rule_gate && c.initial === (item.stage9.options?.start === "trusted60" ? "raw60" : item.stage9.options?.start ?? "raw60"));
          continue;
        }
        if (key === "stage9") {
          input.checked = item.id === "mekf-raw60-raw";
          continue;
        }
        const raw = c.gyro_model === "none" && c.mag_model === "none";
        const both = c.gyro_model !== "none" && c.mag_model !== "none";
        const split = c.baseline === "split_kalmannet";
        input.checked = key === "all" ||
          (key === "baseline" && raw && c.initial === "raw60") ||
          (key === "initial" && !split && raw) ||
          (key === "sensor" && !split && c.initial === "raw60") ||
          (key === "film" && split && both && c.initial === "raw60");
      }
      syncSelection();
      if (key === "stage9") el("reference").value = "mekf-raw60-raw";
    };
    if (trainingGroup) {
      el("presets").hidden = true;
      el("weights").closest("label").hidden = true;
      el("name").value = trainingGroup.name;
      el("title").textContent = trainingGroup.name + " · 실험 비교";
      el("groups").href = "#filters/group/" + encodeURIComponent(trainingGroup.id);
    } else {
      window.Stage9Training?.mount(el("training"), {
        getSource: () => ({collection_id: el("collection")?.value || null}),
        onComplete: () => { if (snapshot) loadMatrix(); },
      });
    }
    el("preview").onclick = preview;
    el("start").onclick = start;
    el("preview").disabled = true;
  }
  function resetMatrix() {
    if (matrix.length) {
      savedSelection = {
        starts: new Map(Array.from(el("matrix").querySelectorAll("[data-condition]"), input =>
          [input.value, {checked:input.checked, digest:input.dataset.digest}])),
        models: new Map(Array.from(el("matrix").querySelectorAll("[data-model]"), input =>
          [input.value, {checked:input.checked, digest:input.dataset.digest}])),
        reference: el("reference").value,
      };
    }
    matrix = [];
    el("matrix").replaceChildren();
    el("rule-status").hidden = true;
    el("stage9-note").textContent = "";
    el("presets").querySelector('[data-preset="stage9"]').disabled = true;
    el("reference").replaceChildren();
    matrixRequest++;
    invalidate();
  }
  async function loadCollection() {
    const ticket = ++scopeRequest;
    const id = el("collection").value;
    snapshot = null;
    el("noise-field").hidden = true;
    resetMatrix();
    for (const key of ["split","gyro","mag"]) el(key).replaceChildren();
    if (!id) { notice("비교에 사용할 평가 묶음을 선택하세요."); return; }
    el("single").href = "#filter/collection/" + encodeURIComponent(id);
    if (!trainingGroup) el("groups").href = "#filters/collection/" + encodeURIComponent(id);
    try {
      const data = await api("/api/collections/" + encodeURIComponent(id));
      if (ticket !== scopeRequest) return;
      snapshot = data;
      const splitOrder = ["TEST"];
      const splits = splitOrder.map(split => [split,
        data.members.filter(m => m.split === split).reduce((sum,m) => sum + m.windows.length, 0)]);
      el("split").replaceChildren(...splits.filter(([,count]) => count).map(([s,n]) =>
        option(`${s} · ${n}창${Disturbances.badge(data.disturbance_windows_by_split?.[s])}`, s)));
      splitChanged();
    } catch (error) {
      if (ticket === scopeRequest) notice(error.message, true);
    }
  }
  function members() {
    return snapshot?.members.filter(m => m.split === el("split").value && m.windows.length) || [];
  }
  function splitChanged() {
    const subset = members();
    el("noise-field").hidden = true;
    for (const key of ["gyro","mag"]) {
      const profiles = [...new Set(subset.flatMap(m => m.sensor_profiles[key] || []))];
      const previous = el(key).value;
      const shared = profiles.filter(p => subset.every(m => m.sensor_profiles[key]?.includes(p)));
      el(key).replaceChildren(...profiles.map(p => option(shared.includes(p) ? p : p + " · 일부 실행", p)));
      const preferred = trainingGroup?.profile;
      el(key).value = profiles.includes(previous) ? previous :
        (shared.includes(preferred) ? preferred : shared[0] || profiles[0] || "");
    }
    el("weights").value = subset.length && subset.every(m => m.window_s === 3600) ? "3600s" : "600s";
    loadMatrix();
  }
  async function loadMatrix() {
    resetMatrix();
    const ticket = matrixRequest;
    rawNoise.reset(); noiseQuery = null;
    if (!members().length) { notice("이 묶음에는 비교할 TEST 창이 없습니다."); return; }
    if (!el("gyro").value || !el("mag").value) {
      notice("이 분할에는 비교에 필요한 Gyro·Mag 입력 프로파일이 없습니다.");
      return;
    }
    try {
      const params = new URLSearchParams({gyro_profile:el("gyro").value, mag_profile:el("mag").value,
        weights_set:el("weights").value, include_stage9:"true", include_rule_gate:"false"});
      params.set("split", "TEST");
      if (members().some(m => m.gracefo)) params.set("sigma_mode", "bundle");
      if (trainingGroup) params.set("group_id", trainingGroup.id);
      const data = await api(root + "/matrix?" + params);
      if (ticket !== matrixRequest) return;
      scaleDescriptions = data.scale_descriptions || {};
      matrix = data.conditions.map(c => c.stage9 && !c.initial_state ? {...c, label:window.Stage9Training.methodLabel(c.stage9, true, false)} : c);
      if (members().every(member => member.gracefo)) {
        for (const [initial, label] of Object.entries(window.Stage9Training.recordedLabels)) {
          matrix.push({id:"mekf-" + initial + "-input", label:"원시 입력 MEKF · " + label,
            inputState:true, config:{baseline:"mekf", initial,
              gyro_profile:el("gyro").value, mag_profile:el("mag").value}});
        }
      }
      const workers = el("workers");
      const previous = Number(workers.value);
      const limits = data.worker_limits;
      workers.disabled = !limits;
      if (limits) {
        const {default_workers, max_workers} = limits;
        workers.replaceChildren(...Array.from({length:max_workers}, (_, i) => {
          const n = i + 1;
          return option(n === default_workers ? `${n}개 (기본)` : `${n}개`, String(n));
        }));
        workers.value = String(previous > 0 && previous <= max_workers ? previous : default_workers);
      } else {
        workers.replaceChildren(option("서버 재시작 후 설정 가능", ""));
      }
      const trained = new Map();
      for (const item of matrix.filter(c => c.stage9)) {
        const id = item.stage9.id;
        if (!trained.has(id)) trained.set(id, []);
        trained.get(id).push(item);
      }
      const hasStage9 = trained.size > 0;
      el("presets").querySelector('[data-preset="stage9"]').disabled = !hasStage9;
      const commonNoise = "";
      const gyro = el("gyro").value, mag = el("mag").value;
      const crossProfiles = [...new Set(Array.from(trained.values(), items => items[0].stage9.profile))].filter(p => p !== gyro || p !== mag);
      const transfer = crossProfiles.length ? ` ${crossProfiles.join(", ")}에서 학습한 가중치도 같은 평가 입력에 적용합니다.` : "";
      el("stage9-note").textContent = (hasStage9
        ? `학습된 모델 비교를 선택하면 원시 MEKF와 각 모델의 학습 초기화로 비교합니다. 모델별로 평가할 초기화를 바꾸거나 여러 개 고를 수 있습니다. 평가 입력은 Gyro ${gyro}, Mag ${mag}입니다.${transfer}`
        : (data.stage9_profiles?.length === 0 ? "비교할 학습 가중치가 없습니다."
          : "다른 프로파일에서 학습한 가중치까지 비교하려면 Orbit Studio 서버를 최신 버전으로 다시 시작하세요.")) + commonNoise;
      if (trainingGroup) {
        el("stage9-note").textContent = `학습 데이터 ${trainingGroup.source.label} · 학습 프로파일 ${trainingGroup.profile}. 원시 MEKF와 학습 모델 ${trained.size}개를 비교합니다. 모델별로 평가할 초기화를 바꾸거나 여러 개 고를 수 있습니다.${commonNoise}`;
      }
      const builtins = ["direct", "raw60", "calibrated60", ...Object.keys(window.Stage9Training.recordedLabels)].map(initial => {
        const group = matrix.filter(item => !item.stage9 && item.config.initial === initial);
        return group.length ? `<fieldset class="fw-model-group"><legend>${window.Stage9Training.startLabel(initial)}</legend>
          ${group.map(item => startChoice(item, item.label, !item.inputState && initial !== "calibrated60")).join("")}</fieldset>` : "";
      });
      const models = Array.from(trained.values(), items => {
        const {stage9:run, label} = items[0], digest = run.checkpoint_sha256;
        const previous = savedSelection?.models.get(run.id);
        const checked = previous?.digest === digest ? previous.checked : Boolean(trainingGroup);
        const title = `학습 프로파일 ${run.profile} · SHA-256 ${digest}`;
        return `<fieldset class="fw-model-group"><legend><label class="exp-choice" title="${esc(title)}">
          <input type="checkbox" data-model value="${esc(run.id)}" data-digest="${esc(digest)}" ${checked ? "checked" : ""}>
          <span>${esc(label)}</span></label></legend>
          ${items.map(item => startChoice(item, (item.config.initial === "trusted60" ? "평가 " : "") + window.Stage9Training.startLabel(item.config.initial),
            item.config.initial === (run.options?.start === "trusted60" ? "raw60" : run.options?.start ?? "raw60"))).join("")}</fieldset>`;
      });
      el("matrix").innerHTML = builtins.concat(models).join("");
      notice(trainingGroup ? "" : (data.stage9_warnings || []).join(" "));
      syncSelection();
      if (savedSelection && conditions().some(c => c.id === savedSelection.reference)) {
        el("reference").value = savedSelection.reference;
      }
      if (data.rule_gate_pending) {
        params.delete("include_rule_gate");
        await loadRuleChoices(params, ticket);
      }
    } catch (error) {
      if (ticket === matrixRequest) notice(error.message, true);
    }
  }
  async function loadRuleChoices(params, ticket) {
    const status = el("rule-status"), selectionRevision = previewRequest;
    status.textContent = "학습 데이터에서 규칙 배율 임계값을 확인하고 있습니다…";
    status.hidden = false;
    try {
      const data = await api(root + "/matrix?" + params);
      if (ticket !== matrixRequest) return;
      Object.assign(scaleDescriptions, data.scale_descriptions || {});
      const models = new Map(Array.from(el("matrix").querySelectorAll("[data-model]"), input => [input.value, input]));
      const restoreSelection = selectionRevision === previewRequest;
      for (const condition of data.conditions.filter(c => c.config.rule_gate)) {
        const toggle = models.get(condition.stage9.id);
        if (toggle?.dataset.digest !== condition.stage9.checkpoint_sha256) continue;
        const item = condition.initial_state ? condition : {...condition, label:window.Stage9Training.methodLabel(condition.stage9, true, false)};
        matrix.push(item);
        const start = window.Stage9Training.startLabel(item.config.initial);
        const label = `${item.label} · ${ruleLabel} · 평가 ${start}`;
        toggle.closest("fieldset").insertAdjacentHTML("beforeend", startChoice(item, label, false, restoreSelection));
      }
      for (const [id, reason] of Object.entries(data.rule_gate_reasons || {})) {
        const group = models.get(id)?.closest("fieldset");
        if (group) group.insertAdjacentHTML("beforeend", `<p class="hint">${esc(reason)}</p>`);
      }
      if (conditions().some(c => c.config.rule_gate)) {
        const restore = restoreSelection && savedSelection?.reference;
        syncSelection();
        if (restore && conditions().some(c => c.id === restore)) el("reference").value = restore;
      }
      status.hidden = true;
    } catch (error) {
      if (ticket === matrixRequest) status.textContent = "규칙 배율 조건을 확인하지 못했습니다. " + error.message;
    }
  }
  function ruleHint(rule) {
    if (!rule) return "";
    const description = `임계값: 교란 없는 TRAIN ${rule.N}개 중 간격 ${rule.k}로 ${rule.window_ids.length}개, d1 99.9 % = ${rule.d1_uT.toFixed(2)} µT, d3 99.9 % = ${rule.d3_uT.toFixed(2)} µT · 유지 ${rule.HOLD}초, 증가 ${rule.GROW} µT/s, 최대 닫힘 ${rule.MAX_CLOSED}초, 추적 계수 ${rule.ALPHA}`;
    return `<p class="hint">${esc(description)}</p>`;
  }
  function startChoice(item, label, defaultChecked, restoreSelection = true) {
    const rule = item.config.rule_gate;
    const digest = (item.config.stage9_sha256 || "") + (rule ? "/" + rule.training_fingerprint : "");
    const previous = restoreSelection ? savedSelection?.starts.get(item.id) : null;
    const checked = previous?.digest === digest ? previous.checked : defaultChecked;
    const warning = window.Stage9Training.startWarning(item.stage9, item.config.initial);
    return `<div><label class="exp-choice"><input type="checkbox" data-condition value="${esc(item.id)}" data-digest="${esc(digest)}"
      aria-describedby="exp-initial-note" ${checked ? "checked" : ""}><span>${esc(item.initial_state ? item.label : label)}</span></label>
      ${scaleDescriptions[item.id] ? `<p class="hint">${esc(scaleDescriptions[item.id])}</p>` : ""}${ruleHint(rule)}
      ${warning ? `<p class="alert" role="status" hidden>${esc(warning)}</p>` : ""}</div>`;
  }
  function conditions() {
    const selected = new Set(Array.from(el("matrix").querySelectorAll("[data-condition]:checked:enabled"), node => node.value));
    return matrix.filter(item => selected.has(item.id));
  }
  function namedConditions(items) {
    const perStart = new Map();
    const names = items.map(c => c.stage9 ? window.Stage9Training.methodLabel(c.stage9, true, false) +
      (c.config.rule_gate ? " · " + ruleLabel : "") : c.label);
    items.forEach((c, i) => {
      if (!c.stage9) return;
      const name = names[i], key = name + "/" + c.config.initial;
      perStart.set(key, (perStart.get(key) || 0) + 1);
    });
    return items.map((c, i) => {
      if (c.inputState) {
        const initial_state = window.Stage9Training.initialStateValues(el("raw-start"));
        return {id:c.id, label:c.label, config:{...c.config, initial_state}};
      }
      if (!c.stage9 || c.initial_state) return c;
      const name = names[i];
      let label = name + " · 평가 " + window.Stage9Training.startLabel(c.config.initial);
      if (perStart.get(name + "/" + c.config.initial) > 1)
        label += ` · ${c.stage9.profile} · ${c.stage9.checkpoint_sha256.slice(0, 8)}`;
      return {...c, label};
    });
  }
  function syncSelection() {
    for (const toggle of el("matrix").querySelectorAll("[data-model]")) {
      const group = toggle.closest("fieldset");
      group.disabled = !toggle.checked;
      for (const warning of group.querySelectorAll(".alert")) {
        warning.hidden = !toggle.checked || !warning.parentElement.querySelector("input").checked;
      }
    }
    const selected = conditions(), previous = el("reference").value;
    el("reference").replaceChildren(...namedConditions(selected).map(item => option(item.label,item.id)));
    if (selected.some(item => item.id === previous)) el("reference").value = previous;
    el("noise-field").hidden = !conditions().some(item => !item.stage9 && item.config.baseline === "mekf");
    invalidate();
  }
  async function loadNoiseHints() {
    const params = new URLSearchParams({source_kind:"collection", source_id:snapshot.id,
      gyro_profile:el("gyro").value, mag_profile:el("mag").value});
    const key = params.toString();
    if (noiseQuery === key) return;
    noiseQuery = key;
    try {
      const data = await api(root + "/train-noise-reference?" + key);
      if (noiseQuery === key) rawNoise.hints(data);
    } catch (error) {
      if (noiseQuery === key) { noiseQuery = null; notice(error.message, true); }
    }
  }
  function invalidate() {
    ++previewRequest;
    const selected = conditions();
    const n = selected.length;
    const modes = selected.filter(item => item.inputState).map(item => item.config.initial);
    const stateError = window.Stage9Training.updateInitialFields(el("raw-start").firstElementChild, modes,
      {gracefo:{members:members().map(member => member.gracefo)}}, false);
    const windows = members().reduce((sum,m) => sum + m.windows.length, 0);
    el("plan").textContent = `${n}개 설정 × ${windows.toLocaleString()}창 · 총 ${(n * windows).toLocaleString()}건`;
    el("warnings").hidden = true;
    el("preview").disabled = el("start").disabled = busy || !n || !windows || Boolean(stateError) || (!el("noise-field").hidden && !rawNoise.valid());
  }
  function payload() {
    return {collection_id: snapshot.id, split: el("split").value,
      ...(el("noise-field").hidden ? {} : {raw_noise:rawNoise.read()}),
      name: el("name").value.trim() || `${snapshot.name} · ${el("split").value} 비교`,
      ...(el("workers").disabled ? {} : {workers:Number(el("workers").value)}),
      conditions: namedConditions(conditions()), reference_id: el("reference").value};
  }
  async function preview() {
    if (el("preview").disabled) return;
    const ticket = ++previewRequest;
    el("preview").disabled = true;
    el("plan").textContent = "원본과 체크포인트를 확인하는 중…";
    try {
      const plan = await post(root + "/preview", payload());
      if (ticket !== previewRequest) return;
      const parallel = plan.workers ? ` · 최대 ${Math.min(plan.workers, plan.window_count)}창 동시 평가` : "";
      el("plan").textContent = `${plan.condition_count}개 설정 × ${plan.window_count}창 · 평가 가능 ${plan.available_total} / ${plan.total}건 · 창별 공통 추적 시작 이후${parallel}`;
      const warnings = [...(plan.warnings || [])];
      for (const c of namedConditions(conditions())) {
        const count = plan.available_by_condition?.[c.id];
        if (Number.isInteger(count) && count < plan.window_count) {
          warnings.push(`${c.label} · 실행 가능 ${count} / ${plan.window_count}창`);
        }
      }
      if (conditions().some(c => plan.available_by_condition?.[c.id] === 0)) warnings.push("평가 가능한 창이 0개인 기법을 선택 해제해야 공통 창 통계가 생깁니다.");
      el("warnings").innerHTML = warnings.map(w => `<li>${esc(w)}</li>`).join("");
      el("warnings").hidden = !warnings.length;
      el("start").disabled = !plan.available_total;
    } catch (error) {
      if (ticket === previewRequest) {
        el("plan").textContent = error.message;
        el("start").disabled = true;
      }
    } finally {
      if (ticket === previewRequest) el("preview").disabled = false;
    }
  }
  async function start() {
    if (busy || el("start").disabled) return;
    const v = visit, body = payload();
    const signature = JSON.stringify(body);
    if (lastCreate?.signature !== signature) {
      lastCreate = {signature, id:Array.from(crypto.getRandomValues(new Uint8Array(16)),
        value => value.toString(16).padStart(2,"0")).join("")};
    }
    busy = true;
    invalidate();
    notice("실험을 등록하는 중…");
    try {
      const record = await post(root, {...body,request_id:lastCreate.id});
      if (v === visit) location.hash = "#experiments/run/" + encodeURIComponent(record.id);
    } catch (error) {
      if (v === visit) { busy = false; invalidate(); notice(error.message,true); }
    }
  }
  function runLayout(record) {
    el("delete").onclick = () => deleteExperiment(record.id);
    el("single").href = "#filter/collection/" + encodeURIComponent(record.collection_id);
    el("groups").href = "#filters/collection/" + encodeURIComponent(record.collection_id);
    el("content").innerHTML = `<section class="card dc-card exp-section"><div class="section-bar"><h2 id="exp-run-name"></h2>
      <a href="#experiments/collection/${encodeURIComponent(record.collection_id)}">같은 묶음으로 새 실험</a></div>
      <p id="exp-run-scope" class="hint"></p><details class="exp-settings"><summary>저장한 실험 설정</summary>
      <pre id="exp-run-settings"></pre></details><p id="exp-count" role="status"></p>
      <progress id="exp-progress" value="0" max="1" aria-label="실험 평가 진행률"></progress>
      <p class="history-notice error" id="exp-run-error"></p><div class="dc-actions">
      ${button("action","일시 정지")}${button("results","현재 결과 보기")}</div></section><div id="exp-report"></div>`;
    el("results").onclick = () => window.ExperimentReport.open(current);
    el("run-settings").textContent = JSON.stringify({conditions:record.conditions,reference_id:record.reference_id,
      checkpoint_sha256:record.checkpoint_sha256,collection_sha256:record.collection_sha256,
      implementation_sha256:record.implementation_sha256},null,2);
    el("action").onclick = async () => {
      if (busy) return;
      const v = visit;
      const action = ["running","queued"].includes(current.status) ? "pause" : current.status === "paused" ? "resume" : "retry";
      busy = true; clearTimeout(timer); el("action").disabled = true; el("delete").disabled = true;
      try {
        await post(root + "/" + encodeURIComponent(current.id) + "/" + action, {});
      } catch (e) { if (v === visit) notice(e.message,true); }
      if (v === visit) { busy = false; await showRun(record.id, v); }
    };
  }
  async function deleteExperiment(id) {
    if (busy || current?.id !== id) return;
    const pending = ["queued", "running", "paused"].includes(current.status) && current.completed < current.total;
    const message = pending ? "남은 평가를 중단하고 저장된 결과를 삭제합니다." : "저장된 평가 결과를 삭제합니다.";
    if (!window.confirm(`“${current.name}” 실험을 삭제할까요?\n${message}\n삭제한 실험은 복구할 수 없습니다.`)) return;
    const v = visit;
    busy = true;
    clearTimeout(timer);
    el("delete").disabled = el("action").disabled = true;
    try {
      await api(root + "/" + encodeURIComponent(id), {method: "DELETE"});
    } catch (error) {
      if (v !== visit) return;
      if (error.status !== 404) {
        busy = false;
        await showRun(id, v);
        if (v === visit) notice(error.message, true);
        return;
      }
    }
    if (v === visit) location.replace("#experiments");
  }
  async function showRun(id, v) {
    clearTimeout(timer);
    try {
      const record = await api(root + "/" + encodeURIComponent(id));
      if (v !== visit || busy) return;
      const initial = !current;
      const finished = current?.status !== "done" && record.status === "done";
      if (initial) runLayout(record);
      record.conditions = namedConditions(record.conditions);
      current = record;
      el("run-name").textContent = record.name;
      const parallel = record.workers ? ` · 최대 ${Math.min(record.workers, record.window_count)}창 동시 평가` : "";
      el("run-scope").textContent = `${record.collection_name} · v${record.collection_version} · ${record.split} · ${record.condition_count}개 설정 × ${record.window_count}창${parallel} · 창별 공통 추적 시작 이후 · Gyro ${record.gyro_profile} · Mag ${record.mag_profile}`;
      el("progress").max = record.total || 1;
      el("progress").value = record.completed;
      el("count").textContent = `${statusName(record.status)} · 처리 ${record.completed.toLocaleString()} / ${record.total.toLocaleString()} · 실패 ${record.failed.toLocaleString()}`;
      el("run-error").textContent = record.error || "";
      const saved = el("saved").selectedOptions[0];
      if (saved?.value === record.id) saved.textContent =
        `${record.name} · ${record.split} · ${statusName(record.status)}${saved.dataset.disturbanceBadge || ""}`;
      const active = ["queued","running"].includes(record.status);
      el("action").hidden = record.status === "done" && !record.failed;
      el("action").disabled = false;
      el("delete").disabled = false;
      el("action").textContent = active ? "일시 정지" : record.status === "paused" ? "남은 평가 재개" : "실패한 평가 재시도";
      el("results").disabled = !record.completed || record.split !== "TEST";
      notice("");
      if (record.split === "TEST" && ((initial && record.completed) || finished)) window.ExperimentReport.open(record);
      if (active) timer = setTimeout(() => showRun(id, v), 2500);
    } catch (error) {
      if (v === visit) {
        notice(error.message,true);
        if (error.status !== 404) timer = setTimeout(() => showRun(id,v), 5000);
      }
    }
  }
  return {open,leave,ruleHint};
})();
