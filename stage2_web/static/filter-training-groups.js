"use strict";

window.FilterTrainingGroups = (() => {
  const root = "/api/stage9/groups";
  const el = name => document.getElementById("ft-" + name);
  const statusLabel = {queued:"대기", running:"학습 중", done:"완료", failed:"실패", cancelled:"중단"};
  const post = (url, body) => api(url, {method:"POST", headers:{"Content-Type":"application/json"},
    body:JSON.stringify(body)});
  const sourceKey = source => source.kind + ":" + source.id;
  const numberField = (key, label, value, min, placeholder = "") => `<label class="field"><span>${label}</span>
    <input id="ft-${key}" type="number" step="1" min="${min}" value="${value}"
    ${placeholder ? `placeholder="${placeholder}"` : "required"}></label>`;
  const sourceRoute = source => source ? "#filters/" + source.kind + "/" + encodeURIComponent(source.id) : "#filters";
  let visit = 0, timer;

  function leave() {
    visit++;
    clearTimeout(timer);
  }
  function notice(message, error = false) {
    el("notice").textContent = message;
    el("notice").classList.toggle("error", error);
  }
  function sourceLinks(source) {
    const id = source ? encodeURIComponent(source.id) : "";
    el("single").href = source?.kind === "collection" ? "#filter/collection/" + id : id ? "#filter/" + id : "#filter";
    el("experiments").href = source?.kind === "collection" ? "#experiments/collection/" + id : "#experiments";
    if (el("new")) el("new").href = sourceRoute(source);
  }

  async function open(mode, id) {
    leave();
    const v = visit, viewing = mode === "group" && Boolean(id);
    get("filter-training-groups").innerHTML = `<div class="history-header"><div><h1 id="ft-title">여러 필터</h1>
      <p class="fw-lede">한 번 설정한 TRAIN·VALID 분할과 센서 프로파일로 비교할 기법을 함께 학습합니다.</p></div>
      ${viewing ? '<a class="button secondary" id="ft-new" href="#filters">새 학습</a>' : ""}</div>
      <nav class="generation-modes" aria-label="필터 분석 방식"><a id="ft-single" href="#filter">단일 필터</a>
        <a href="#filters" aria-current="page">여러 필터</a><a id="ft-experiments" href="#experiments">실험 비교</a></nav>
      <section class="card dc-card exp-section"><div class="exp-saved">
        <label class="field"><span>저장된 일괄 학습</span><select id="ft-saved" disabled></select></label>
        <button type="button" class="button secondary" id="ft-refresh">기록 새로고침</button></div></section>
      <p id="ft-notice" class="history-notice" role="status"></p><div id="ft-content"></div>`;
    el("saved").onchange = () => {
      location.hash = el("saved").value ? "#filters/group/" + encodeURIComponent(el("saved").value) : "#filters";
    };
    async function catalog() {
      const [data] = await Promise.all([api(root), window.Stage9Training.loadOptionDefaults()]);
      if (v !== visit) return;
      el("saved").replaceChildren(new Option("새 학습", ""), ...data.groups.map(group =>
        new Option([group.name, window.Stage9Training.sensorStartLabel(group, group.methods?.some(m => m !== "c3")), window.Stage9Training.disturbanceLabel(group.options), window.Stage9Training.gateLabel(group.options), statusLabel[group.status], new Date(group.created_at).toLocaleString("ko-KR")]
          .filter(Boolean).join(" · "), group.id)));
      if (viewing) el("saved").value = id;
      el("saved").disabled = false;
      return data.methods;
    }
    let refreshDetail;
    el("refresh").onclick = async () => {
      if (!el("content").childElementCount) { await open(mode, id); return; }
      try {
        await catalog();
        if (v === visit && refreshDetail) await refreshDetail();
        else if (v === visit) notice("");
      } catch (error) { if (v === visit) notice(error.message, true); }
    };
    notice("학습 기록을 읽고 있습니다.");
    try {
      if (viewing) {
        const methods = await catalog();
        if (v !== visit) return;
        refreshDetail = groupView(v, id, methods);
        await refreshDetail();
      } else {
        const [methods, {sources}] = await Promise.all([catalog(), api("/api/stage9/sources")]);
        if (v !== visit) return;
        notice("");
        await builder(v, methods, sources, mode, id);
      }
    } catch (error) {
      if (v === visit) notice(error.status === 404 ? "일괄 학습 API를 찾을 수 없습니다. 서버를 다시 시작한 후 새로고침하세요." : error.message, true);
    }
  }

  async function builder(v, methods, sources, mode, id) {
    const {calibration, startChoices, startNote, uncappedNote, defaultSeed, validSeed, seedRange, sourceChecks, featureSettings, featureDefaults,
      sparseVariant, filmMethod, filterCounts, checked, diagnostic, diagnosticNote, affineNote, magGateHints,
      batchRollError, calibrationDefaults, disturbanceHint, trustedRollNote} = window.Stage9Training;
    const calibrationFields = Object.entries(calibration).map(([key, spec]) =>
      `<fieldset id="ft-${key}" class="ft-calibration"><legend>${spec.label}</legend>
        ${Object.entries(spec.choices).map(([value, label]) => `<label class="exp-choice">
          <input type="checkbox" name="${key}" value="${value}" ${value === calibrationDefaults[key] ? "checked" : ""}><span>${label}</span></label>`).join("")}</fieldset>`).join("");
    el("content").innerHTML = `<form id="ft-form"><section class="card dc-card exp-section">
      <h2>공통 학습 설정</h2><div class="exp-fields">
        <label class="field"><span>학습 데이터 · 고정 분할</span><select id="ft-source" required></select></label>
        <label class="field"><span>센서 프로파일</span><select id="ft-profile" required></select></label>
        <label class="field"><span>학습 이름</span><input id="ft-name" maxlength="100" placeholder="선택 입력"></label></div>
      <p id="ft-source-note" class="hint" role="status"></p><div id="ft-gracefo-info"></div>
      <div class="exp-fields"><fieldset id="ft-start-options" class="ft-calibration" aria-describedby="ft-start-note">
        <legend>초기화 방식</legend>${Object.entries(startChoices).map(([value, label]) => `<label class="exp-choice">
          <input type="checkbox" name="start" value="${value}"><span>${label}</span></label>`).join("")}
        <p class="hint" id="ft-start-note">${startNote}</p></fieldset>${window.Stage9Training.initialStateFields()}${calibrationFields}
        ${window.Stage9Training.scaleFields()}
        <label class="field"><span>시간 간격 입력</span><input type="checkbox" id="ft-gyro-dt"></label>
        <label class="field"><span>난수 시드</span><input id="ft-seed" value="${defaultSeed}" required
          aria-describedby="ft-seed-hint"><small id="ft-seed-hint">여러 시드는 11, 12, 13처럼 쉼표로 구분하세요.</small></label></div>
      <p class="hint" id="ft-uncapped-note" hidden>${uncappedNote}</p>
      <p class="hint">보정 NN 선택은 센서를 쓰는 기법에 함께 적용됩니다. 원시 센서 기법에서도 이득망 자세 단위 D를 사용합니다.</p>
      <p class="hint">${disturbanceHint} 묶음에서는 연계 기법(C6, C7)에만 적용합니다.</p>
      <div class="exp-fields">${window.Stage9Training.gateFields()}</div>
      <p class="hint">자력계 배율은 보정 NN을 고정하는 C4, C5에만 적용합니다.</p>
      <h3>필터 조합</h3>
      <p class="hint">전달 특징·대조군·정규화·전달 방식은 같은 묶음 안의 FiLM 기법(C5, C7) 학습으로 들어가며 공통 센서를 함께 씁니다.</p>
      <div id="ft-feature-rows"></div>
      <button class="button secondary" type="button" id="ft-feature-add">조합 추가</button>
      <div class="exp-fields">${Object.entries(featureSettings).map(([key, spec]) =>
        `<fieldset id="ft-${key}" class="ft-calibration"><legend>${spec.label}</legend>
          ${Object.entries(spec.choices).map(([value, [label]]) => `<label class="exp-choice">
            <input type="checkbox" name="${key}" value="${value}" ${value === featureDefaults[key] ? "checked" : ""}>
            <span>${label}</span></label>`).join("")}</fieldset>`).join("")}</div>
      <p id="ft-trusted-roll-note" class="hint" hidden>${trustedRollNote}</p>
      <p id="ft-affine-note" class="hint" hidden>${affineNote}</p>
      ${magGateHints}
      <p id="ft-diagnostic-note" class="hint" hidden>${diagnosticNote}</p></section>
      <section class="card dc-card exp-section"><div class="section-bar"><h2>학습할 기법</h2>
        <div class="dc-actions"><button class="button secondary" type="button" id="ft-all">전체 선택</button>
        <button class="button secondary" type="button" id="ft-none">선택 해제</button></div></div>
      <div id="ft-methods" class="ft-methods">${methods.map(method => `<label class="exp-choice">
        <input type="checkbox" name="method" value="${esc(method.id)}" checked><span>${esc(method.label)}</span></label>`).join("")}</div>
      <p class="hint">실험 비교에는 학습이 필요 없는 원시 MEKF를 기준으로 함께 넣습니다.</p></section>
      <section class="card dc-card exp-section"><details><summary>학습 예산</summary><div class="exp-fields">
        ${numberField("pretrain_updates","공유 센서 사전학습 횟수",300,1)}${numberField("batch","배치 크기",128,1)}
        ${numberField("passes","TRAIN 반복 횟수",1,1)}${numberField("rounds","기법당 실행 라운드","",1,"전체 일정")}
        ${numberField("warmup","연계 학습 warmup 라운드","",0,"자동 (최대 100)")}${numberField("validate_every","검증 간격 (라운드)",200,1)}
        ${numberField("threads","CPU 스레드",1,1)}${numberField("cache_mib","창 캐시 상한 (MiB)",1024,0)}</div></details>
      <label class="exp-choice"><input type="checkbox" name="evaluate_valid" id="ft-evaluate" checked>학습이 끝나면 VALID 전체 평가</label>
      <p id="ft-plan" class="hint" role="status"></p><button class="button primary" type="submit" id="ft-start" disabled>선택한 필터 일괄 학습</button>
      <p class="history-notice error" id="ft-create-error" role="status"></p></section></form>`;
    let info, sourceRequest = 0, sending = false, lastSubmission;
    const choices = () => Array.from(el("methods").querySelectorAll(":checked"), node => node.value);
    const val = key => el(key).value === "" ? null : el(key).valueAsNumber;
    const setEnabled = (key, enabled) => { el(key).disabled = !enabled; };
    function addRow(first = false) {
      const row = document.createElement("fieldset");
      row.className = "ft-calibration ft-feature-row";
      row.dataset.role = "feature-row";
      row.innerHTML = `<legend>전달 특징</legend>${sourceChecks(first)}
        <button class="button secondary" type="button" data-action="remove-variant">삭제</button>`;
      el("feature-rows").append(row);
      row.querySelector("button").onclick = () => {
        row.remove();
        update();
      };
      return row;
    }
    addRow(true);
    el("feature-add").onclick = () => {
      addRow().querySelector("input").focus();
      update();
    };
    function filterCombinations(chosen) {
      const rows = Array.from(el("feature-rows").children, row => checked(row));
      const controls = checked(el("feature_control")), norms = checked(el("feature_norm"));
      const injections = checked(el("injection"));
      const variants = [];
      for (const sources of rows) for (const control of controls) for (const norm of norms) {
        for (const injection of injections) variants.push(sparseVariant(sources, control, norm, injection));
      }
      const counts = filterCounts(chosen, variants), total = Object.values(counts).reduce((a, b) => a + b, 0);
      const breakdown = Object.entries(counts).map(([method, count]) => method.toUpperCase() + " " + count).join(" + ");
      const label = `묶음마다 필터 학습 ${total}개` + (breakdown ? " = " + breakdown : "");
      const nondefault = variants.some(variant => Object.keys(variant).length);
      let error = "";
      if (!rows.length || rows.some(s => !s.length)) error = "각 줄에서 전달 특징을 하나 이상 선택하세요.";
      else if (new Set(rows.map(s => s.join("+"))).size !== rows.length) error = "같은 전달 특징 조합이 중복되었습니다.";
      else if (!controls.length || !norms.length) error = "대조군과 특징 정규화를 각각 하나 이상 선택하세요.";
      else if (!injections.length) error = "전달 방식을 하나 이상 선택하세요.";
      else if (nondefault && !chosen.some(filmMethod)) error = "필터 조합을 적용하려면 FiLM 기법(C5, C7)을 선택하세요.";
      else if (total > 32) error = "묶음마다 필터 학습은 최대 32개입니다.";
      else if (controls.includes("batch_roll")) error = batchRollError(info, val("batch"));
      return {error, label, variants, nondefault};
    }
    function combination(chosen) {
      const sensor = chosen.some(key => key !== "c3");
      const selected = {};
      for (const [key, spec] of Object.entries(calibration)) {
        const enabled = spec.jointOnly ? chosen.includes("c6") || chosen.includes("c7") : sensor;
        el(key).disabled = !enabled;
        selected[key] = enabled ? checked(el(key)) : [calibrationDefaults[key]];
      }
      const tokens = el("seed").value.split(",").map(value => value.trim());
      const seeds = tokens.map(Number);
      selected.seed = seeds;
      const frozen = chosen.some(method => method === "c4" || method === "c5");
      selected.start = checked(el("start-options"));
      const trusted = selected.start.includes("trusted60");
      const roll = el("feature_control").querySelector('[value="batch_roll"]');
      roll.disabled = trusted && !roll.checked;
      el("trusted-roll-note").hidden = !trusted;
      const reason = roll.checked ? trustedRollNote : window.Stage9Training.trustedReason(frozen, info, el("profile").value);
      const startForm = window.Stage9Training;
      el("start-note").textContent = [startNote, reason, startForm.missingStartNote(info)].filter(Boolean).join(" ");
      for (const box of el("start-options").querySelectorAll("input")) {
        if (startForm.recordedStart(box.value)) {
          box.disabled = !info?.recorded_starts?.includes(box.value);
          if (box.disabled) box.checked = false;
        } else box.disabled = (box.value === "trusted60" ? Boolean(reason) : !frozen && box.value !== "raw60") && !box.checked;
      }
      selected.start = checked(el("start-options"));
      const stateFields = el("form").querySelector("[data-initial-fields]");
      const stateError = startForm.updateInitialFields(stateFields, selected.start, info, true);
      const count = Object.values(selected).reduce((n, values) => n * values.length, 1);
      let error = "";
      if (tokens.some((token, i) => !/^\d+$/.test(token) || !validSeed(seeds[i])))
        error = `난수 시드를 ${seedRange}로 적고 쉼표로 구분하세요.`;
      else if (new Set(seeds).size !== seeds.length) error = "난수 시드 목록에 같은 값이 있습니다.";
      else if (!selected.mag_disturbance_loss.length) error = "자력계 교란 초 처리 방식을 하나 이상 선택하세요.";
      else if (!selected.start.length) error = "초기화 방식을 하나 이상 선택하세요.";
      else if (selected.start.includes("trusted60") && reason) error = reason;
      else if (!frozen && selected.start.some(start => start !== "raw60" && !startForm.recordedStart(start)))
        error = "선택한 초기화 방식을 쓰려면 센서 고정 Split(C4, C5)을 선택하세요. 다른 기법만 실행하려면 원시 60초 초기화 (기존 방식)나 자료에 저장한 시작 자세를 선택하세요.";
      else if (!count) error = "자이로와 자력계 보정 NN을 하나 이상 선택하세요.";
      else if (count > 64) error = "한 번에 만들 수 있는 묶음은 최대 64개입니다.";
      const usesCNN = sensor && selected.gyro_nn.some(mode => mode !== "affine");
      const dt = el("gyro-dt");
      dt.disabled = !usesCNN || selected.gyro_nn.includes("affine");
      if (dt.disabled) dt.checked = false;
      const scales = startForm.scaleForm(el("form").querySelector("[data-scales]"), usesCNN, chosen.some(key => key !== "c2"));
      const options = {...scales.options};
      if (dt.checked) options.gyro_dt_input = "normalized";
      if (selected.start.some(startForm.recordedStart)) options.initial_state = startForm.initialStateValues(stateFields);
      for (const [key, values] of Object.entries(selected)) {
        if (values.length > 1) options[key] = values;
        else if (key === "start" || values[0] !== (key === "seed" ? defaultSeed : calibrationDefaults[key])) options[key] = values[0];
      }
      const filters = filterCombinations(chosen);
      const gate = window.Stage9Training.gateState(el("form"), frozen,
        chosen.includes("c5") && filters.variants.some(v => v.injection === "gain_sigmoid"), info, el("profile").value);
      Object.assign(options, gate.options);
      if (filters.nondefault) options.filter_variants = filters.variants;
      const uncapped = selected.gyro_nn.includes("legacy_uncapped");
      el("uncapped-note").hidden = !uncapped;
      if (uncapped && filters.variants.some(variant => variant.feature_sources?.includes("calibrator"))) error = uncappedNote;
      el("affine-note").hidden = !(selected.gyro_nn.includes("affine") && chosen.some(filmMethod));
      el("diagnostic-note").hidden = !filters.variants.some(diagnostic);
      const lossCount = selected.mag_disturbance_loss.length > 1 ? ` × 교란 초 처리 ${selected.mag_disturbance_loss.length}` : "";
      const label = `묶음 ${count}개 = 자이로 ${selected.gyro_nn.length} × 자력계 ${selected.mag_nn.length} × 시드 ${seeds.length} × 초기화 ${selected.start.length}${lossCount}`;
      return {count, error:info?.unavailable_reason || error || stateError || scales.error || filters.error || gate.error, options, label:label + " · " + filters.label};
    }
    function update() {
      const chosen = choices(), combos = combination(chosen);
      const gain = chosen.some(key => key !== "c2"), sensor = chosen.some(key => key !== "c3");
      const joint = chosen.includes("c6") || chosen.includes("c7");
      setEnabled("pretrain_updates", sensor);
      for (const key of ["passes","rounds","validate_every"]) setEnabled(key, gain);
      setEnabled("warmup", joint);
      const starts = checked(el("start-options"));
      const direct = starts.some(window.Stage9Training.recordedStart) || (starts.includes("direct") && chosen.some(method => method === "c4" || method === "c5"));
      const aligned = starts.some(start => !window.Stage9Training.startsAtZero(start)) ||
        (starts.includes("direct") && (joint || chosen.includes("c3")));
      const batches = info && val("batch") > 0 ? Math.ceil(info.train_windows / val("batch")) * val("passes") : 0;
      const total = batches * ((info?.window_s || 0) - (direct && !aligned ? 0 : 60)) / 10;
      const directTotal = batches * (info?.window_s || 0) / 10;
      const rounds = val("rounds") ?? total;
      const warmup = val("warmup") ?? Math.min(100, rounds - 1);
      const invalid = gain && info && (rounds > total || (joint && rounds <= warmup));
      const parts = [combos.label, `${chosen.length}개 기법 선택`];
      if (sensor) parts.push(combos.count > 1 ? "묶음마다 센서 사전학습 1회 공유" : "센서 사전학습 1회 공유");
      if (gain && total) {
        if (direct && aligned) parts.push(`60초 초기화 이득망당 ${rounds} / ${total}라운드 · 직접 시작 이득망당 ${val("rounds") ?? directTotal} / ${directTotal}라운드`);
        else parts.push(`이득망당 ${rounds} / ${total}라운드`);
      }
      if (joint && total) parts.push(`warmup ${warmup}라운드`);
      if (invalid) parts.push(rounds > total ? "전체 일정 이하로 라운드를 설정하세요." : "warmup을 실행 라운드보다 작게 설정하세요.");
      if (combos.error) parts.push(combos.error);
      el("plan").textContent = parts.join(" · ");
      el("start").disabled = sending || !info || !chosen.length || !el("profile").value || invalid || Boolean(combos.error);
      el("start").textContent = sending ? "학습 등록 중…" : "선택한 필터 일괄 학습";
    }
    async function loadSource() {
      const ticket = ++sourceRequest;
      info = null; el("gracefo-info").replaceChildren();
      const source = sources.find(item => sourceKey(item) === el("source").value);
      sourceLinks(source?.asset_id ? null : source);
      el("profile").replaceChildren();
      el("create-error").textContent = "";
      el("source-note").textContent = source ? "고정 분할을 확인하고 있습니다." : "TRAIN·VALID가 있는 데이터나 묶음을 선택하세요.";
      update();
      if (!source) return;
      try {
        const params = new URLSearchParams({kind:source.kind, id:source.id, include_pretrained:"false"});
        const row = source.asset_id ? source : await api("/api/stage9/source?" + params);
        if (v !== visit || ticket !== sourceRequest) return;
        info = row;
        window.Stage9Training.configureScales(el("form").querySelector("[data-scales]"), row);
        el("gracefo-info").innerHTML = window.GracefoData?.markup(row.gracefo) || "";
        el("profile").replaceChildren(...row.profiles.map(p => new Option(p, p)));
        if (row.profiles.includes("MTI2_COMMON_SPEC")) el("profile").value = "MTI2_COMMON_SPEC";
        el("source-note").textContent = row.unavailable_reason || `${row.window_s}초 창 · TRAIN ${row.train_windows.toLocaleString()}개 · 선택 VALID ${row.validation_windows.toLocaleString()}개`;
        update();
      } catch (error) { if (v === visit && ticket === sourceRequest) el("source-note").textContent = error.message; }
    }
    const placement = window.ClusterPlacement.mount(el("start"), "train_group");
    sources = await window.ClusterPlacement.sources(placement, sources);
    if (v !== visit) return;
    el("source").replaceChildren(...sources.map(item => new Option(item.label, sourceKey(item))));
    if (id && ["dataset","collection"].includes(mode)) {
      const key = mode + ":" + id;
      if (sources.some(s => sourceKey(s) === key)) el("source").value = key;
      else {
        el("source").prepend(new Option("요청한 데이터가 없습니다 · 다시 선택", ""));
        el("source").value = "";
      }
    } else if (sources.some(s => sourceKey(s) === "dataset:project-600s")) el("source").value = "dataset:project-600s";
    el("source").onchange = loadSource;
    el("form").oninput = update;
    for (const key of ["all","none"]) el(key).onclick = () => {
      for (const box of el("methods").querySelectorAll("input")) box.checked = key === "all";
      update();
    };
    el("form").onsubmit = async event => {
      event.preventDefault();
      if (el("start").disabled || !el("form").reportValidity()) return;
      const selected = choices(), combos = combination(selected);
      if (combos.error) { update(); return; }
      const payload = {source_kind:info.kind, source_id:info.id, profile:el("profile").value,
        methods:selected, name:el("name").value.trim(), ...combos.options};
      if ((combos.count > 1 || payload.filter_variants) && !payload.name && info.asset_id) payload.name = (info.alias?.display_name || info.label).slice(0, 100);
      for (const key of ["batch","threads","cache_mib","pretrain_updates","passes","rounds","warmup","validate_every"])
        if (!el(key).disabled) payload[key] = val(key);
      if (el("evaluate").checked) payload.evaluate_valid = true;
      const signature = JSON.stringify([payload, placement.target?.value || ""]);
      if (lastSubmission?.signature !== signature) lastSubmission = {signature, id:Array.from(
        crypto.getRandomValues(new Uint8Array(16)), byte => byte.toString(16).padStart(2,"0")).join("")};
      sending = true;
      update();
      el("create-error").textContent = "";
      try {
        const request = {...payload, request_id:lastSubmission.id};
        const preview = await post(root + "/expand", request);
        if (v !== visit) return;
        const remote = window.ClusterPlacement.intercept(el("start"), payload, info, preview.groups);
        if (remote) { await remote; sending = false; update(); return; }
        if (!await window.ClusterPlacement.confirmLocal(payload, preview.groups) || v !== visit) {
          sending = false;
          if (v === visit) update();
          return;
        }
        const result = await post(root, request);
        const first = result.groups ? result.groups[0] : result;
        if (v === visit) location.hash = "#filters/group/" + encodeURIComponent(first.id);
      } catch (error) {
        if (v === visit) { sending = false; update(); el("create-error").textContent = error.message; }
      }
    };
    loadSource();
  }

  function groupView(v, id, methods) {
    const labels = new Map(methods.map(method => [method.id,method.label]));
    const endpoint = root + "/" + encodeURIComponent(id);
    let ticket = 0, cancelling = false;
    el("content").innerHTML = `<section class="card dc-card exp-section"><h2 id="ft-run-name">학습 진행</h2>
      <p class="hint" id="ft-scope"></p><p role="status" id="ft-progress"></p>
      <div class="exp-table-scroll"><table class="exp-table"><thead><tr><th scope="col">기법</th><th scope="col">상태</th>
        <th scope="col">학습 기록</th></tr></thead><tbody id="ft-jobs"></tbody></table></div>
      <div class="dc-actions ft-actions"><a class="button" id="ft-compare" hidden>이 필터로 실험 비교</a>
        <span id="ft-evaluations"></span><button type="button" class="button secondary" id="ft-cancel" hidden>남은 학습 중단</button></div></section>
      <details class="card dc-card exp-section" id="ft-curves" hidden><summary>학습 곡선</summary>
        <p class="hint" id="ft-curve-status" role="status"></p><div id="ft-overlay"></div>
        <label class="field"><span>자세히 볼 실행</span><select id="ft-curve-run"></select></label>
        <div id="ft-curve-detail"></div></details>`;
    const cached = new Map();
    let curveJobs = [], curveTicket = 0;
    function curveDetail() {
      const id = el("curve-run").value, row = cached.get(id);
      if (row?.data) window.TrainingCurves.show(el("curve-detail"), row.data, id);
      else el("curve-detail").textContent = row?.error || "학습 곡선을 읽고 있습니다.";
    }
    async function refreshCurves() {
      const n = ++curveTicket;
      if (!el("curves").open || !curveJobs.length) return;
      const rows = [];
      el("curve-status").textContent = "학습 곡선을 읽고 있습니다.";
      for (const job of curveJobs) {
        let row = cached.get(job.run_id);
        if (!row?.data || row.status !== job.status || ["queued","running"].includes(job.status)) {
          try { row = {data:await window.TrainingCurves.load(job.run_id), status:job.status}; }
          catch (e) { row = {error:e.message}; }
          if (v !== visit || n !== curveTicket) return;
          cached.set(job.run_id, row);
        }
        rows.push({label:job.label, data:row.data || {}, error:row.error});
      }
      if (v !== visit || n !== curveTicket) return;
      window.TrainingCurves.overlay(el("overlay"), rows);
      curveDetail();
      el("curve-status").textContent = "";
    }
    el("curves").ontoggle = refreshCurves;
    el("curve-run").onchange = curveDetail;
    async function refresh() {
      const n = ++ticket;
      clearTimeout(timer);
      try {
        const group = await api(endpoint);
        if (group.jobs.some(j => j.evaluation?.node_id)) await window.ModelEvaluation.loadNodeNames();
        if (v !== visit || n !== ticket) return;
        notice("");
        sourceLinks(group.source);
        const selected = new Set(group.methods), jobs = group.jobs;
        const pending = jobs.some(j => ["queued","running"].includes(j.status));
        const requestedJobs = jobs.filter(j => selected.has(j.method));
        const done = requestedJobs.filter(j => j.status === "done").length;
        el("run-name").textContent = group.name;
        const settings = window.Stage9Training.optionLabel(group, true, group.methods.some(method => method !== "c3"));
        const variants = group.filter_variants ? ` · 필터 조합 ${group.filter_variants.length}개` : "";
        const valid = jobs.some(job => job.gracefo && job.status === "done") && Number.isInteger(group.source.validation_windows)
          ? ` · 모델 선택 VALID ${group.source.validation_windows}창` : "";
        el("scope").textContent = `${group.source.label} · ${group.profile} · ${group.source.window_s}초 창 · ${settings}${variants}${valid}`;
        el("progress").textContent = `선택한 학습 작업 ${requestedJobs.length}개 중 ${done}개 완료`;
        curveJobs = [];
        el("jobs").innerHTML = jobs.map(job => {
          const p = job.progress || {}, r = job.result || {}, notes = [];
          if (p.round != null) notes.push(`이득 학습 ${p.round}/${job.request.rounds}라운드`);
          else if (p.pretrain_step != null) notes.push(`사전학습 ${p.pretrain_step}/${job.request.pretrain_updates}회`);
          if (r.best_round != null) notes.push(`선택 라운드 ${r.best_round}`);
          if (r.selected_step != null) notes.push(`센서 선택 step ${r.selected_step}`);
          const rms = r.best_rms_deg ?? p.val_rms;
          if (Number.isFinite(rms)) notes.push(`VALID RMS ${rms.toFixed(4)}°`);
          const evaluating = ["queued","running"].includes(job.evaluation?.state);
          const state = evaluating ? window.Stage9Training.evaluationText(job) : statusLabel[job.status] || job.status;
          if (job.evaluation && !evaluating) notes.push(window.Stage9Training.evaluationText(job));
          if (job.error) notes.push(window.Stage9Training.errorText(job.error));
          if (job.worker_log) notes.push("작업 기록 파일 · " + job.worker_log);
          const method = selected.has(job.method) ? labels.get(job.method) || job.method : "공유 센서 사전학습";
          const label = window.Stage9Training.filmMethod(job.method)
            ? method + " · " + window.Stage9Training.variantLabel(job.request) : method;
          const condition = [label, window.Stage9Training.scaleLabel(job.request, job.method !== "c3", job.method !== "c2"), window.Stage9Training.sensorStartLabel(job.request, job.method !== "c3"), window.Stage9Training.disturbanceLabel(job.request), window.Stage9Training.gateLabel(job.request)].filter(Boolean).join(" · ");
          if (job.run_id) curveJobs.push({run_id:job.run_id, status:job.status,
            label:[label, window.Stage9Training.disturbanceLabel(job.request), window.Stage9Training.gateLabel(job.request)].filter(Boolean).join(" · ")});
          return `<tr><th scope="row">${esc(condition)}</th><td>${esc(state)}</td>
            <td>${esc(notes.join(" · ") || "—")}</td></tr>`;
        }).join("");
        const choice = el("curve-run").value;
        el("curves").hidden = !curveJobs.length;
        el("curve-run").replaceChildren(...curveJobs.map(j => new Option(j.label, j.run_id)));
        if (curveJobs.some(j => j.run_id === choice)) el("curve-run").value = choice;
        const models = jobs.map(job => window.ModelEvaluation.forJob(job, job.name || labels.get(job.method) || job.method));
        for (const [i, row] of Array.from(el("jobs").rows).entries())
          window.ModelEvaluation.actions(row.cells[2], [models[i]], {refresh});
        el("evaluations").replaceChildren();
        window.ModelEvaluation.actions(el("evaluations"), models, {bulk:true, refresh});
        el("compare").hidden = done !== requestedJobs.length || !done;
        el("compare").href = "#experiments/group/" + encodeURIComponent(group.id);
        if (!el("compare").hidden) el("experiments").href = el("compare").getAttribute("href");
        el("cancel").hidden = !pending;
        el("cancel").disabled = cancelling;
        await refreshCurves();
        if (v !== visit || n !== ticket) return;
        if ((pending || jobs.some(j => ["queued","running"].includes(j.evaluation?.state))) && !cancelling) timer = setTimeout(refresh, 2000);
      } catch (error) {
        if (v !== visit || n !== ticket) return;
        notice(error.message, true);
        if (error.status !== 404 && !cancelling) timer = setTimeout(refresh, 5000);
      }
    }
    el("cancel").onclick = async () => {
      if (cancelling || !window.confirm("진행 중인 학습과 대기 중인 학습을 중단할까요?")) return;
      cancelling = true; ++ticket; clearTimeout(timer);
      el("cancel").disabled = true;
      let failure = "";
      try { await post(endpoint + "/cancel", {}); } catch (error) { failure = error.message; }
      if (v !== visit) return;
      cancelling = false; await refresh();
      if (v === visit && failure) notice(failure, true);
    };
    return refresh;
  }
  return {open, leave};
})();
