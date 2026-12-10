"use strict";

window.ExperimentReport = (() => {
  const el = name => document.getElementById("er-" + name);
  const fmt = x => Number.isFinite(x) ? x.toLocaleString("ko-KR", {maximumFractionDigits: 4}) : "—";
  const signed = x => x > 0 ? "+" + fmt(x) : fmt(x);
  const option = (label,id) => new Option(label,id);
  const fields = {spacecraft:"위성",attitude_model:"자세 모델",window_s:"창 길이 (초)",gyro_profile:"Gyro 프로파일",mag_profile:"Mag 프로파일"};
  const windowKey = r => r.dataset_id + "/" + r.window_id;
  const groupValue = x => String(x ?? "미기록");
  let revision = 0, record, report, scenarioNames, scope, condition, page, paired, matched, filteredRows;
  const pageSize = 30;
  function conditionLabel(condition) {
    const {label, scale_description: description} = condition;
    return description && !label.endsWith(description) ? label + " · " + description : label;
  }
  function leave() {
    revision++;
    window.ExperimentCharts?.leave();
  }
  function base() { return "/api/experiments/" + encodeURIComponent(record.id); }
  async function open(r, reference = r.reference_id) {
    leave();
    const v = revision;
    record = r;
    const host = document.getElementById("exp-report");
    host.textContent = "창별 결과를 읽는 중…";
    try {
      const [result, col] = await Promise.all([
        api(base() + "/results?" + new URLSearchParams({reference_id:reference})),
        api("/api/collections/" + encodeURIComponent(r.collection_id)),
        r.conditions.some(c => c.stage9) && window.Stage9Training.loadOptionDefaults()]);
      if (v !== revision) return;
      report = result; scope = null; page = 0;
      condition = r.conditions.find(c => c.id === condition && c.id !== reference)?.id ||
        r.conditions.find(c => c.id !== reference)?.id || reference;
      scenarioNames = new Map();
      for (const m of col.members) {
        if (!scenarioNames.has(m.scenario_id)) scenarioNames.set(m.scenario_id, m.epoch_utc ? `${m.spacecraft || m.label} · ${m.epoch_utc}` : m.label);
      }
      paired = new Map(report.rows.filter(row => row.condition_id === reference).map(row => [windowKey(row),row]));
      const counts = new Map();
      for (const row of report.rows) {
        if (row.status !== "done" || !Number.isFinite(row.metrics?.common_rmse_deg)) continue;
        const key = windowKey(row);
        counts.set(key,(counts.get(key) || 0) + 1);
      }
      matched = new Set([...counts].filter(([,n]) => n === r.conditions.length).map(([key]) => key));
      const trained = [...new Map(r.conditions.filter(c => c.stage9).map(c => [c.stage9.id,c.stage9])).values()];
      host.innerHTML = `<section class="card dc-card exp-section"><div class="section-bar"><h2>조건별 성능</h2>
          <div class="dc-actions"><a class="button secondary" href="${base()}/windows.csv?reference_id=${encodeURIComponent(reference)}" download>창별 CSV</a>
          <a class="button secondary" href="${base()}/scenarios.csv?reference_id=${encodeURIComponent(reference)}" download>시나리오별 CSV</a></div></div>
        <div class="exp-fields"><label class="field"><span>비교 기준</span><select id="er-reference"></select></label></div>
        <p id="er-summary-note" class="hint"></p>
        <div class="exp-table-scroll"><table class="dc-counts exp-table"><thead><tr>
          <th scope="col">기법</th><th scope="col">평가 초기화</th><th scope="col">추적 RMSE (°)</th>${trained.length ? '<th scope="col">창 전체 RMSE (°)</th>' : ""}
          <th scope="col">기준 대비 Δ (°)</th><th scope="col">Δ 95% 구간 (°)</th>
          <th scope="col">개선 시나리오</th><th scope="col">60초 오차 (°)</th><th scope="col">창 P95 평균 (°)</th><th scope="col">최종 오차 (°)</th>
          <th scope="col">성공 / 시도</th><th scope="col">실패율</th><th scope="col">추적 표본 없음</th>
        </tr></thead><tbody id="er-summary"></tbody></table></div>
        ${trained.length ? `<details class="exp-settings"><summary>모델 학습 기록</summary>
          <p class="hint">평가 입력 · Gyro ${esc(r.gyro_profile)} · Mag ${esc(r.mag_profile)}</p>
          <div class="exp-table-scroll"><table class="dc-counts exp-table"><thead><tr>
          <th>학습된 모델</th><th>학습 프로파일</th><th>학습 옵션</th><th>센서</th><th>FiLM</th><th>Warmup (round)</th>
          <th>사전학습 선택 / 전체 step</th><th>이득 선택 round</th></tr></thead>
          <tbody>${trained.map(run => `<tr><th scope="row">${esc(window.Stage9Training.methodLabel(run, false))}</th><td>${esc(run.profile)}</td>
          <td>${esc(window.Stage9Training.optionLabel(run, true, run.kind === "sensor" || run.sensor_nn))}</td>
          <td>${run.kind === "sensor" ? "사전학습" : run.joint ? "연계 학습" : run.sensor_nn ? "고정" : "원시값"}</td>
          <td>${run.features ? "켬" : "끔"}</td><td>${run.joint ? fmt(run.warmup) : "—"}</td>
          <td>${fmt(run.selected_step)} / ${fmt(run.pretrain_updates)}</td><td>${fmt(run.best_round)}</td></tr>`).join("")}</tbody></table></div></details>` : ""}</section>
        <section class="card dc-card exp-section"><h2>운용 조건별 비교</h2>
          <div class="exp-fields"><label class="field"><span>조건으로 묶기</span><select id="er-stratum"></select></label></div>
          <div class="exp-table-scroll" id="er-strata"></div></section>
        <section class="card dc-card exp-section"><h2>시나리오와 시간창</h2>
          <div class="exp-fields"><label class="field"><span>살펴볼 기법</span><select id="er-condition"></select></label>
          <label class="field"><span>시간창 정렬</span><select id="er-sort">
            <option value="best">개선이 큰 순</option><option value="worst">악화가 큰 순</option><option value="failure">실패한 창 먼저</option></select></label></div>
          <div id="er-scope" class="exp-scope"></div><details class="exp-scenes"><summary>시나리오별 차이 분포</summary><div id="er-distribution"></div></details>
          <p id="er-window-count" class="hint"></p>
          <div class="exp-table-scroll"><table class="dc-counts exp-table"><thead><tr><th>데이터셋 · 시간창</th><th>센서 시드</th><th>RMSE (°)</th>
          <th>Δ (°)</th><th>60초 오차 (°)</th><th>최종 오차 (°)</th><th>공통 표본</th><th>평가 상태</th><th>시계열</th></tr></thead><tbody id="er-windows"></tbody></table></div>
          <div class="exp-pages"><button type="button" class="button secondary" id="er-prev">이전</button><span id="er-page"></span><button type="button" class="button secondary" id="er-next">다음</button></div></section>
        <div id="er-chart-host"></div>`;
      el("reference").replaceChildren(...r.conditions.map(c => option(conditionLabel(c),c.id)));
      el("reference").value = reference;
      el("reference").onchange = () => open(r,el("reference").value);
      const intervalNote = report.ci_unavailable_reason ||
        `95% 구간은 독립 그룹 ${report.ci_min_groups || 10}개 이상에서 산출합니다.`;
      el("summary-note").textContent = `전체 기법의 공통 추적 창 ${fmt(report.common_windows)}개 · 시나리오 그룹 ${fmt(report.summary[0]?.group_count)}개 · 시나리오 동일 가중 평균 · Δ = 후보 − 기준 (음수면 개선). ${intervalNote}`;
      const configs = new Map(r.conditions.map(c => [c.id, c]));
      el("summary").innerHTML = report.summary.map(item => {
        const interval = item.ci95_deg ? item.ci95_deg.map(signed).join(" ~ ") : "—";
        const config = configs.get(item.condition_id);
        const initial = config?.config?.initial ?? (config?.stage9 ? "raw60" : null);
        const warning = window.Stage9Training.startWarning(config?.stage9, initial);
        const fallback = item.fallback_windows == null ? "" : ` · 모든 초로 시작한 창 ${fmt(item.fallback_windows)}개`;
        return `<tr><th scope="row"><button class="exp-link" data-condition="${esc(item.condition_id)}">${esc(config ? conditionLabel(config) : item.label)}</button>${fallback}${window.FilterExperiments.ruleHint(config?.config?.rule_gate)}</th>
          <td>${initial ? esc(window.Stage9Training.startLabel(initial)) : "—"}${config?.config?.initial_state ? `<p class="hint">${esc(window.Stage9Training.stateDescription(config.config.initial_state))}</p>` : ""}${warning ? `<p class="hint">${esc(warning)}</p>` : ""}</td>
          <td>${fmt(item.rmse_deg)}</td>${trained.length ? `<td>${fmt(item.window_rmse_deg)}</td>` : ""}<td>${signed(item.delta_deg)}</td><td>${interval}</td>
          <td>${Number.isFinite(item.improved_fraction) ? fmt(100 * item.improved_fraction) + "%" : "—"} / ${fmt(item.scenario_count)}개</td>
          <td>${fmt(item.error_at_60_deg)}</td><td>${fmt(item.p95_deg)}</td><td>${fmt(item.final_deg)}</td>
          <td>${fmt(item.successful)} / ${fmt(item.attempted)}</td><td>${item.attempted ? fmt(100 * item.failed / item.attempted) + "%" : "—"}</td><td>${fmt(item.no_tracking)}</td></tr>`;
      }).join("");
      el("condition").replaceChildren(...r.conditions.map(c => option(conditionLabel(c),c.id)));
      el("condition").value = condition;
      el("stratum").replaceChildren(...Object.entries(fields).map(([key,label]) => option(label,key)));
      el("stratum").onchange = () => { scope = null; renderStrata(); updateWindows(); };
      el("condition").onchange = () => { condition = el("condition").value; updateWindows(); };
      el("sort").onchange = updateWindows;
      el("prev").onclick = () => { page--; renderWindows(); };
      el("next").onclick = () => { page++; renderWindows(); };
      el("summary").onclick = event => {
        const button = event.target.closest("[data-condition]");
        if (button) focusWindows(button.dataset.condition,null);
      };
      el("strata").onclick = event => {
        const b = event.target.closest("[data-condition]");
        if (b) focusWindows(b.dataset.condition,{field:el("stratum").value,value:b.dataset.value});
      };
      el("scope").onclick = () => { scope = null; updateWindows(); };
      el("windows").onclick = event => {
        const b = event.target.closest("[data-row]");
        if (!b) return;
        const row = filteredRows[Number(b.dataset.row)];
        window.ExperimentCharts.selectWindow(row.dataset_id,row.window_id,[reference,condition]);
      };
      renderStrata(); updateWindows();
      window.ExperimentCharts.mount(el("chart-host"),r,col,report.rows,reference,condition);
    } catch (error) {
      if (v === revision) host.textContent = error.message;
    }
  }
  function focusWindows(id, filter) {
    condition = id; scope = filter;
    el("condition").value = id;
    updateWindows();
    el("condition").focus();
    el("condition").scrollIntoView({block:"center"});
  }
  function renderStrata() {
    const items = report.strata.filter(item => item.field === el("stratum").value);
    const values = [...new Set(items.map(item => groupValue(item.value)))];
    if (!values.length) { el("strata").textContent = "공통 추적 창이 없습니다."; return; }
    const cells = new Map(items.map(i => [JSON.stringify([i.condition_id,groupValue(i.value)]),i]));
    el("strata").innerHTML = `<table class="dc-counts exp-table"><caption>기준 대비 Δ (°) · 공통 창 수</caption><thead><tr><th>기법</th>
      ${values.map(v => `<th>${esc(v)}</th>`).join("")}</tr></thead><tbody>${record.conditions.map(c =>
      `<tr><th scope="row">${esc(conditionLabel(c))}</th>${values.map(value => {
        const i = cells.get(JSON.stringify([c.id,value]));
        return i ? `<td><button class="exp-link" data-condition="${esc(c.id)}" data-value="${esc(value)}">${signed(i.delta_deg)}° · ${fmt(i.windows)}창</button></td>` : "<td>—</td>";
      }).join("")}</tr>`).join("")}</tbody></table>`;
  }
  function delta(row) {
    const a = row.metrics?.common_rmse_deg, b = paired.get(windowKey(row))?.metrics?.common_rmse_deg;
    return Number.isFinite(a) && Number.isFinite(b) ? a - b : null;
  }
  function updateWindows() {
    page = 0;
    const sort = el("sort").value;
    filteredRows = report.rows.filter(r => r.condition_id === condition &&
      (!scope || (matched.has(windowKey(r)) && groupValue(r[scope.field]) === scope.value)));
    filteredRows.sort((a,b) => {
      if (sort === "failure" && a.status !== b.status) return a.status === "failed" ? -1 : 1;
      const x = delta(a), y = delta(b);
      if (x === null || y === null) return Number(x === null) - Number(y === null);
      return sort === "worst" ? y-x : x-y;
    });
    el("scope").innerHTML = scope ? `<button class="button secondary">${esc(fields[scope.field])} · ${esc(scope.value)} ×</button>` : "";
    const scenes = report.scenarios.filter(s => s.condition_id === condition && Number.isFinite(s.delta_deg));
    const limit = Math.max(0.001,...scenes.map(s => Math.abs(s.delta_deg)));
    el("distribution").innerHTML = scenes.length ? `<p class="hint">전체 공통 창에서 계산한 시나리오별 Δ (°) · 중앙선은 0°</p>
      <ul class="exp-dots">${scenes.map(s => `<li><span>${esc(scenarioNames.get(s.scenario_id) || s.scenario_id)}</span>
        <span class="exp-dot-range"><i style="left:${50+48*s.delta_deg/limit}%"></i></span><strong>${signed(s.delta_deg)}°</strong></li>`).join("")}</ul>` : "짝지을 수 있는 시나리오가 없습니다.";
    el("window-count").textContent = `기준과 후보를 같은 창에서 짝지은 차이 · 선택한 기법의 완료·실패 기록 ${filteredRows.length.toLocaleString()}건`;
    renderWindows();
  }
  function renderWindows() {
    const start = page * pageSize;
    el("windows").innerHTML = filteredRows.slice(start,start + pageSize).map((r,i) =>
      `<tr><th scope="row">${esc(r.dataset_label || r.dataset_id)} · 창 ${esc(r.window_id)}${r.metrics?.tracking_start_s == null ? "" : ` · 시작 ${fmt(r.metrics.tracking_start_s)}초${r.metrics.fallback_all ? " · 모든 초로 시작한 창" : ""}`} (${fmt(r.start_s)}–${fmt(r.end_s)}초)${r.filter_sigmas ?
          `<div>필터 σ · 자이로 ${esc(String(r.filter_sigmas.gyro_sigma_rad_s))} rad/s ${esc(r.filter_noise_source?.gyro_source || "")} · 자력계 ${esc(String(r.filter_sigmas.mag_sigma_uT))} µT ${esc(r.filter_noise_source?.mag_source || "")}</div>` : ""}</th>
      <td>${fmt(r.sensor_seed)}</td><td>${fmt(r.metrics?.common_rmse_deg)}</td><td>${signed(delta(r))}</td>
      <td>${fmt(r.metrics?.error_at_60_deg)}</td><td>${fmt(r.metrics?.final_error_deg)}</td>
      <td>${fmt(r.metrics?.common_samples)}</td><td>${r.status === "failed" ? esc(r.error || "실패") : "완료"}</td><td><button class="exp-link" data-row="${start+i}">그래프 보기</button></td></tr>`).join("");
    const pages = Math.max(1,Math.ceil(filteredRows.length / pageSize));
    el("page").textContent = `${page+1} / ${pages}`; el("prev").disabled = page === 0; el("next").disabled = page+1 >= pages;
  }
  return {open,leave};
})();
