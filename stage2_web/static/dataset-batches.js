"use strict";

window.DatasetBatches = (function datasetBatches() {
  const el = (id) => get("batch-" + id);
  const splits = ["TRAIN", "VALID", "TEST"];
  const statusLabels = {queued: "대기 중", running: "생성 중", paused: "일시 정지", failed: "실패", done: "완료", pending: "등록 예정", cancelled: "취소"};
  const post = (path, body) => api(path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  const integer = (id, label, value, min, max) => `<label class="field"><span>${label}</span><input id="batch-${id}" type="number" value="${value}" step="1" min="${min}" ${max == null ? "" : `max="${max}"`} required></label>`;
  let generation = 0;
  let frozen = null;
  let creating = false;
  let timer = null;
  let listing = 0;
  let inspecting = 0;
  let selected = null;
  let mounted = false;
  let page = 0;
  let actionBusy = false;
  let batchTab = "attitude";
  let workspaceTab = null;

  function active() {
    return mounted && !get("batch-generation").hidden;
  }

  function mount(host) {
    host.innerHTML = `
      <div class="batch-grid">
        <section class="batch-scenario" aria-labelledby="batch-scenario-title">
          <div class="section-bar"><h2 id="batch-scenario-title">시나리오 설정</h2></div>
          <div id="batch-editor-slot"></div>
          <p class="hint" id="batch-cycle-note" hidden>각 시나리오의 지향 일정은 시작 후 0초부터 적용됩니다. 한 주기의 모든 기동을 담으려면 실행 길이를 한 주기 이상으로 설정하세요.</p>
        </section>
        <form class="card dc-card batch-config" id="batch-form">
          <div class="section-bar"><h2>생성 계획</h2></div>
          <label class="field"><span>데이터셋 이름</span>
            <input type="text" id="batch-name" maxlength="100" required placeholder="예: BEE-1012 궤도 반복 실험"></label>
          <details class="batch-presets"><summary>학습 계획 예시 적용</summary>
            <p class="hint">시나리오 100개에 센서 잡음을 각각 1회 생성합니다. 시작 간격은 실행 길이와 같습니다.</p>
            <div class="dc-actions">
              <button type="button" class="mini-button" data-preset-duration="600">600초 실행 · 600초 창</button>
              <button type="button" class="mini-button" data-preset-duration="7200">7,200초 실행 · 600초 창</button>
            </div>
          </details>
          <div class="batch-fields">
            ${integer("duration", "실행 길이 (초)", 600, 1)}
            ${integer("count", "시나리오 수", 100, 1)}
            ${integer("window", "학습 시간창 길이 (초)", 600, 1)}
            ${integer("replicas", "시나리오당 센서 잡음 생성 횟수", 1, 1)}
            <label class="field"><span>첫 시작 시각 (UTC)</span><input type="datetime-local" id="batch-start" step="1" required></label>
            ${integer("spacing", "시나리오 시작 간격 (초)", 600, 0)}
          </div>
          <p class="hint">실행 길이는 한 번에 시뮬레이션할 시간입니다. 예를 들어 7,200초를 실행하고 학습 시간창을 600초로 설정하면 실행당 10분짜리 학습 구간 12개가 생깁니다.</p>
          <p class="hint">센서 잡음 생성 횟수를 3으로 설정하면 같은 궤도와 자세에서 잡음 시드를 바꿔 측정 데이터 3세트를 만듭니다. 이 데이터는 모두 같은 분할에 배정합니다.</p>
          <p class="hint" id="batch-external-note" hidden>외부 CSV는 궤도·환경에 입력한 원본 UTC와 궤적 길이를 사용합니다. 같은 궤적에 서로 다른 잡음을 적용하려면 시나리오를 1개로 두고 센서 잡음 생성 횟수를 늘리세요.</p>
          <div class="batch-split-heading"><h3>시나리오 분할</h3><span class="hint">그룹 수 기준</span></div>
          <label class="field"><span>그룹 배정 순서</span>
            <select id="batch-split-order"><option value="seeded">시드로 섞기</option>
              <option value="chronological">UTC 시간순</option></select></label>
          <p id="batch-order-note" class="hint" hidden>시작 시각이 이른 그룹부터 TRAIN, VALID, TEST에 차례로 배정합니다. 더 늦은 시기의 데이터로 필터를 평가할 수 있습니다.</p>
          <div class="dc-ratios">${splits.map((split, i) =>
            `<label class="field"><span>${split} (%)</span><input id="batch-${split}" type="number" value="${[70, 15, 15][i]}" min="0" max="100" step="any" required></label>`).join("")}</div>
          <div class="batch-fields">
            ${integer("sensor-seed", "첫 센서 잡음 시드", 42, 0, 4294967295)}
            ${integer("split-seed", "분할 시드", 42, 0, 4294967295)}
          </div>
          <p class="hint">같은 위성의 기간이 겹치는 시나리오는 하나의 그룹으로 묶습니다.</p>
          <button class="button secondary" type="submit" id="batch-preview">생성 계획 미리보기</button>
          <div id="batch-plan" hidden></div>
          <button class="run" type="button" id="batch-create" hidden></button>
          <p id="batch-notice" class="history-notice" role="status"></p>
        </form>
      </div>
      <section class="card dc-card dc-library" id="batch-progress">
        <div class="section-bar"><h2>일괄 생성 기록</h2></div>
        <label class="field" id="batch-chooser" hidden><span>생성 작업</span><select id="batch-list"></select></label>
        <div id="batch-detail"></div>
        <p id="batch-history-notice" role="status" class="history-notice"></p>
      </section>`;
    mounted = true;
    el("form").addEventListener("input", (event) => {
      event.target.dataset.edited = "true";
      if (event.target === el("split-order")) syncSplitOrder();
      if (event.target === el("duration")) {
        for (const id of ["spacing", "window"]) {
          if (!el(id).dataset.edited) el(id).value = el("duration").value;
        }
      }
      if (event.target === el("start") && state.settings) sync();
      invalidate();
    });
    el("form").addEventListener("submit", preview);
    el("form").addEventListener("click", (event) => {
      const choice = event.target.closest("button[data-preset-duration]");
      if (!choice || creating) return;
      const duration = Number(choice.dataset.presetDuration);
      for (const [id, value] of [["count", 100], ["replicas", 1], ["duration", duration], ["spacing", duration], ["window", 600]]) {
        el(id).value = value;
        el(id).dataset.edited = "true";
      }
      invalidate();
      notice("notice", `시나리오 100개에 실행당 ${fmt(duration / 600)}개 시간창을 설정했습니다.`);
    });
    el("create").addEventListener("click", create);
    el("list").addEventListener("change", () => {
      page = 0;
      selectBatch(el("list").value);
    });
    el("detail").addEventListener("click", (event) => {
      const button = event.target.closest("button");
      if (!button || !selected) return;
      if (button.dataset.batchAction) changeStatus(button.dataset.batchAction);
      if (button.dataset.page) {
        // The server returns one page of members, so a large batch never loads its whole list.
        page = Math.max(0, (selected.page?.index ?? page) + Number(button.dataset.page));
        selectBatch(selected.id);
      }
    });
    el("detail").addEventListener("toggle", (event) => {
      if (event.target.id === "batch-jobs" && event.target.open) renderJobs();
    }, true);
    syncSplitOrder();
  }

  function syncSplitOrder() {
    const chronological = el("split-order").value === "chronological";
    el("order-note").hidden = !chronological;
    el("split-seed").closest("label").hidden = chronological;
    el("split-seed").disabled = chronological || creating;
  }

  function orderLabel(plan) {
    return plan.split_order === "chronological" ? "UTC 시간순" : `시드로 섞기 · 분할 시드 ${fmt(plan.split_seed)}`;
  }

  function notice(id, message, error = false) {
    el(id).textContent = message;
    el(id).classList.toggle("error", error);
  }

  function invalidate() {
    ++generation;
    frozen = null;
    el("plan").hidden = true;
    el("create").hidden = true;
    el("preview").disabled = creating || !state.settings;
    notice("notice", "");
  }

  function syncWorkbench() {
    if (!mounted || !state.settings || !get("epoch")) return;
    const duration = simDuration() || state.settings.duration_s;
    const keep = (id, value) => { if (!el(id).dataset.edited && value != null) el(id).value = value; };
    const external = selectedSource() === "external";
    el("external-note").hidden = !external;
    keep("count", external ? 1 : 100);
    keep("duration", duration);
    const windowLength = el("duration").dataset.edited ? el("duration").value : get("stage3-window")?.value;
    keep("window", windowLength || duration);
    keep("spacing", el("duration").value);
    keep("start", get("epoch").value);
    keep("sensor-seed", get("stage3-seed")?.value);
    const spacecraft = get("summary-model").textContent;
    keep("name", spacecraft + " 학습 데이터");
    el("cycle-note").hidden = singleTargetMode(get("attitude-mode").value) || get("repeat-mode").value === "once";
    el("preview").disabled = creating;
  }

  function scenarioChanged() {
    if (!active() || creating) return;
    syncWorkbench();
    invalidate();
  }

  function specification() {
    if (!state.settings) throw new Error("시나리오 설정을 불러오는 중입니다.");
    const value = (id) => el(id).valueAsNumber;
    const ratios = Object.fromEntries(splits.map((split) => [split, value(split)]));
    if (Math.abs(Object.values(ratios).reduce((acc, n) => acc + n, 0) - 100) > 1e-8)
      throw new Error("TRAIN, VALID, TEST 비율의 합을 100%로 맞춰 주세요.");
    const sizing = {start_utc: new Date(el("start").value + "Z").toISOString(), duration_s: value("duration"),
      window_s: value("window"), sensor_seed: value("sensor-seed")};
    if (sizing.window_s > sizing.duration_s) throw new Error("학습 시간창 길이는 한 실행의 길이 이하여야 합니다.");
    const splitOrder = el("split-order").value;
    return {name: el("name").value.trim(), ...sizing, count: value("count"), replicas: value("replicas"), spacing_s: value("spacing"),
      split_order: splitOrder, ...(splitOrder === "seeded" ? {split_seed: value("split-seed")} : {}),
      ratios, group_overlaps: true, base_config: payload(sizing)};
  }

  function utc(iso) { return String(iso || "").replace("T", " ").replace(/(?:\.0+)?(?:Z|\+00:00)$/, " UTC"); }

  function visibilityLabel(rule) {
    const slew = rule.slew_s != null ? ` · 진입·복귀 각 ${fmt(rule.slew_s)}초` : "";
    const contact = rule.min_contact_s != null ? ` · ${fmt(rule.min_contact_s)}초 미만 구간 건너뜀` : "";
    return `${rule.station_id} · ${fmt(rule.min_elevation_deg)}° 이상${slew}${contact}`;
  }

  function renderPlan(plan) {
    const facts = [[`${fmt(plan.total_runs)}개`, "생성할 실행"], [`${fmt(plan.total_windows)}개`, "학습 시간창"], [`${fmt(plan.estimated_groups)}개`, "예상 독립 그룹"]];
    const counts = plan.estimated_split_groups;
    const repeat = plan.attitude_repeat;
    el("plan").innerHTML = `<div class="batch-facts">${facts.map(([value, label]) => `<div><strong>${value}</strong><small>${label}</small></div>`).join("")}</div>
      <p class="hint">${esc(utc(plan.first_utc))} ~ ${esc(utc(plan.end_utc))}</p>
      ${counts ? `<p>예상 그룹 배정　${splits.map(s => `<span class="dc-split dc-${s.toLowerCase()}">${s} ${fmt(counts[s])}</span>`).join(" · ")}</p>
        <p class="hint">배정 순서 · ${esc(orderLabel(plan))}</p>` : ""}
      ${plan.estimated_bytes != null ? `<p class="hint">예상 저장 용량 ${esc(sizeText(plan.estimated_bytes))}${plan.free_bytes != null ? ` · 사용 가능 ${esc(sizeText(plan.free_bytes))}` : ""}</p>` : ""}
      ${repeat?.period_s ? `<p class="hint">첫 시나리오의 지향 반복 주기 ${fmt(repeat.period_s)}초</p>` : ""}
      ${plan.station_visibility ? `<p class="hint">지상국 지향 조건　${esc(visibilityLabel(plan.station_visibility))}</p>` : ""}
      ${plan.warnings?.length ? `<ul class="dc-warnings">${plan.warnings.map(w => `<li>${esc(w)}</li>`).join("")}</ul>` : ""}`;
    el("plan").hidden = false;
    el("create").textContent = `${fmt(plan.total_runs)}개 실행 생성`;
    // A remote node checks its own free space, so only an impossible split hides the button.
    // Creating here still refuses a batch that does not fit this PC.
    el("create").hidden = !plan.can_split;
  }

  async function preview(event) {
    event.preventDefault();
    if (creating) return;
    invalidate();
    const ticket = generation;
    el("preview").disabled = true;
    notice("notice", "생성 계획을 계산하고 있습니다.");
    try {
      const spec = specification();
      const plan = await post("/api/batches/preview", spec);
      if (ticket !== generation) return;
      renderPlan(plan);
      frozen = {spec, token: plan.preview_token, requestId: crypto.randomUUID().replaceAll("-", "")};
      notice("notice", "");
    } catch (error) {
      if (ticket === generation) notice("notice", error.message, true);
    } finally {
      if (ticket === generation) el("preview").disabled = false;
    }
  }

  async function create() {
    if (!frozen || creating) return;
    const request = frozen;
    try {
      if (JSON.stringify(specification()) !== JSON.stringify(request.spec))
        throw new Error("설정이 바뀌었습니다. 생성 계획을 다시 미리보세요.");
    } catch (error) {
      invalidate();
      notice("notice", error.message, true);
      return;
    }
    // A remote node chosen in 「실행 위치」 builds and runs the whole batch.
    const remote = window.ClusterPlacement?.intercept(el("create"), {...request.spec, preview_token: request.token});
    if (remote) {
      try {
        await remote;
      } catch (error) {
        notice("notice", error.message, true);
      }
      return;
    }
    creating = true;
    for (const control of el("form").elements) control.disabled = true;
    notice("notice", "생성 계획을 확정하고 작업을 등록하는 중입니다.");
    try {
      const record = await post("/api/batches", {...request.spec, preview_token: request.token, request_id: request.requestId});
      invalidate();
      notice("notice", `${record.name} 일괄 생성을 등록했습니다.`);
      if (active()) {
        selected = record;
        page = 0;
        await refresh(record.id);
        el("progress").scrollIntoView({block: "nearest"});
      }
    } catch (error) {
      if (error.status === 409) invalidate();
      notice("notice", error.message, true);
    } finally {
      creating = false;
      for (const control of el("form").elements) control.disabled = false;
      syncSplitOrder();
    }
  }

  async function changeStatus(action) {
    if (actionBusy || !selected) return;
    if (action === "cancel" && !window.confirm("남은 실행을 더 등록하지 않고 이 묶음을 중단할까요? 이미 생성 중인 실행은 끝까지 진행되고, 중단한 묶음은 다시 이어갈 수 없습니다.")) return;
    const id = selected.id;
    actionBusy = true;
    renderRecord(selected);
    try {
      await post(`/api/batches/${encodeURIComponent(id)}/${action}`, {});
      if (active() && selected?.id === id) await refresh(id);
    } catch (error) {
      notice("history-notice", error.message, true);
    } finally {
      actionBusy = false;
      if (active() && selected?.id === id) renderRecord(selected);
    }
  }

  function renderJobs() {
    const target = el("job-list");
    if (!target || !selected?.jobs) return;
    const current = selected.page?.index ?? 0;
    const lastPage = Math.max(0, (selected.page?.pages ?? 1) - 1);
    page = current;
    const rows = selected.jobs.map(j => {
      const title = `${j.scenario_index}번 시나리오 · 센서 잡음 생성 ${j.replica_index}회차`;
      const link = j.id && ["queued", "running", "done", "failed"].includes(j.status)
        ? `<a href="#history/${encodeURIComponent(j.id)}">${esc(title)}</a>` : esc(title);
      return `<li><span>${link}${j.error ? `<small>${esc(j.error)}</small>` : ""}</span><span>${esc(statusLabels[j.status] || j.status)}</span></li>`;
    });
    target.innerHTML = `<ul>${rows.join("")}</ul>${lastPage > 0 ? `<div class="dc-actions">
      <button type="button" data-page="-1" class="mini-button" ${current === 0 ? "disabled" : ""}>이전</button>
      <span>${fmt(current + 1)} / ${fmt(lastPage + 1)}</span><button type="button" data-page="1" class="mini-button" ${current === lastPage ? "disabled" : ""}>다음</button></div>` : ""}`;
  }

  function renderRecord(record) {
    const jobListOpen = Boolean(el("jobs")?.open);
    const settingsOpen = Boolean(el("saved-plan")?.open);
    const plan = record.plan;
    const c = record.counts;
    const status = statusLabels[record.status] || record.status;
    const action = {failed: ["retry", "실패한 작업 다시 시도"], paused: ["resume", "생성 계속"], running: ["pause", "추가 실행 일시 정지"], queued: ["pause", "추가 실행 일시 정지"]}[record.status];
    const collectionId = encodeURIComponent(record.collection_id || "");
    el("detail").innerHTML = `
      <div class="batch-progress-head"><strong>${esc(status)}</strong><span>완료 ${fmt(c.done)} / ${fmt(c.total)}</span></div>
      <progress max="${esc(c.total || 1)}" value="${esc(c.done)}" aria-label="완료된 실행"></progress>
      <p class="hint">실행 중 ${fmt(c.running)} · 대기 ${fmt(c.queued + c.pending)} · 실패 ${fmt(c.failed)}</p>
      ${record.error ? `<p class="history-notice error">${esc(record.error)}</p>` : ""}
      ${record.withheld ? `<p class="hint">다른 PC가 맡긴 묶음입니다. 노드 네트워크가 이 작업을 확인할 때까지 기다립니다. 이 PC에서 바로 이어서 생성하려면 일시 정지한 뒤 생성 계속을 누르세요.</p>` : ""}
      <div class="dc-actions">${action ? `<button class="button secondary" type="button" data-batch-action="${action[0]}" ${actionBusy ? "disabled" : ""}>${action[1]}</button>` : ""}
      ${["queued", "running", "paused", "failed"].includes(record.status) ? `<button class="button secondary" type="button" data-batch-action="cancel" ${actionBusy ? "disabled" : ""}>생성 중단</button>` : ""}
      ${record.collection_id ? `<a class="button secondary" href="#collections/version/${collectionId}">저장된 분할 보기</a>
        <a class="button secondary" href="/api/collections/${collectionId}/training-index.csv" download>학습 인덱스 CSV</a>
        <a class="button secondary" href="#filter/collection/${collectionId}">필터 RMSE 평가</a>
        <a class="button secondary" href="#experiments/collection/${collectionId}">실험 비교</a>` : ""}</div>
      ${plan ? `<details id="batch-saved-plan" class="dc-groups" ${settingsOpen ? "open" : ""}><summary>저장한 생성 계획</summary>
        <dl class="batch-base-list">${[
          ["생성 범위", `${utc(plan.first_utc)} ~ ${utc(plan.end_utc)}`],
          ["실행 구성", `${fmt(plan.count)}개 시나리오 × 센서 잡음 생성 ${fmt(plan.replicas)}회`],
          ["길이·간격", `실행 ${fmt(plan.duration_s)}초 · 시작 간격 ${fmt(plan.spacing_s)}초 · 창 ${fmt(plan.window_s)}초`],
          ["센서 시드", `${fmt(plan.sensor_seed)} ~ ${fmt(plan.last_sensor_seed)}`],
          ["분할 방식", orderLabel(plan)],
          ...(plan.station_visibility ? [["지상국 지향 조건", visibilityLabel(plan.station_visibility)]] : []),
          ["분할 비율", splits.map(s => `${s} ${fmt(plan.ratios[s])}%`).join(" · ")],
          ...(plan.attitude_repeat?.period_s ? [["첫 반복 주기", `${fmt(plan.attitude_repeat.period_s)}초`]] : [])
        ].map(([label, value]) => `<div><dt>${label}</dt><dd>${esc(value)}</dd></div>`).join("")}</dl></details>` : ""}
      ${c.total ? `<details id="batch-jobs" class="dc-groups" ${jobListOpen ? "open" : ""}><summary>실행별 진행 상태 (${fmt(c.total)}개)</summary><div id="batch-job-list"></div></details>` : ""}`;
    if (jobListOpen) renderJobs();
  }

  async function selectBatch(id) {
    const token = ++inspecting;
    if (selected?.id !== id) {
      selected = null;
      el("detail").textContent = "실행별 진행 상태를 불러오는 중…";
    }
    try {
      const record = await api("/api/batches/" + encodeURIComponent(id) + "?page=" + (selected?.id === id ? page : 0));
      if (token !== inspecting || !active()) return;
      selected = record;
      renderRecord(record);
    } catch (error) {
      if (token === inspecting && active()) notice("history-notice", error.message, true);
    }
  }

  async function refresh(wanted) {
    clearTimeout(timer);
    const token = ++listing;
    let poll = false;
    try {
      const {batches} = await api("/api/batches");
      if (token !== listing || !active()) return;
      const id = wanted || el("list").value;
      el("list").replaceChildren(...batches.map(b => new Option(`${b.name} · ${statusLabels[b.status] || b.status} · ${utc(b.created_at)}`, b.id)));
      if (batches.some(b => b.id === id)) el("list").value = id;
      el("chooser").hidden = !batches.length;
      poll = batches.some(b => ["queued", "running"].includes(b.status) || b.counts.running || b.counts.queued);
      notice("history-notice", "");
      if (batches.length) await selectBatch(el("list").value);
      else {
        selected = null;
        el("detail").textContent = "아직 일괄 생성한 작업이 없습니다.";
      }
    } catch (error) {
      if (token === listing && active()) { notice("history-notice", error.message, true); poll = true; }
    } finally {
      if (token === listing && active() && poll) timer = setTimeout(refresh, 3500);
    }
  }

  function leave() {
    clearTimeout(timer);
    ++listing;
    ++inspecting;
    if (workspaceTab !== null) {
      batchTab = state.tab;
      get("workspace-editor-slot").append(get("editor"));
      selectTab(workspaceTab);
      workspaceTab = null;
      if (state.settings) sync();
    }
    if (mounted && !creating) invalidate();
  }

  function open(host, wanted) {
    if (!mounted) mount(host);
    window.ClusterPlacement?.mount(el("create"), "generate_batch");
    if (workspaceTab === null) {
      workspaceTab = state.tab;
      el("editor-slot").append(get("editor"));
      selectTab(batchTab);
    }
    if (!creating) invalidate();
    syncWorkbench();
    if (state.settings) sync();
    else el("preview").disabled = true;
    refresh(wanted);
  }

  return {open, leave, active, scenarioChanged};
})();

