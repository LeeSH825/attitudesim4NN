"use strict";

window.DatasetCollections = (() => {
  const splits = ["TRAIN", "VALID", "TEST"];
  const el = (id) => document.getElementById("dc-" + id);
  const selected = new Set();
  let sources = [];
  let localSources = [];
  let originNode = null;
  let originNodes = [];
  let originRequest = 0;
  let versions = [];
  let batches = [];
  const groups = new Map();
  const sourcePages = new Map();
  const records = BatchRecords.list({onRefresh: () => open(), onSplit: selectBatch, onDelete: id => {
    if (location.hash === BatchRecords.managementLink(id)) window.history.replaceState(null, "", "#collections");
    return open();
  }});
  let preview = null;
  let listRequest = 0;
  let detailRequest = 0;
  let revision = 0;
  let previewing = false;
  let saving = false;
  let replayRequest = null;
  let replayEditor;
  let submittingReplay = false;

  function mount() {
    const host = get("dataset-collections");
    host.innerHTML = `
      <div class="history-header">
        <div><h1 id="collections-title">데이터셋 관리</h1>
          <p class="dc-lede">생성한 센서 데이터를 시나리오 단위로 분할하고 저장된 버전을 확인하세요.</p></div>
        <button class="button secondary" type="button" id="dc-refresh">${ico("reset")}목록 새로고침</button>
      </div>
      <section id="dc-batches" class="card dc-card">
        <div class="section-bar"><h2>일괄 생성 데이터</h2></div>
        <div id="dc-batch-list"></div>
      </section>
      <section id="dc-replay-card" class="card dc-card" hidden>
        <div class="section-bar"><h2>같은 구간 합성</h2></div>
        <label class="field"><span>원본 실측 묶음</span><select id="dc-replay-source"></select></label>
        <button type="button" id="dc-replay-open" class="button secondary" disabled>같은 구간 합성 만들기</button>
        <form id="dc-replay-form" hidden novalidate>
          <label class="field"><span>센서 프로파일</span><select id="dc-replay-profile" required></select></label>
          <label class="field"><span>난수 시드</span><input id="dc-replay-seed" type="number" min="0" step="1" required></label>
          <label class="field"><span>실현 수</span><input id="dc-replay-count" type="number" min="1" step="1" required></label>
          <p class="hint">명세 제안: 창마다 1개</p>
          <label id="dc-replay-off-field" hidden><input type="checkbox" id="dc-replay-off"> 온도·태양전지·히터 항 끔(기준 온도로 고정)</label>
          <p class="hint" id="dc-replay-no-terms" hidden>해당 항 없음</p>
          <div id="dc-replay-disturbances"></div>
          <button type="submit" id="dc-replay-submit" class="run" disabled>합성 생성 등록</button>
        </form>
        <p id="dc-replay-status" role="status"></p>
      </section>
      <section class="card dc-card" id="dc-test-evaluation" hidden></section>
      <fieldset id="dc-builder" class="dc-builder" aria-label="데이터셋 분할 설정">
        <section class="card dc-card">
          <div class="section-bar"><h2>원본 실행</h2><span id="dc-selected" class="dc-total"></span></div>
          <label class="field" id="dc-origin-field" hidden><span>원본 노드</span><select id="dc-origin"></select></label>
          <div id="dc-source-tools" class="dc-source-tools" hidden>
            <label><input type="checkbox" id="dc-all"> 전체 선택</label><span id="dc-source-count"></span>
          </div>
          <div id="dc-sources" class="dc-sources"></div>
        </section>
        <section class="card dc-card" id="dc-split-settings">
          <div class="section-bar"><h2>분할 설정</h2></div>
          <p class="dc-description">같은 참값 시나리오의 실행과 시간창을 한 그룹으로 배정합니다. 원본 GUARD는 제외하며, 원본 TEST 시간창도 이 버전에서는 TRAIN에 배정될 수 있습니다.</p>
          <span class="field-caption">그룹 수 기준 목표 비율</span>
          <div class="dc-ratios">${splits.map((split, index) => `
            <label class="field"><span>${split} (%)</span><input type="number" id="dc-${split}"
              value="${[70, 15, 15][index]}" min="0" max="100" step="any" required></label>`).join("")}</div>
          <label class="field dc-seed"><span>분할 시드</span><input type="number" id="dc-seed" value="42" min="0" max="4294967295" step="1" required></label>
          <label class="field" id="dc-order-field" hidden><span>분할 순서</span><select id="dc-order">
            <option value="seeded">시드로 섞기</option><option value="chronological">UTC 시간순</option></select></label>
          <label class="dc-check"><input type="checkbox" id="dc-overlap" checked><span>같은 위성에서 UTC 구간이 겹치는 실행도 묶기</span></label>
          <button class="run" type="button" id="dc-preview-button" disabled>분할 미리보기</button>
        </section>
        <section class="card dc-card dc-wide" id="dc-preview-area" hidden>
          <div class="section-bar"><h2>분할 미리보기</h2></div>
          <div id="dc-preview"></div>
          <div id="dc-save-area" class="dc-save">
            <label class="field"><span>데이터셋 이름</span>
              <input type="text" id="dc-name" autocomplete="off" placeholder="예: BEE-1012 자세 필터 평가"></label>
            <button type="button" class="run" id="dc-save" disabled>버전 저장</button>
            <p class="hint">같은 이름으로 저장하면 새 버전이 추가됩니다.</p>
          </div>
        </section>
      </fieldset>
      <p class="history-notice" id="dc-status" role="status"></p>
      <section class="card dc-card dc-library">
        <div class="section-bar"><h2>저장된 버전</h2></div>
        <label class="field" id="dc-versions-field" hidden><span>조회할 버전</span><select id="dc-versions"></select></label>
        <div id="dc-detail" aria-live="polite"></div>
      </section>`;

    el("refresh").addEventListener("click", () => open());
    el("origin").addEventListener("change", chooseOrigin);
    el("replay-source").addEventListener("change", resetReplay);
    el("replay-open").addEventListener("click", () => {
      el("replay-form").hidden = false;
      syncReplay();
      el("replay-profile").focus();
    });
    el("replay-form").addEventListener("input", (event) => {
      if (event.target === el("replay-profile")) {
        el("replay-off").checked = false;
        replayEditor.refreshProfiles();
      }
      replayEditor.invalidate();
      syncReplay();
    });
    el("replay-form").addEventListener("submit", submitReplay);
    el("sources").addEventListener("change", (event) => {
      const box = event.target;
      if (box.matches("input[data-group]")) {
        for (const source of groups.get(box.dataset.group)) {
          if (box.checked) selected.add(source.id);
          else selected.delete(source.id);
        }
      } else if (box.matches("input[data-source]")) {
        if (box.checked) selected.add(box.value);
        else selected.delete(box.value);
      } else return;
      invalidate();
    });
    el("sources").addEventListener("click", event => {
      const group = event.target.closest("[data-source-group]");
      if (!group) return;
      const id = group.dataset.sourceGroup;
      const button = event.target.closest("button");
      if (!button) return;
      if (button.hasAttribute("data-page")) sourcePages.set(id, Number(button.dataset.page));
      else if (sourcePages.has(id)) sourcePages.delete(id);
      else sourcePages.set(id, 0);
      renderSources();
      const replacement = el("sources").querySelector(`[data-source-group="${CSS.escape(id)}"] [aria-expanded]`);
      replacement?.focus({preventScroll: true});
    });
    el("all").addEventListener("change", () => {
      const checked = el("all").checked;
      selected.clear();
      if (checked) sources.forEach(source => selected.add(source.id));
      invalidate();
    });
    for (const key of [...splits, "seed", "overlap", "order"]) el(key).addEventListener("input", invalidate);
    el("name").addEventListener("input", () => originNode ? invalidate() : sync());
    el("preview-button").addEventListener("click", createPreview);
    el("save").addEventListener("click", saveVersion);
    el("versions").addEventListener("change", () => showVersion(el("versions").value));
    paintIcons(host);
  }

  function notice(message, error = false) {
    el("status").textContent = message;
    el("status").classList.toggle("error", error);
  }

  function sync() {
    for (const box of el("sources").querySelectorAll("[data-source]")) box.checked = selected.has(box.value);
    for (const box of el("sources").querySelectorAll("[data-group]")) {
      const members = groups.get(box.dataset.group);
      const chosen = members.reduce((sum, source) => sum + Number(selected.has(source.id)), 0);
      box.checked = chosen === members.length;
      box.indeterminate = chosen > 0 && !box.checked;
    }
    el("selected").textContent = fmt(selected.size) + "개 선택";
    el("all").checked = sources.length > 0 && selected.size === sources.length;
    el("all").indeterminate = selected.size > 0 && selected.size < sources.length;
    el("preview-button").disabled = !sources.length || !selected.size || previewing || saving;
    el("preview-button").textContent = previewing ? (originNode ? "노드에서 계산 중…" : "분할 계산 중…") : "분할 미리보기";
    el("save").disabled = !preview?.can_save || !el("name").value.trim() || saving;
    el("save").textContent = saving ? "저장 중…" : "버전 저장";
    el("builder").disabled = saving;
    el("refresh").disabled = saving;
  }

  function invalidate() {
    revision++;
    previewing = false;
    preview = null;
    el("preview-area").hidden = true;
    el("preview").replaceChildren();
    notice("");
    sync();
  }

  function utc(value) {
    if (!value) return "";
    const date = new Date(value);
    if (!Number.isFinite(date.getTime())) return "";
    return date.toISOString().slice(0, 19).replace("T", " ") + " UTC";
  }

  function sourceRow(source) {
    const sensors = source.sensor_profiles || {};
    const runId = /^[\da-f]{32}$/i.test(source.id) ? source.id.slice(0, 8) : source.id;
    const metadata = [runId, displayTag(source.spacecraft), labelFor(source.attitude_model), utc(source.epoch_utc), durationText(source.duration_s)].filter((part) => part && part !== "—");
    const profiles = [["자이로", sensors.gyro], ["자력계", sensors.mag]]
      .filter(([, values]) => values?.length).map(([label, values]) => label + " " + values.join(", "));
    return `<label class="dc-source"><input type="checkbox" data-source value="${esc(source.id)}" ${selected.has(source.id) ? "checked" : ""}>
      <span><strong>${esc(source.label || source.id)}${Disturbances.badge(source.disturbance_windows)}</strong>
        <small>${esc(metadata.join(" · "))}</small>
        ${profiles.length ? `<small>${esc(profiles.join(" · "))}</small>` : ""}
        ${source.gracefo ? GracefoData.markup(source.gracefo) : ""}
      </span><span class="dc-windows">시간창 ${fmt(source.window_count)}개
        ${source.window_s != null ? `<small>창당 ${esc(durationText(source.window_s))}</small>` : ""}</span></label>`;
  }

  function replayContext() {
    return {source:localSources.find(s => s.id === el("replay-source").value), profile:el("replay-profile").value,
      seed:el("replay-seed").valueAsNumber, realizations:el("replay-count").valueAsNumber,
      no_temperature_terms:!el("replay-off-field").hidden && el("replay-off").checked};
  }

  function resetReplay() {
    const source = localSources.find(s => s.id === el("replay-source").value);
    el("replay-form").reset();
    el("replay-form").hidden = true;
    el("replay-open").disabled = !source;
    el("replay-profile").innerHTML = '<option value="">프로파일 선택</option>' + (source?.replay_profiles || [])
      .map(p => `<option value="${esc(p.name)}">${esc(p.label)}</option>`).join("");
    replayRequest = null;
    replayEditor = Disturbances.mountReplay(el("replay-disturbances"),replayContext);
    syncReplay();
  }

  function syncReplay() {
    const source = localSources.find(s => s.id === el("replay-source").value);
    const profile = source?.replay_profiles?.find(p => p.name === el("replay-profile").value);
    const off = profile?.requires_temperature_off;
    el("replay-off-field").hidden = !off;
    el("replay-no-terms").hidden = !profile || off;
    let reason = "";
    if (!replayEditor.choice()) reason = "센서 교란 넣기에서 넣지 않음 또는 넣음을 고르세요";
    else if (!profile) reason = "센서 프로파일을 선택하세요.";
    else if (!el("replay-seed").validity.valid || !Number.isSafeInteger(el("replay-seed").valueAsNumber)
        || !el("replay-count").validity.valid || !Number.isSafeInteger(el("replay-count").valueAsNumber))
      reason = "시드는 0 이상의 정수, 실현 수는 1 이상의 정수로 입력하세요.";
    else if (off && !el("replay-off").checked) reason = "이 프로파일은 온도·태양전지·히터 항 끔을 선택하세요.";
    el("replay-submit").disabled = submittingReplay || !!reason;
    el("replay-status").textContent = el("replay-form").hidden ? "" : reason;
  }

  async function submitReplay(event) {
    event.preventDefault();
    if (el("replay-submit").disabled) return;
    submittingReplay = true;
    syncReplay();
    let message = "";
    try {
      const body = replayEditor.request();
      const content = JSON.stringify(body.replay);
      if (!await replayEditor.confirmRequest(body)) return;
      if (content !== JSON.stringify(replayEditor.request().replay))
        throw new Error("설정이 바뀌었습니다. 교란 설정을 다시 확인하세요.");
      if (replayRequest?.content !== content)
        replayRequest = {content, id:crypto.randomUUID().replaceAll("-", "")};
      const record = await post("/api/batches/gracefo-replay", {request_id:replayRequest.id,...body.replay});
      window.location.hash = BatchRecords.managementLink(record.id);
    } catch (error) {
      message = error.message;
    } finally {
      submittingReplay = false;
      syncReplay();
      if (message) el("replay-status").textContent = message;
    }
  }

  function renderSources() {
    el("source-tools").hidden = !sources.length;
    el("source-count").textContent = "실행 " + fmt(sources.length) + "개";
    const sections = [];
    if (groups.size) {
      const grouped = [...groups.entries()].map(([id, members]) => {
        const page = sourcePages.has(id) ? Math.min(sourcePages.get(id), Math.ceil(members.length / 50) - 1) : null;
        const name = members[0].batch_name;
        const windows = members.reduce((sum, source) => sum + source.window_count, 0);
        return `<div data-source-group="${esc(id)}">
          <div class="dc-source-heading"><input type="checkbox" data-group="${esc(id)}" aria-label="${esc(name)} 완료된 실행 전부 선택">
            <button type="button" class="mini-button" aria-expanded="${page !== null}">${esc(name)} · 실행 ${fmt(members.length)}개 · 시간창 ${fmt(windows)}개</button></div>
          ${page === null ? "" : members.slice(page * 50, (page + 1) * 50).map(sourceRow).join("") + BatchRecords.pager(page, Math.ceil(members.length / 50))}
          </div>`;
      }).join("");
      sections.push("<h3>일괄 생성 데이터</h3>" + grouped);
    }
    for (const [heading, rows] of [
      ["단일 생성", sources.filter(s => !s.batch_id && s.source === "workbench")],
      ["프로젝트·예제 데이터", sources.filter(s => !s.batch_id && s.source !== "workbench")]
    ]) {
      if (rows.length) sections.push(`<h3>${heading}</h3>` + rows.map(sourceRow).join(""));
    }
    el("sources").innerHTML = sections.join("") || '<p class="dc-empty">선택할 데이터셋이 없습니다. <a href="#workspace/truth">데이터 생성에서 센서를 선택해 실행하세요.</a></p>';
    sync();
  }

  function selectBatch(id) {
    if (saving) return;
    if (originNode) {
      notice("이 PC의 배치를 선택하려면 원본 노드를 이 PC로 바꾸세요.", true);
      return;
    }
    selected.clear();
    for (const source of groups.get(id) || []) selected.add(source.id);
    invalidate();
    el("split-settings").scrollIntoView({block: "start"});
    el("TRAIN").focus({preventScroll: true});
  }

  function distributions(members) {
    const rows = [];
    for (const [field, label, format] of [["spacecraft", "위성", displayTag], ["attitude_model", "자세", labelFor]]) {
      const counts = new Map();
      for (const member of members) {
        const value = format(member[field]) || "정보 없음";
        if (!counts.has(value)) counts.set(value, {TRAIN: 0, VALID: 0, TEST: 0});
        counts.get(value)[member.split]++;
      }
      for (const [value, totals] of [...counts].sort(([a], [b]) => a.localeCompare(b, "ko"))) {
        rows.push(`<tr><th scope="row">${esc(label)} · ${esc(value)}</th>
          ${splits.map((split) => `<td>${fmt(totals[split])}</td>`).join("")}</tr>`);
      }
    }
    return `<details class="dc-groups"><summary>분할별 위성·자세 분포 보기</summary>
      <table class="dc-counts" aria-label="위성·자세별 실행 수"><thead><tr><th scope="col">실행 수</th>
        ${splits.map((split) => `<th scope="col">${split}</th>`).join("")}</tr></thead>
        <tbody>${rows.join("")}</tbody></table></details>`;
  }

  function manifestSummary(manifest, showAssetResults = false) {
    const rows = splits.map((split) => {
      const count = manifest.counts[split];
      return `<tr><th scope="row"><span class="dc-split dc-${split.toLowerCase()}">${split}</span></th>
        <td>${fmt(manifest.ratios[split])}%</td><td>${fmt(count.groups)}</td>
        <td>${fmt(count.datasets)}</td><td>${fmt(count.windows)}${Disturbances.badge(manifest.disturbance_windows_by_split?.[split])}</td></tr>`;
    }).join("");
    const members = new Map(manifest.members.map((item) => [item.id, item]));
    const groups = manifest.groups.map((group) => {
      const runs = group.dataset_ids.map((id) => {
        const member = members.get(id);
        const result = showAssetResults && /^asset:[a-f0-9]{64}$/.test(id) ? `<details data-result-asset="${id.slice(6)}"><summary>센서 교란 기록 보기</summary><div aria-live="polite"></div></details>` : "";
        return `<li>${esc(member?.label || id)}${Disturbances.badge(member?.disturbance_windows)} <small>· ${esc(id)}</small>${result}</li>`;
      }).join("");
      return `<li class="dc-group"><span class="dc-split dc-${esc(group.split.toLowerCase())}">${esc(group.split)}</span><ul>${runs}</ul></li>`;
    }).join("");
    return `<table class="dc-counts" aria-label="분할별 배정 결과">
      <thead><tr><th scope="col">분할</th><th scope="col">목표 비율</th><th scope="col">그룹</th><th scope="col">실행</th><th scope="col">시간창</th></tr></thead>
      <tbody>${rows}</tbody></table>
      ${manifest.warnings?.length ? `<ul class="dc-warnings">${manifest.warnings.map((msg) => `<li>${esc(msg)}</li>`).join("")}</ul>` : ""}
      ${distributions(manifest.members)}
      <details class="dc-groups"><summary>그룹별 원본 실행 보기 (${fmt(manifest.groups.length)}개 그룹)</summary><ul>${groups}</ul></details>`;
  }

  function payload() {
    const ratios = {};
    for (const key of splits) {
      const input = el(key);
      if (!input.reportValidity()) return null;
      ratios[key] = input.valueAsNumber;
    }
    if (Math.abs(Object.values(ratios).reduce((sum, value) => sum + value, 0) - 100) > 1e-8) {
      notice("TRAIN, VALID, TEST 비율의 합을 100%로 맞춰 주세요.", true);
      el("TRAIN").focus();
      return null;
    }
    if (!el("seed").reportValidity()) return null;
    return {name: el("name").value.trim(), dataset_ids: [...selected], ratios,
      seed: el("seed").valueAsNumber, group_overlaps: el("overlap").checked};
  }

  function post(url, body) {
    return api(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  }

  function showSources(rows) {
    sources = rows;
    groups.clear();
    for (const source of rows) {
      if (!source.batch_id) continue;
      if (!groups.has(source.batch_id)) groups.set(source.batch_id, []);
      groups.get(source.batch_id).push(source);
    }
    for (const members of groups.values()) members.sort((a,b) => a.batch_index - b.batch_index);
    renderSources();
  }

  function sourceSettings() {
    el("order-field").hidden = !originNode;
    const name = el("name").closest("label");
    if (originNode) el("preview-button").before(name);
    else el("save-area").prepend(name);
  }

  async function chooseOrigin() {
    const next = originNodes.find(n => n.node_id === el("origin").value);
    if (selected.size) {
      el("origin").value = originNode?.node_id || "";
      notice("다른 노드 또는 이 PC의 원본을 섞을 수 없습니다. 현재 선택을 해제한 뒤 원본 노드를 바꾸세요.", true);
      return;
    }
    const ticket = ++originRequest, route = location.hash;
    const active = () => ticket === originRequest && location.hash === route;
    originNode = next || null;
    invalidate();
    sourcePages.clear();
    sourceSettings();
    if (!next) { showSources(localSources); return; }
    showSources([]);
    el("sources").textContent = next.label + "에서 원본 목록을 읽는 중…";
    try {
      const response = await ClusterPlacement.collectionJob(next, {action:"list"}, active);
      if (!active() || !response) return;
      showSources(response.result.sources.map(row => ({...row, batch_name:row.batch_name || row.batch_id,
        label:row.label || (row.batch_id && row.batch_index != null ? (row.batch_name || row.batch_id) + " · " + row.batch_index : row.id)})));
    } catch (error) { if (active()) el("sources").textContent = error.message; }
  }

  function remoteParams(action, body) {
    const {dataset_ids, ...settings} = body;
    const rows = new Map(sources.map(s => [s.id,s]));
    const members = dataset_ids.map(id => {
      const row = rows.get(id);
      if (!row || row.origin_node_id !== originNode.node_id)
        throw new Error("멤버가 모두 선택한 노드의 원본이어야 합니다.");
      const member = {origin_node_id:row.origin_node_id,local_id:id,manifest_sha256:row.manifest_sha256,split_sha256:row.split_sha256};
      if (row.asset_id) member.asset_id = row.asset_id;
      return member;
    });
    return {action, ...settings, members, split_order:el("order").value};
  }

  async function createPreview() {
    const body = payload();
    if (!body || saving || previewing) return;
    invalidate();
    const ticket = revision;
    previewing = true;
    sync();
    try {
      const route = location.hash;
      const result = originNode ? (await ClusterPlacement.collectionJob(originNode, remoteParams("preview", body),
        () => ticket === revision && location.hash === route))?.result.preview : await post("/api/collections/preview", body);
      if (ticket !== revision || !result) return;
      preview = result;
      el("preview").innerHTML = manifestSummary(result);
      el("save-area").hidden = !result.can_save;
      el("preview-area").hidden = false;
      el("preview-area").scrollIntoView({block: "nearest"});
    } catch (err) {
      if (ticket === revision) notice(err.message, true);
    } finally {
      if (ticket === revision) { previewing = false; sync(); }
    }
  }

  function renderVersions(id) {
    el("versions-field").hidden = !versions.length;
    el("versions").innerHTML = versions.map((version) => `<option value="${esc(version.id)}">${esc(version.name)} · v${esc(version.version)}${version.source_batch_id ? " · 일괄 생성" : ""}${version.remote ? " · 다른 PC가 맡긴 묶음" : ""}${Disturbances.badge(version.disturbance_windows)}</option>`).join("");
    if (versions.some((version) => version.id === id)) el("versions").value = id;
  }

  function renderVersion(version) {
    const order = version.split_order === "chronological" ? "UTC 시간순" : `시드로 섞기 · 시드 ${esc(version.seed)}`;
    const origin = batches.find(batch => batch.id === version.source_batch_id);
    el("detail").innerHTML = `
      ${version.remote ? "<p>다른 PC가 맡긴 묶음</p>" : ""}
      ${version.source_batch_id ? (origin ? `<a href="${BatchRecords.managementLink(origin.id)}">원본: 일괄 생성 ${esc(origin.name)}</a>` : "<p>원본: 일괄 생성 (삭제됨)</p>") : ""}
      <div class="dc-saved-meta"><p>${esc(utc(version.created_at))} · ${order} · UTC 구간 겹침 ${version.group_overlaps ? "묶음" : "허용"}</p>
        <div class="dc-actions"><a class="button secondary" href="/api/collections/${encodeURIComponent(version.id)}/training-index.csv" download>학습 인덱스 CSV</a>
        <a class="button secondary" href="#filter/collection/${encodeURIComponent(version.id)}">${ico("signal")}필터 분석에서 열기</a>
        <a class="button secondary" href="#experiments/collection/${encodeURIComponent(version.id)}">실험 비교</a></div></div>
      ${manifestSummary(version, true)}`;
    for (const panel of el("detail").querySelectorAll("[data-result-asset]")) {
      panel.ontoggle = async () => {
        if (!panel.open || panel.dataset.loaded) return;
        panel.dataset.loaded = "true";
        const target = panel.querySelector("div");
        target.textContent = "센서 교란 기록을 불러오는 중입니다.";
        try {
          await Disturbances.assetResult(target, panel.dataset.resultAsset);
        } catch (error) {
          delete panel.dataset.loaded;
          target.textContent = error.message;
        }
      };
    }
    const link = el("detail").querySelector('a[href^="#collections/batch/"]');
    if (link) link.onclick = event => {
      if (location.hash !== link.hash) return;
      event.preventDefault();
      open(version.id, version.source_batch_id);
    };
    paintIcons(el("detail"));
  }

  async function showVersion(id) {
    const ticket = ++detailRequest;
    el("detail").textContent = id ? "버전을 불러오는 중…" : "아직 저장된 버전이 없습니다.";
    if (!id) return;
    try {
      const version = await api("/api/collections/" + encodeURIComponent(id));
      if (ticket === detailRequest) renderVersion(version);
    } catch (err) {
      if (ticket === detailRequest) el("detail").textContent = err.message;
    }
  }

  async function saveVersion() {
    if (saving || !preview?.can_save) return;
    const body = payload();
    if (!body?.name) return;
    saving = true;
    notice("");
    sync();
    try {
      if (originNode) {
        const route = location.hash;
        notice("노드에서 묶음 저장을 기다리는 중…");
        const result = await ClusterPlacement.collectionJob(originNode, {...remoteParams("create",body),preview_token:preview.preview_token},
          () => location.hash === route);
        if (!result) { notice(""); return; }
        invalidate();
        notice(originNode.label + "에 묶음을 저장했습니다. ");
        const link = document.createElement("a");
        link.href = "#cluster/jobs/" + result.id + "/result"; link.textContent = "작업 결과 열기";
        el("status").append(link);
        return;
      }
      const version = await post("/api/collections", {...body, preview_token: preview.preview_token});
      ++detailRequest;
      versions = [version, ...versions.filter((item) => item.id !== version.id)];
      renderVersions(version.id);
      renderVersion(version);
      invalidate();
      notice(`${version.name} v${version.version} 버전을 저장했습니다.`);
      el("versions").focus();
    } catch (err) {
      if (err.status === 409) invalidate();
      notice(err.message, true);
    } finally {
      saving = false;
      sync();
    }
  }

  async function open(wantedVersion, wantedBatch) {
    if (!el("builder")) mount();
    if (saving) return;
    const previousId = wantedVersion || el("versions").value;
    const ticket = ++listRequest;
    ++originRequest;
    if (originNode) selected.clear();
    originNode = null;
    originNodes = [];
    localSources = [];
    el("origin-field").hidden = true;
    sourceSettings();
    ++detailRequest;
    invalidate();
    sources = [];
    el("replay-card").hidden = true;
    el("source-tools").hidden = true;
    el("sources").textContent = "원본 실행을 불러오는 중…";
    el("versions-field").hidden = true;
    el("detail").textContent = "버전 목록을 불러오는 중…";
    sync();
    // A returning view can still contain controls for the previous snapshot. The
    // source request also holds read leases until it has assembled the new list.
    const batchList = el("batch-list");
    batchList.inert = true;
    batchList.setAttribute("aria-busy", "true");
    const settle = (request) => request.then((value) => ({status: "fulfilled", value}),
      (reason) => ({status: "rejected", reason}));
    const sourceRequest = settle(api("/api/collections/sources"));
    const versionRequest = settle(api("/api/collections"));
    window.ClusterPlacement?.collectionNodes().then(nodes => {
      if (ticket !== listRequest) return;
      originNodes = nodes;
      el("origin").replaceChildren(new Option("이 PC",""), ...nodes.map(n => new Option(n.label + " · " + n.display_no + "번",n.node_id)));
      el("origin-field").hidden = !nodes.length;
    }).catch(error => { if (ticket === listRequest) notice(error.message,true); });
    // The batch list is short; draw it without waiting for the source list, which reads every run.
    // It stays inert until the sources are in, as the source request holds the runs' read leases.
    const batchResult = await settle(api("/api/batches"));
    if (ticket !== listRequest) return;
    batches = batchResult.status === "fulfilled" ? batchResult.value.batches : [];
    if (wantedBatch) records.expand(wantedBatch);
    if (batchResult.status === "rejected") el("batch-list").textContent = batchResult.reason.message;
    else records.render(el("batch-list"), batches.map(records.row).join("") || '<p class="dc-empty">아직 일괄 생성한 작업이 없습니다.</p>');
    if (wantedBatch !== undefined) {
      const target = el("batch-list").querySelector(`[data-batch="${CSS.escape(wantedBatch)}"]`);
      (target || el("batches")).scrollIntoView({block: "start"});
    }
    const [sourceResult, versionResult] = await Promise.all([sourceRequest, versionRequest]);
    if (ticket !== listRequest) return;
    batchList.inert = false;
    batchList.removeAttribute("aria-busy");
    if (sourceResult.status === "fulfilled") {
      localSources = sourceResult.value.sources;
      const collections = versionResult.status === "fulfilled" ? versionResult.value.collections : [];
      GracefoTestEvaluation.mount(el("test-evaluation"), [...localSources,
        ...collections.map(c => ({kind:"collection", id:c.id, label:c.name}))], renderSources);
      const measured = localSources.filter(s => s.replay_profiles?.length);
      el("replay-source").innerHTML = '<option value="">실측 묶음 선택</option>' + measured.map(s =>
        `<option value="${esc(s.id)}">${esc(s.label)}</option>`).join("");
      el("replay-card").hidden = !measured.length;
      resetReplay();
      const valid = new Set((originNode ? sources : localSources).map((source) => source.id));
      for (const id of selected) if (!valid.has(id)) selected.delete(id);
      if (!originNode) showSources(localSources);
    } else if (!originNode) {
      el("sources").textContent = sourceResult.reason.message;
    }
    if (versionResult.status === "fulfilled") {
      versions = versionResult.value.collections;
      renderVersions(previousId);
      await showVersion(el("versions").value);
    } else {
      el("detail").textContent = versionResult.reason.message;
    }
  }

  async function openReplay(id) {
    await open();
    if (location.hash !== "#collections/replay/" + id) return;
    el("replay-source").value = id;
    resetReplay();
    if (!el("replay-source").value) {
      notice("선택한 실측 묶음을 찾을 수 없습니다.", true);
      return;
    }
    el("replay-open").click();
    el("replay-card").scrollIntoView({block: "start"});
  }

  return {open, openReplay};
})();
