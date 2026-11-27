"use strict";

window.DatasetCollections = (() => {
  const splits = ["TRAIN", "VALID", "TEST"];
  const el = (id) => document.getElementById("dc-" + id);
  const selected = new Set();
  let sources = [];
  let versions = [];
  let preview = null;
  let listRequest = 0;
  let detailRequest = 0;
  let revision = 0;
  let previewing = false;
  let saving = false;

  function mount() {
    const host = get("dataset-collections");
    host.innerHTML = `
      <div class="history-header">
        <div><h1 id="collections-title">데이터셋 관리</h1>
          <p class="dc-lede">생성한 센서 데이터를 시나리오 단위로 분할하고 저장된 버전을 확인하세요.</p></div>
        <button class="button secondary" type="button" id="dc-refresh">${ico("reset")}목록 새로고침</button>
      </div>
      <fieldset id="dc-builder" class="dc-builder" aria-label="데이터셋 분할 설정">
        <section class="card dc-card">
          <div class="section-bar"><h2>원본 실행</h2><span id="dc-selected" class="dc-total"></span></div>
          <div id="dc-source-tools" class="dc-source-tools" hidden>
            <label><input type="checkbox" id="dc-all"> 전체 선택</label><span id="dc-source-count"></span>
          </div>
          <div id="dc-sources" class="dc-sources"></div>
        </section>
        <section class="card dc-card">
          <div class="section-bar"><h2>분할 설정</h2></div>
          <p class="dc-description">같은 참값 시나리오의 실행과 시간창을 한 그룹으로 배정합니다. 원본 GUARD는 제외하며, 원본 TEST 시간창도 이 버전에서는 TRAIN에 배정될 수 있습니다.</p>
          <span class="field-caption">그룹 수 기준 목표 비율</span>
          <div class="dc-ratios">${splits.map((split, index) => `
            <label class="field"><span>${split} (%)</span><input type="number" id="dc-${split}"
              value="${[70, 15, 15][index]}" min="0" max="100" step="any" required></label>`).join("")}</div>
          <label class="field dc-seed"><span>분할 시드</span><input type="number" id="dc-seed" value="42" min="0" max="4294967295" step="1" required></label>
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
    el("sources").addEventListener("change", (event) => {
      const box = event.target;
      if (!box.matches("input[data-source]")) return;
      if (box.checked) selected.add(box.value);
      else selected.delete(box.value);
      invalidate();
    });
    el("all").addEventListener("change", () => {
      const checked = el("all").checked;
      selected.clear();
      if (checked) sources.forEach((source) => selected.add(source.id));
      for (const box of el("sources").querySelectorAll("input[data-source]")) box.checked = checked;
      invalidate();
    });
    for (const key of [...splits, "seed", "overlap"]) el(key).addEventListener("input", invalidate);
    el("name").addEventListener("input", sync);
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
    el("selected").textContent = fmt(selected.size) + "개 선택";
    el("all").checked = sources.length > 0 && selected.size === sources.length;
    el("all").indeterminate = selected.size > 0 && selected.size < sources.length;
    el("preview-button").disabled = !sources.length || !selected.size || previewing || saving;
    el("preview-button").textContent = previewing ? "분할 계산 중…" : "분할 미리보기";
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

  function renderSources() {
    el("source-tools").hidden = !sources.length;
    el("source-count").textContent = "실행 " + fmt(sources.length) + "개";
    el("sources").innerHTML = sources.map((source) => {
      const sensors = source.sensor_profiles || {};
      const runId = /^[\da-f]{32}$/i.test(source.id) ? source.id.slice(0, 8) : source.id;
      const metadata = [runId, displayTag(source.spacecraft), labelFor(source.attitude_model), utc(source.epoch_utc), durationText(source.duration_s)].filter((part) => part && part !== "—");
      const profiles = [["자이로", sensors.gyro], ["자력계", sensors.mag]]
        .filter(([, values]) => values?.length).map(([label, values]) => label + " " + values.join(", "));
      return `<label class="dc-source"><input type="checkbox" data-source value="${esc(source.id)}" ${selected.has(source.id) ? "checked" : ""}>
        <span><strong>${esc(source.label || source.id)}</strong>
          <small>${esc(metadata.join(" · "))}</small>
          ${profiles.length ? `<small>${esc(profiles.join(" · "))}</small>` : ""}
        </span><span class="dc-windows">시간창 ${fmt(source.window_count)}개
          ${source.window_s != null ? `<small>창당 ${esc(durationText(source.window_s))}</small>` : ""}</span></label>`;
    }).join("") || '<p class="dc-empty">선택할 데이터셋이 없습니다. <a href="#workspace/truth">데이터 생성에서 센서를 선택해 실행하세요.</a></p>';
    sync();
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

  function manifestSummary(manifest) {
    const rows = splits.map((split) => {
      const count = manifest.counts[split];
      return `<tr><th scope="row"><span class="dc-split dc-${split.toLowerCase()}">${split}</span></th>
        <td>${fmt(manifest.ratios[split])}%</td><td>${fmt(count.groups)}</td>
        <td>${fmt(count.datasets)}</td><td>${fmt(count.windows)}</td></tr>`;
    }).join("");
    const members = new Map(manifest.members.map((item) => [item.id, item]));
    const groups = manifest.groups.map((group) => {
      const runs = group.dataset_ids.map((id) => {
        const member = members.get(id);
        return `<li>${esc(member?.label || id)} <small>· ${esc(id)}</small></li>`;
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

  async function createPreview() {
    const body = payload();
    if (!body || saving || previewing) return;
    invalidate();
    const ticket = revision;
    previewing = true;
    sync();
    try {
      const result = await post("/api/collections/preview", body);
      if (ticket !== revision) return;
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
    el("versions").innerHTML = versions.map((version) => `<option value="${esc(version.id)}">${esc(version.name)} · v${esc(version.version)}</option>`).join("");
    if (versions.some((version) => version.id === id)) el("versions").value = id;
  }

  function renderVersion(version) {
    const order = version.split_order === "chronological" ? "UTC 시간순" : `시드로 섞기 · 시드 ${esc(version.seed)}`;
    el("detail").innerHTML = `
      <div class="dc-saved-meta"><p>${esc(utc(version.created_at))} · ${order} · UTC 구간 겹침 ${version.group_overlaps ? "묶음" : "허용"}</p>
        <div class="dc-actions"><a class="button secondary" href="/api/collections/${encodeURIComponent(version.id)}/training-index.csv" download>학습 인덱스 CSV</a>
        <a class="button secondary" href="#filter/collection/${encodeURIComponent(version.id)}">${ico("signal")}필터 분석에서 열기</a>
        <a class="button secondary" href="#experiments/collection/${encodeURIComponent(version.id)}">실험 비교</a></div></div>
      ${manifestSummary(version)}`;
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

  async function open(wantedVersion) {
    if (!el("builder")) mount();
    if (saving) return;
    const previousId = wantedVersion || el("versions").value;
    const ticket = ++listRequest;
    ++detailRequest;
    invalidate();
    sources = [];
    el("source-tools").hidden = true;
    el("sources").textContent = "원본 실행을 불러오는 중…";
    el("versions-field").hidden = true;
    el("detail").textContent = "버전 목록을 불러오는 중…";
    sync();
    const [sourceResult, versionResult] = await Promise.allSettled([
      api("/api/collections/sources"), api("/api/collections"),
    ]);
    if (ticket !== listRequest) return;
    if (sourceResult.status === "fulfilled") {
      sources = sourceResult.value.sources;
      const valid = new Set(sources.map((source) => source.id));
      for (const id of selected) if (!valid.has(id)) selected.delete(id);
      renderSources();
    } else {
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

  return {open};
})();
