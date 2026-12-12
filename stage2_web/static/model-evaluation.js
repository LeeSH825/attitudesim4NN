"use strict";

window.ModelEvaluation = (() => {
  const endpoint = run => "/api/stage9/runs/" + encodeURIComponent(run) + "/test-evaluation";
  const reasons = {node_failed:"노드 TEST 실패", node_cancelled:"노드 TEST 취소",
    no_result:"노드 TEST 결과 없음", rejected:"노드 결과 대조 거부"};
  let names, refreshAt = 0;
  async function nodeName(id) {
    if (!names || Date.now() >= refreshAt) {
      refreshAt = Date.now() + 30000;
      names = api("/api/cluster/nodes").then(data => new Map(data.nodes.map(n => [n.node_id,n.label])))
        .catch(() => new Map());
    }
    return (await names).get(id) || id;
  }
  if (window.customElements) customElements.define("evaluation-pc", class extends HTMLElement {
    async connectedCallback() {
      const id = this.dataset.nodeId;
      if (!id) return;
      this.textContent = "평가한 PC · " + await nodeName(id);
    }
  });
  function evaluator(record) {
    const pc = document.createElement("evaluation-pc");
    const id = record.evaluated_by?.node_id || record.node_id;
    if (id) pc.dataset.nodeId = id;
    pc.textContent = "평가한 PC · " + (id || "이 PC");
    return pc;
  }
  function progress(done, total) {
    return "노드에서 TEST 평가 중 " + done + "/" + total + "창";
  }
  const transfers = new Map();
  function updateTransfer(id, result) {
    transfers.set(id, result);
    window.dispatchEvent(new CustomEvent("test-arrays-updated", {detail:id}));
  }
  async function fetchArrays(id) {
    if (transfers.get(id)?.state === "transferring") return;
    updateTransfer(id, {state:"transferring"});
    try {
      const {csrf} = await api("/api/cluster/session");
      const post = body => api("/api/cluster/test_arrays", {method:"POST", headers:{"Content-Type":"application/json",
        "X-Orbit-CSRF":csrf}, body:JSON.stringify(body)});
      const result = await post(id === "all" ? {all:true} : {id});
      const items = id === "all" ? result.items : [result];
      for (;;) {
        for (const item of items) updateTransfer(item.id, item);
        const pending = items.filter(item => item.state === "transferring");
        if (id === "all") {
          const state = pending.length ? "transferring" : items.some(item => item.state !== "available") ? "unavailable" : "available";
          updateTransfer(id, {state, items});
        }
        if (!pending.length) return;
        await new Promise(resolve => setTimeout(resolve, 1200));
        for (const item of pending) {
          try { Object.assign(item, await post({id:item.id})); }
          catch (error) { Object.assign(item, {state:"unavailable", detail:error.message}); }
        }
      }
    } catch (error) {
      updateTransfer(id, {state:"unavailable", detail:error.message});
    }
  }
  if (window.customElements) customElements.define("test-graph-arrays", class extends HTMLElement {
    connectedCallback() {
      this.refresh = event => { if (event.detail === this.dataset.id) this.render(); };
      window.addEventListener("test-arrays-updated", this.refresh);
      this.render();
    }
    disconnectedCallback() { window.removeEventListener("test-arrays-updated", this.refresh); }
    render() {
      const {id, state, nodeId, detail} = this.dataset, all = id === "all";
      const latest = state === "local" ? null : transfers.get(id);
      const arrays = latest?.arrays || {state, node_id:nodeId, detail};
      const label = document.createElement("span");
      label.setAttribute("role", "status");
      const busy = latest?.state === "transferring";
      if (all) {
        const failures = (latest?.items || []).filter(item => ["rejected","unavailable"].includes(item.state));
        const details = failures.map(item => item.detail || item.arrays?.detail || item.reason);
        label.textContent = [...new Set([busy && "그래프 자료를 가져오는 중", latest?.detail, ...details,
          latest?.state === "available" && "그래프 자료: 이 PC"].filter(Boolean))].join(" · ");
      } else if (busy) label.textContent = "그래프 자료를 가져오는 중";
      else if (latest?.detail || arrays.detail) label.textContent = latest?.detail || arrays.detail;
      else if (arrays.state === "local") label.textContent = "그래프 자료: 이 PC";
      else {
        const node = arrays.node_id || nodeId;
        const caption = name => "그래프 자료: 노드에 있음 (" + name + ")";
        label.textContent = caption(node || "알 수 없음");
        if (node) nodeName(node).then(name => { label.textContent = caption(name); });
      }
      this.replaceChildren(label);
      if (!all && arrays.state === "local") return;
      const button = document.createElement("button");
      button.type = "button"; button.className = all ? "button secondary" : "mini-button";
      button.textContent = all ? "그래프 자료 모두 가져오기" : "그래프 자료 가져오기";
      button.disabled = busy || !id;
      button.onclick = () => fetchArrays(id);
      if (!id) button.title = "이 PC에 모델과 TEST 요약을 먼저 가져오세요.";
      this.append(" ", button);
    }
  });
  function arraysControl(record) {
    if (!record.arrays && record.state !== "complete") return document.createElement("span");
    const el = document.createElement("test-graph-arrays");
    const arrays = record.arrays || {state:"local"};
    if (record.id) el.dataset.id = record.id;
    el.dataset.state = arrays.state;
    if (arrays.node_id) el.dataset.nodeId = arrays.node_id;
    if (arrays.detail) el.dataset.detail = arrays.detail;
    return el;
  }
  function fallbackText(test) {
    return [...new Set([reasons[test.fallback?.reason], test.fallback?.detail].filter(Boolean))].join(" · ");
  }
  function testStatus(cell, row, localTest) {
    function render(test) {
      cell.replaceChildren();
      if (test.state === "complete") {
        const rms = test.rms_deg ?? test.split_rms_deg ?? test.mekf_rms_deg;
        cell.append("TEST " + test.windows + "창 · ", rms == null ? "" : rms.toFixed(4) + "° · ", evaluator(test));
        cell.append(" · ", arraysControl(test));
      } else cell.textContent = test.error || reasons[test.state === "skipped" ? "node_cancelled" : "node_failed"];
      if (test.fallback) cell.append(" · " + fallbackText(test));
    }
    if (row.test) render({...row.test, id:null, arrays:{state:"remote", node_id:row.test.node_id}});
    else if (row.test_total != null) cell.textContent = progress(row.test_done, row.test_total);
    else cell.textContent = "—";
    if (row.result_asset_id && localTest) localTest(row).then(test => {
      if (test && ["complete","failed"].includes(test.state)) render(test);
    }).catch(() => {});
  }
  let loadingImports;
  function importedFiles() {
    loadingImports ||= api("/api/cluster/imports").then(data => new Map(data.imports.map(r => [r.asset_id,r.local_id])))
      .finally(() => { loadingImports = null; });
    return loadingImports;
  }
  function tableTests(node, self, localId, assets = []) {
    const summaries = new Map(assets.filter(a => a.kind === "test_evaluation_result").map(a => [a.local_id, a]));
    return async row => {
      const own = node && node === self, key = row.local_id || localId;
      const imports = own ? null : await importedFiles();
      const summary = summaries.get(key);
      const aid = row.test?.asset_id || summary?.asset_id;
      const testId = own ? summary?.test_id : imports.get(aid);
      if (testId) {
        try {
          const result = await api("/api/stage9/test-evaluations/" + encodeURIComponent(testId));
          if (result.state === "complete" && (own || result.summary_asset_id === aid)) return result;
        } catch (error) { if (error.status !== 404) throw error; }
      }
      const run = own ? "web_stage9/" + key : imports.get(row.result_asset_id);
      return run && api(endpoint(run));
    };
  }
  function forJob(job, label) {
    if (job.status !== "done" || !job.run_id || job.kind === "evaluate_model") return null;
    return {label:label || job.name, run:job.run_id};
  }
  function settingsText(record) {
    const settings = record.run_settings;
    const past = record.legacy_selection ? " · " + record.legacy_selection : "";
    if (!settings) return "실행 설정 · 기록 없음" + past;
    const text = (value, unit = "") => value == null ? "기록 없음" : String(value) + unit;
    const mag = {legacy:"축별 잔차 손실 (기존)", none:"없음", direction:"방향 오차 손실 추가"};
    return [
      "자력계 보정 " + (mag[settings.mag_nn] || "기록 없음"), "시드 " + text(settings.seed),
      "자이로 σ " + text(settings.gyro_rad_s, " rad/s") + " (" + text(settings.gyro_source) + ")",
      "자력계 σ " + text(settings.mag_uT, " µT") + " (" + text(settings.mag_source) + ")",
      "모델 선택 VALID " + text(settings.validation_windows, "창"), "최종 TEST " + text(settings.test_windows, "창")
    ].join(" · ") + past;
  }
  function actions(container, models, {bulk = false} = {}) {
    if (bulk) return;
    for (const model of models.filter(Boolean)) {
      const section = document.createElement("div");
      const result = document.createElement("p");
      result.setAttribute("role", "status");
      const button = document.createElement("button");
      button.type = "button"; button.className = "button secondary"; button.disabled = true;
      button.textContent = "TEST 전체 평가";
      section.append(result, button); container.append(section);
      let sha;
      let run = model.run;
      function render(data) {
        sha = data.checkpoint_sha256 || sha;
        const done = data.state === "complete";
        result.textContent = done ? `TEST 전체 ${data.windows}창 · 자세 오차 RMS ${(data.rms_deg ?? data.split_rms_deg ?? data.mekf_rms_deg).toFixed(4)}°` :
          data.state === "failed" ? "TEST 평가 실패 · " + (data.error || "") :
          data.state === "running" ? "TEST 평가 중" : "저장된 TEST 평가가 없습니다.";
        if (done) result.append(" · ", evaluator(data), " · ", arraysControl(data));
        if (data.fallback) result.append(" · " + fallbackText(data));
        if (done && data.id) {
          const link = document.createElement("a");
          link.href = "/api/stage9/test-evaluations/" + encodeURIComponent(data.id);
          link.textContent = "TEST 결과 열기"; link.target = "_blank"; link.rel = "noopener";
          result.append(" · ", link);
        }
        button.disabled = !sha || data.state === "running";
        button.textContent = done ? "TEST 전체 다시 평가" : "TEST 전체 평가";
        if (data.state === "running" && section.isConnected) setTimeout(load, 1500);
      }
      async function load() {
        try {
          if (!run && model.asset) {
            run = (await importedFiles()).get(model.asset);
            if (!run) {
              result.textContent = "이 PC에 모델을 가져오면 TEST 결과를 확인할 수 있습니다.";
              return;
            }
          }
          if (run) render(await api(endpoint(run)));
        }
        catch (error) { result.textContent = error.message; }
      }
      button.onclick = async () => {
        button.disabled = true;
        result.textContent = "TEST 평가 중";
        try {
          render(await api(endpoint(run), {method:"POST", headers:{"Content-Type":"application/json"},
            body:JSON.stringify({checkpoint_sha256:sha})}));
        } catch (error) { result.textContent = error.message; button.disabled = false; }
      };
      load();
    }
  }
  return {forJob, actions, settingsText, evaluator, progress, testStatus, arraysControl, tableTests, nodeName};
})();
