"use strict";

window.ModelEvaluation = (() => {
  const endpoint = run => "/api/stage9/runs/" + encodeURIComponent(run) + "/test-evaluation";
  const reasons = {node_failed:"노드 TEST 실패", node_cancelled:"노드 TEST 취소",
    no_result:"노드 TEST 결과 없음", rejected:"노드 결과 대조 거부"};
  let names, refreshAt = 0;
  if (window.customElements) customElements.define("evaluation-pc", class extends HTMLElement {
    async connectedCallback() {
      const id = this.dataset.nodeId;
      if (!id) return;
      if (!names || Date.now() >= refreshAt) {
        refreshAt = Date.now() + 30000;
        names = api("/api/cluster/nodes").then(data => new Map(data.nodes.map(n => [n.node_id,n.label])))
          .catch(() => new Map());
      }
      this.textContent = "평가한 PC · " + ((await names).get(id) || id);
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
  function testStatus(cell, row) {
    if (row.test) {
      const test = row.test;
      if (test.state === "complete") {
        const rms = test.rms_deg ?? test.split_rms_deg ?? test.mekf_rms_deg;
        cell.append("TEST " + test.windows + "창 · ", rms == null ? "" : rms.toFixed(4) + "° · ", evaluator(test));
      } else cell.textContent = reasons[test.state === "skipped" ? "node_cancelled" : "node_failed"];
    } else if (row.test_total != null) cell.textContent = progress(row.test_done, row.test_total);
    else cell.textContent = "—";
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
        if (done) result.append(" · ", evaluator(data));
        if (reasons[data.fallback?.reason]) result.append(" · " + reasons[data.fallback.reason]);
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
            const catalog = await api("/api/stage9");
            run = catalog.imported_runs.find(item => item.asset_id === model.asset)?.id;
            if (!run) {
              result.textContent = "이 PC에 모델을 가져오면 원본 자료의 TEST 결과를 확인할 수 있습니다.";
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
  return {forJob, actions, settingsText, evaluator, progress, testStatus};
})();
