"use strict";

window.ClusterResults = (() => {
  const reasons = {provider_offline:"공급 노드 오프라인", no_replica:"확인된 사본 없음",
    provider_not_authorized:"공급 노드 권한 없음", provider_unreachable:"공급 노드 연결 실패",
    hash_mismatch:"파일 해시 불일치", result_unavailable:"결과 본문 열람 불가"};
  const states = {queued:"배정 대기",preparing:"준비 중",running:"실행 중",publishing:"결과 게시 중",
    succeeded:"완료",done:"완료",cancelled:"취소",failed:"실패",unknown:"미확정"};
  const parts = {settings:["settings", "생성 설정"], summary:["graph", "생성 그래프"], download:["zip", "생성 ZIP 다운로드"],
    model:["model", "모델 다운로드"], config:["config", "학습 설정"], curve:["curve", "VALID 곡선"]};
  const kinds = {generation_result:"생성 결과",training_result:"선택 모델",evaluation_result:"평가 결과",training_curve:"학습 곡선",collection:"데이터셋 묶음"};
  function el(tag, text) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    return node;
  }
  function section(key, title) {
    const node = el("section");
    node.className = "card cluster-card"; node.append(window.ClusterHelp.mark(el("h2",title), key)); return node;
  }
  const when = t => t == null ? "미상" : new Date(typeof t === "number" ? t * 1000 : t).toLocaleString("ko-KR");
  async function fetchPart(path,signal) {
    const response = await fetch(path,{credentials:"same-origin",cache:"no-store",redirect:"error",signal});
    const data = await response.json();
    if (!response.ok) throw new Error(reasons[data.supply_reason] || reasons[data.reason] || data.error || "결과 열람에 실패했습니다.");
    return data;
  }
  function central(job, stale, saved) {
    const card = section("summary", "중앙 요약");
    const info = (key, value) => window.ClusterHelp.mark(el("p", value), key);
    const {events = [], attempts = []} = job, latest = attempts.at(-1);
    const confirmed = job.last_confirmed_status || job.status;
    card.append(info("job-id", "작업 ID · " + job.job_id),info("result-state", "마지막 확정 상태 · " + (states[confirmed] || confirmed)),
      info("result-event", "최근 사건 · " + when(job.last_event_at ?? events.at(-1)?.received_at ?? job.updated_at)));
    if (stale) card.append(info("stale", "조정자 연결 대기 · 마지막 응답 저장 " + when(saved)));
    if (latest) card.append(info("attempt-id", "시도 ID · " + latest.attempt_id),info("run-id", "로컬 ID · " + (latest.local_id || "미확정")));
    if (latest && ["preparing","running","publishing"].includes(job.status)) {
      card.append(info("last-progress", "마지막 진행 · " + [states[latest.state] || latest.state,latest.stage,
        latest.progress == null ? null : latest.progress + "%"].filter(Boolean).join(" · ")));
    }
    if (job.kind === "generate") return card;
    const result = latest?.result || {}, progress = job.summary || events.at(-1)?.summary || {};
    if (job.kind === "generate_batch") {
      const counts = progress.batch;
      if (counts) card.append(info("last-progress", `묶음 실행 · 완료 ${counts.done.toLocaleString("ko-KR")} / ${counts.total.toLocaleString("ko-KR")} · 실패 ${counts.failed.toLocaleString("ko-KR")}`));
      return card;
    }
    const rows = result.children || progress.children || [result.run || progress.training || {}];
    const table = el("table"), head = table.createTHead().insertRow(), body = table.createTBody();
    const columns = [
      ["method", "방법"], ["run-id", "로컬 ID"], ["job-state", "상태"],
      ["pick-step", "선택 스텝"], ["pick-round", "선택 라운드"], ["rms", "VALID RMS (도)"],
      ["result-sha", "가중치 SHA-256"], ["result-id", "결과 자산 ID"], ["result-step", "최근 스텝 / 라운드"],
    ];
    if (job.spec?.params?.training?.evaluate_valid || job.kind === "evaluate_model") columns.push(["last-progress", "VALID 전체 평가"]);
    for (const [key, title] of columns) head.append(window.ClusterHelp.mark(el("th", title), key));
    const settings = job.spec?.params?.training || {};
    const titles = window.Stage9Training.trainingRowLabels(rows, settings, row => row.method?.toUpperCase() || settings.mode);
    for (const [index, row] of rows.entries()) {
      const tr = body.insertRow();
      for (const text of [titles[index],row.local_id || latest?.local_id,
        states[row.status || job.status],row.selected_step,row.selected_round,row.best_rms_deg ?? row.val_rms_deg,
        row.checkpoint_sha256,row.result_asset_id,row.round ?? row.pretrain_step ?? row.rounds]) tr.insertCell().textContent = text ?? "—";
      if (settings.evaluate_valid || job.kind === "evaluate_model") tr.insertCell().textContent = window.Stage9Training.evaluationText(row, result.node_id) || "—";
    }
    card.append(table);
    return card;
  }
  function supply(assets) {
    const card = section("supply", "공급 가능 상태");
    if (!assets.length) card.append(el("p","게시된 결과 자산이 없습니다."));
    for (const asset of assets) {
      const row = el("article"); row.className = "cluster-row";
      row.append(el("h3",kinds[asset.kind]),el("code",asset.asset_id),
        el("p",(asset.available ? "열람 가능" : reasons[asset.reason] || asset.reason) + " · 마지막 확인 " + when(asset.last_confirmed_at)));
      if (asset.last_error) row.append(el("p","최근 열람 실패 · " + (reasons[asset.last_error] || asset.last_error)));
      for (const r of asset.replicas || []) row.append(el("p",[r.label,r.display_no == null ? "" : r.display_no + "번",
        r.node_id,r.online ? "온라인" : "오프라인",r.serve ? "제공 권한 있음" : "제공 권한 없음",when(r.last_confirmed_at)].filter(Boolean).join(" · ")));
      card.append(row);
    }
    return card;
  }
  function graph(container, summary) {
    const p = summary.preview || {};
    container.append(el("p","자세 미리보기 · 원본 PC에서만 볼 수 있음"));
    for (const [key,label] of [["field_uT","자기장 크기 (µT)"],["radius_km","지구 중심 거리 (km)"],
      ["latitude_deg","지심 위도 (°)"],["longitude_deg","지심 경도 (°)"]]) {
      if (!p.t_s?.length || p[key]?.length !== p.t_s.length) continue;
      const canvas = el("canvas");
      canvas.setAttribute("role","img"); canvas.setAttribute("aria-label",label + " · 경과 시간 (초)");
      canvas.className = "cluster-result-chart";
      container.append(el("h3",label),canvas);
      drawTrace(canvas,p,key,{mode:"elapsed"});
    }
  }
  function curve(container, data) {
    const ns = "http://www.w3.org/2000/svg";
    for (const [rows, xKey, yKey, label] of [[data.pretrain,"step","validation","사전학습 VALID"],
      [data.training,"round","loss","라운드별 학습 손실"],[data.validation,"round","mean_rms_deg","라운드별 VALID RMS (도)"]]) {
      const points = (rows || []).map(r => [r[xKey],r[yKey]]).filter(pair => pair.every(Number.isFinite));
      if (!points.length) continue;
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (const [x,y] of points) { x0 = Math.min(x0,x); x1 = Math.max(x1,x); y0 = Math.min(y0,y); y1 = Math.max(y1,y); }
      const chart = document.createElementNS(ns,"svg"); chart.setAttribute("viewBox","0 0 500 150");
      chart.setAttribute("role","img"); chart.setAttribute("aria-label",label);
      const coords = points.map(([x,y]) => [18 + 464 * (x-x0)/(x1-x0 || 1),132 - 114 * (y-y0)/(y1-y0 || 1)]);
      const shape = document.createElementNS(ns,points.length === 1 ? "circle" : "polyline");
      if (points.length === 1) {
        shape.setAttribute("cx",coords[0][0]); shape.setAttribute("cy",coords[0][1]); shape.setAttribute("r","3");
      } else { shape.setAttribute("points",coords.map(p => p.join(",")).join(" ")); shape.setAttribute("fill","none"); }
      shape.setAttribute("stroke","currentColor"); shape.setAttribute("stroke-width","2");
      chart.append(shape);
      container.append(el("h3",label),chart,el("p",xKey + " " + x0 + "–" + x1 + " · " + y0.toPrecision(4) + "–" + y1.toPrecision(4)));
    }
    if (!container.childElementCount) container.append(el("p","기록된 곡선 표본이 없습니다."));
  }
  function content(job, assets, base, signal, outputs) {
    const card = section("body", "결과 본문");
    const current = new Set();
    const models = [];
    for (const asset of assets) {
      const path = base + "/" + (job.kind === "train_group" ? encodeURIComponent(asset.local_id) + "/" : "");
      const block = el("article"); block.className = "cluster-row";
      block.append(el("h3",[kinds[asset.kind],asset.local_id].filter(Boolean).join(" · ")));
      // Group children can share an asset ID. Keep each child’s opened body across supply refreshes.
      const key = [asset.local_id, asset.kind, asset.asset_id].join("/");
      current.add(key);
      const output = outputs.get(key) || el("div");
      outputs.set(key, output);
      for (const part of asset.parts || []) {
        if (!Object.hasOwn(parts,part)) continue;
        const download = ["download","model"].includes(part);
        const [key, caption] = parts[part];
        const control = window.ClusterHelp.mark(el(download && asset.available ? "a" : "button", caption), key);
        control.className = "button secondary";
        if (control.tagName === "A") {
          control.href = path + part;
          control.download = "";
        } else {
          control.type = "button"; control.disabled = !asset.available;
          control.onclick = async () => {
            control.disabled = true; output.textContent = "읽는 중…";
            try {
              const document = await fetchPart(path + part,signal);
              output.replaceChildren();
              if (part === "summary") graph(output,document);
              else if (part === "curve") curve(output,document);
              else output.append(el("pre",JSON.stringify(document,null,2)));
            } catch (e) { if (!signal.aborted) output.textContent = e.message; }
            finally { control.disabled = !asset.available; }
          };
        }
        block.append(control);
      }
      if (asset.kind === "training_result") {
        const alias = asset.local_id;
        const evaluation = assets.find(a => a.kind === "evaluation_result" && a.local_id === alias);
        const model = {asset:asset.asset_id, origin:job.kind === "evaluate_model" ?
          (job.spec?.params?.origin_node_id || job.target_node_id) : job.target_node_id,
          label:alias || asset.asset_id.slice(0, 12), state:evaluation ? "complete" : null,
          threads:job.spec?.params?.training?.threads};
        if (evaluation?.summary) block.append(el("p", window.Stage9Training.evaluationText({evaluation:{...evaluation.summary, state:"complete"}})));
        window.ModelEvaluation.actions(block, [model]);
        models.push(model);
      }
      block.append(output); card.append(block);
    }
    if (job.kind === "train_group") window.ModelEvaluation.actions(card, models, {bulk:true});
    for (const key of outputs.keys()) if (!current.has(key)) outputs.delete(key);
    return card;
  }
  async function open(root,id,signal) {
    const base = "/api/cluster/jobs/" + encodeURIComponent(id) + "/result";
    const back = el("a","작업 상세"); back.href = "#cluster/jobs/" + id;
    const warning = el("p"); warning.setAttribute("role","status");
    const summary = el("div"), availability = el("div"), body = el("div");
    root.replaceChildren(back,warning,summary,availability,body);
    const outputs = new Map();
    let signature, timer;
    signal.addEventListener("abort",() => clearTimeout(timer),{once:true});
    async function refresh() {
      try {
        const data = await fetchPart(base,signal);
        if (data.job.kind === "evaluate_model" || data.job.spec?.params?.training?.evaluate_valid ||
            data.assets.some(a => a.kind === "evaluation_result")) await window.ModelEvaluation.loadNodeNames();
        if (signal.aborted) return;
        window.ClusterHelp.refreshContents(summary, central(data.job,data.stale,data.saved_at));
        window.ClusterHelp.refreshContents(availability, supply(data.assets));
        const next = JSON.stringify(data.assets.map(a => [a.asset_id,a.local_id,a.available,a.parts]));
        if (next !== signature && !window.ClusterHelp.reading(body)) { body.replaceChildren(content(data.job,data.assets,base,signal,outputs)); signature = next; }
        warning.textContent = "";
      } catch (e) { if (!signal.aborted) warning.textContent = e.message; }
      if (!signal.aborted) timer = setTimeout(refresh,3500);
    }
    await refresh();
  }
  return {open};
})();
