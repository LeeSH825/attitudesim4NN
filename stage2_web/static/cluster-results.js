"use strict";

window.ClusterResults = (() => {
  const reasons = {provider_offline:"공급 노드 오프라인", no_replica:"확인된 사본 없음",
    provider_not_authorized:"공급 노드 권한 없음", provider_unreachable:"공급 노드 연결 실패",
    hash_mismatch:"파일 해시 불일치", result_unavailable:"결과 본문 열람 불가"};
  const states = {queued:"배정 대기",preparing:"준비 중",running:"실행 중",publishing:"결과 게시 중",
    succeeded:"완료",done:"완료",cancelled:"취소",failed:"실패",unknown:"미확정"};
  const parts = {settings:["settings", "생성 설정"], summary:["graph", "생성 그래프"], download:["zip", "생성 ZIP 다운로드"],
    model:["model", "모델 다운로드"], config:["config", "학습 설정"], curve:["curve", "학습 곡선"]};
  const kinds = {generation_result:"생성 결과",training_result:"선택 모델",test_evaluation_result:"TEST 결과",test_evaluation_arrays:"TEST 그래프 자료",evaluation_result:"평가 결과",training_curve:"학습 곡선",collection:"데이터셋 묶음",original_copy:"원본 사본"};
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
  function locationInfo(card, job) {
    if (!["generate","generate_batch"].includes(job.kind) && !(job.kind === "collection" && job.spec?.params?.action === "create")) return;
    const copy = job.home_copy || {};
    const target = job.target_node_id || job.attempts?.at(-1)?.node_id;
    const caption = name => "생성 자료 위치: " + name + "에 보관" + (copy.requested ? ", 끝나면 이 PC로 가져옴" : "");
    const location = el("p",caption(target || "대상 노드"));
    card.append(location);
    if (target) window.ModelEvaluation.nodeName(target).then(name => { location.textContent = caption(name); });
    const result = job.result || job.attempts?.at(-1)?.result;
    const reasons = {missing_input:"원본 실행 파일 누락", unsupported_original:"실행 폴더가 없는 원본",
      limit_exceeded:"전송 크기 한도 초과",source_mismatch:"원본 해시 불일치", inventory_pending:"공유 확인 대기"};
    if (result?.original_copy_reason) card.append(el("p","원본 사본 · " + (reasons[result.original_copy_reason] || result.original_copy_reason)));
    if (job.status !== "succeeded" || !result?.assets?.original_copy) {
      if (copy.requested && copy.state === "failed") card.append(el("p","이 PC로 가져오기 실패 · " + copy.detail));
      return;
    }
    const panel = el("div");
    card.append(panel);
    function draw(status) {
      panel.replaceChildren();
      const progress = `${(status.received_bytes || 0).toLocaleString("ko-KR")} / ${(status.total_bytes || 0).toLocaleString("ko-KR")} 바이트`;
      if (status.state === "complete") { panel.append(el("p","이 PC로 가져오기 완료 · " + progress)); return; }
      if (["pending","transferring"].includes(status.state)) {
        panel.append(el("p",(status.state === "pending" ? "가져오기 대기 중" : "이 PC로 가져오는 중") + " · " + progress));
        return;
      }
      const failed = status.state === "failed";
      if (failed) panel.append(el("p","이 PC로 가져오기 실패 · " + (status.detail || "") + " · " + progress));
      const start = el("button",failed ? "다시 시도" : "이 PC로 가져오기");
      start.type = "button"; start.className = "button secondary";
      window.ClusterHelp.mark(start, "home-copy");
      start.onclick = async () => {
        start.disabled = true;
        try {
          const {csrf} = await fetchPart("/api/cluster/session");
          const res = await fetch("/api/cluster/jobs/" + encodeURIComponent(job.job_id) + "/home-copy", {method:"POST",
            headers:{"Content-Type":"application/json","X-Orbit-CSRF":csrf},body:"{}",credentials:"same-origin",redirect:"error"});
          const data = await res.json();
          if (!res.ok) throw new Error(data.error || "가져오기를 시작할 수 없습니다.");
          draw(data);
        } catch (error) { panel.append(el("p",error.message)); start.disabled = false; }
      };
      panel.append(start);
    }
    draw(copy);
  }
  function central(job, stale, saved, self, assets) {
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
    locationInfo(card,job);
    if (job.kind === "generate" || job.kind === "collection") return card;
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
      ["pick-step", "선택 스텝"], ["pick-round", "선택 라운드"],
      ["result-sha", "가중치 SHA-256"], ["result-id", "결과 자산 ID"], ["result-step", "최근 스텝 / 라운드"],
    ];
    const showTest = rows.some(row => row.test || row.test_total != null || (row.result_asset_id && job.spec?.inputs?.test_windows));
    const localTest = showTest && window.ModelEvaluation.tableTests(latest?.node_id, self, latest?.local_id, assets);
    if (showTest) columns.push(["last-progress", "TEST 평가"]);
    for (const [key, title] of columns) head.append(window.ClusterHelp.mark(el("th", title), key));
    const settings = job.spec?.params?.training || {};
    const titles = window.Stage9Training.trainingRowLabels(rows, settings, row => row.method?.toUpperCase() || settings.mode);
    for (const [index, row] of rows.entries()) {
      const tr = body.insertRow();
      for (const text of [titles[index],row.local_id || latest?.local_id,
        states[row.status || job.status],row.selected_step,row.selected_round,
        row.checkpoint_sha256,row.result_asset_id,row.round ?? row.pretrain_step ?? row.rounds]) tr.insertCell().textContent = text ?? "—";
      if (showTest) window.ModelEvaluation.testStatus(tr.insertCell(), row, localTest);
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
  function content(job, assets, base, signal, outputs, self) {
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
              else if (part === "curve") window.TrainingCurves.show(output, document);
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
        if (job.kind.startsWith("train_") && self && model.origin === self && alias) model.run = "web_stage9/" + alias;
        window.ModelEvaluation.actions(block, [model]);
        models.push(model);
      }
      block.append(output); card.append(block);
    }
    if (job.kind === "train_group") window.ModelEvaluation.actions(card, models, {bulk:true});
    for (const key of outputs.keys()) if (!current.has(key)) outputs.delete(key);
    return card;
  }
  async function open(root,id,signal,self) {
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
        if (signal.aborted) return;
        window.ClusterHelp.refreshContents(summary, central(data.job,data.stale,data.saved_at,self,data.assets));
        window.ClusterHelp.refreshContents(availability, supply(data.assets));
        const next = JSON.stringify(data.assets.map(a => [a.asset_id,a.local_id,a.available,a.parts]));
        if (next !== signature && !window.ClusterHelp.reading(body)) { body.replaceChildren(content(data.job,data.assets,base,signal,outputs,self)); signature = next; }
        warning.textContent = "";
      } catch (e) { if (!signal.aborted) warning.textContent = e.message; }
      if (!signal.aborted) timer = setTimeout(refresh,3500);
    }
    await refresh();
  }
  return {open,locationInfo};
})();
