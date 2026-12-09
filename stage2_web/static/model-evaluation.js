"use strict";

window.ModelEvaluation = (() => {
  function element(tag, text) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    return node;
  }
  function button(text, click) {
    const control = element("button", text);
    control.type = "button";
    control.className = "button secondary";
    control.onclick = click;
    return control;
  }
  async function network(path, body, csrf) {
    const options = {credentials:"same-origin", cache:"no-store", redirect:"error"};
    if (body) Object.assign(options, {method:"POST", body:JSON.stringify(body),
      headers:{"Content-Type":"application/json", "X-Orbit-CSRF":csrf}});
    const response = await fetch("/api/cluster/" + path, options);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "노드 정보를 확인할 수 없습니다.");
    return data;
  }
  let nodeNames = new Map(), lookup, refreshAfter = 0;
  async function loadNodeNames() {
    if (Date.now() < refreshAfter) return;
    if (!lookup) lookup = (async () => {
      try {
        const status = await window.ClusterNodes?.initialStatus;
        const rows = status?.enabled ? (await network("nodes")).nodes : [];
        nodeNames = new Map(rows.map(n => [n.node_id, n.label]));
      } catch { nodeNames.clear(); }
      finally { refreshAfter = Date.now() + 30000; lookup = null; }
    })();
    await lookup;
  }
  const nodeName = id => nodeNames.get(id) || id || "이 PC";
  function forJob(job, label) {
    if (job.status !== "done" || !job.run_id || job.kind === "evaluate_model") return null;
    const request = job.request || {};
    return {label:label || job.name, run:job.run_id, threads:job.request?.threads, state:job.evaluation?.state,
      settings:{...request, ...job.result}, source:job.source, gracefo:job.gracefo};
  }
  const pending = model => ["queued","running"].includes(model.state);
  function actions(container, models, {bulk = false, refresh} = {}) {
    const choices = models.filter(model => model && !pending(model) && (!bulk || model.state !== "complete"));
    if (!choices.length) return;
    const repeat = !bulk && choices[0].state === "complete";
    container.append(button(bulk ? "평가 안 된 모델 모두 평가" : repeat ? "VALID 전체 다시 평가" : "VALID 전체 평가",
      () => open(choices, repeat, bulk, refresh)));
  }
  async function open(models, repeat, bulk, refresh) {
    const dialog = element("dialog");
    dialog.className = "cluster-confirm cluster-card";
    dialog.setAttribute("aria-label", "저장된 모델 평가");
    const assignments = element("div"), preview = element("div"), threads = element("input");
    const threadLabel = element("label", "CPU 스레드");
    threads.type = "number"; threads.min = "1"; threads.step = "1"; threads.disabled = true; threads.required = true;
    threadLabel.className = "field"; threadLabel.append(threads);
    const notice = element("p", "실행 위치를 확인하고 있습니다.");
    notice.setAttribute("role", "status");
    const send = button("평가 제출", submit), cancel = button("닫기", () => dialog.close());
    send.disabled = true;
    dialog.append(element("h2", "저장된 모델 평가"), threadLabel, assignments, preview, notice, send, cancel);
    document.body.append(dialog);
    const leave = () => dialog.close();
    window.addEventListener("hashchange", leave, {once:true});
    dialog.onclose = () => { window.removeEventListener("hashchange", leave); dialog.remove(); };
    dialog.oncancel = e => { if (cancel.disabled) e.preventDefault(); };
    dialog.showModal();
    let self, nodes = [], catalog = new Map(), csrf, busy = false;
    const entries = [];
    try {
      const status = await window.ClusterNodes?.initialStatus;
      if (status?.enabled) {
        const current = await network("status");
        if (current.network && current.session && current.evaluation_version === 1) {
          self = current.node_id;
          const [nodeList, assets, session] = await Promise.all([
            network("nodes"), window.ClusterPlacement.catalog(), network("session")]);
          nodes = nodeList.nodes; catalog = assets; csrf = session.csrf;
        }
      }
      if (!dialog.isConnected) return;
      let complete = 0;
      const sourceInfo = new Map();
      for (const model of models) {
        const modelAsset = model.asset || [...catalog.values()].find(a => a.kind === "training_result" &&
          a.aliases.some(b => b.origin_node_id === self && (b.local_id === model.run || "web_stage9/" + b.local_id === model.run)))?.asset_id;
        const alreadyDone = model.state === "complete" || (modelAsset && [...catalog.values()].some(a =>
          a.kind === "evaluation_result" && a.dependencies?.training_result === modelAsset));
        if (alreadyDone && (bulk || !repeat)) { complete++; continue; }
        const saved = model.settings || model.summary?.options || {};
        assignments.append(element("p", window.Stage9Training.scaleLabel(saved,
          saved.mode !== "raw" && saved.gyro_nn !== "affine", saved.mode !== "sensor")));
        let info = model.gracefo;
        if (!info && model.source?.id && model.source?.kind && model.source.gyro_nominal_hz !== undefined) {
          const query = new URLSearchParams({kind:model.source.kind, id:model.source.id, include_pretrained:"false"});
          if (!sourceInfo.has(query.toString())) {
            try {
              const source = await api("/api/stage9/source?" + query);
              sourceInfo.set(query.toString(), source.fingerprint === model.source.fingerprint && source.gracefo);
            } catch { sourceInfo.set(query.toString(), null); }
          }
          info = sourceInfo.get(query.toString());
        }
        if (info) {
          const panel = element("div");
          panel.innerHTML = GracefoData.markup(info);
          assignments.append(panel);
        }
        const label = element("label", model.label), target = element("select");
        label.className = "field"; label.append(target); assignments.append(label);
        if (model.run) target.append(new Option("이 PC", ""));
        if (modelAsset) {
          for (const node of nodes.filter(n => !model.run || n.node_id !== self)) {
            const reason = window.ClusterPlacement.waitReason(node, "evaluate_model", true);
            const blocked = ["target_no_evaluation","target_incompatible","target_draining","target_not_permitted","target_session_conflict"].includes(reason);
            const why = {target_draining:"신규 접수 중지", target_not_permitted:"실행 권한 없음", target_session_conflict:"세션 충돌",
              target_no_evaluation:"이 노드는 학습 뒤 평가를 지원하지 않습니다", target_incompatible:"이 노드는 모델 평가를 지원하지 않습니다"};
            const name = node.node_id === self ? "이 PC" : node.label || node.node_id;
            const option = new Option([name, why[reason]].filter(Boolean).join(" · "), node.node_id);
            option.disabled = blocked; target.append(option);
          }
        }
        if (!model.run) {
          const aliases = catalog.get(modelAsset)?.aliases || [];
          const origin = aliases.find(a => a.kind === "training" && a.origin_node_id === model.origin) ||
            aliases.find(a => a.kind === "training");
          target.value = origin?.origin_node_id || model.origin || "";
        } else target.value = "";
        entries.push({model, modelAsset, target, id:crypto.randomUUID().replaceAll("-","")});
        target.onchange = update;
      }
      const common = entries[0]?.model.threads;
      threads.value = Number.isSafeInteger(common) && common > 0 && entries.every(e => e.model.threads === common)
        ? String(common) : "1";
      threads.disabled = false;
      notice.textContent = complete ? `평가 완료 · 모델 ${complete}개` : "";
      if (!entries.length && !bulk && complete && !repeat) {
        notice.append(" ", button("VALID 전체 다시 평가", () => { dialog.close(); open(models, true, false, refresh); }));
      }
      if (entries.some(e => !e.target.options.length)) notice.textContent = "모델 평가를 지원하는 노드에서 로그인하세요.";
      threads.oninput = update;
      update();
    } catch (error) { notice.textContent = error.message; }
    function update() {
      preview.replaceChildren();
      const groups = new Map();
      for (const {model, target} of entries) {
        const opt = target.selectedOptions[0];
        if (!opt) continue;
        if (!groups.has(opt.value)) groups.set(opt.value, {name:opt.text, labels:[]});
        groups.get(opt.value).labels.push(model.label);
      }
      if (groups.size) preview.append(element("h3", "노드별 예상 실행 순서"));
      for (const {name, labels} of groups.values()) {
        preview.append(element("p", name + " · " + labels.length + "개"));
        const list = element("ol");
        for (const label of labels) list.append(element("li", label));
        preview.append(list);
      }
      send.disabled = busy || !entries.some(e => !e.accepted) || !threads.checkValidity() ||
        entries.some(e => !e.target.selectedOptions.length || e.target.selectedOptions[0].disabled);
    }
    async function submit() {
      busy = true; send.disabled = cancel.disabled = threads.disabled = true;
      for (const e of entries) e.target.disabled = true;
      try {
        for (const e of entries) {
          if (e.accepted) continue;
          const settings = {threads:threads.valueAsNumber, ...(repeat ? {force:true} : {})};
          if (!e.target.value && e.model.run) {
            e.accepted = await api("/api/stage9/evaluations", {method:"POST", headers:{"Content-Type":"application/json"},
              body:JSON.stringify({run_id:e.model.run, ...settings})});
          } else {
            e.accepted = await network("jobs", {kind:"evaluate_model", target_node_id:e.target.value, request_id:e.id,
              params:{model_asset_id:e.modelAsset, ...settings}}, csrf);
          }
        }
        notice.replaceChildren(element("span", "평가 요청 확인 · 모델 " + entries.length + "개"));
        for (const e of entries) if (e.accepted.job_id) {
          const link = element("a", e.model.label + " · 작업 열기");
          link.href = "#cluster/jobs/" + e.accepted.job_id; notice.append(" ", link);
        }
        if (refresh) await refresh();
      } catch (error) { notice.textContent = error.message; }
      finally {
        busy = false; cancel.disabled = false;
        const started = entries.some(e => e.accepted);
        threads.disabled = started;
        for (const e of entries) e.target.disabled = Boolean(e.accepted);
        update();
      }
    }
  }
  return {forJob, actions, loadNodeNames, nodeName};
})();
