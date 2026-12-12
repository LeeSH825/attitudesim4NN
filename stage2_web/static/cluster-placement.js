"use strict";

window.ClusterPlacement = (() => {
  const mounted = new WeakMap();
  const local = "";
  const reasons = {target_no_test_evaluation:"TEST 평가 미지원", target_no_evaluation:"이 노드는 학습 뒤 평가를 지원하지 않습니다", target_offline:"오프라인", target_incompatible:"버전 또는 작업 종류 비호환",
    target_draining:"신규 접수 중지", target_busy:"작업 슬롯 사용 중", target_resources:"계산 자원 부족",
    target_not_permitted:"실행 권한 없음", target_session_conflict:"세션 충돌"};
  const blocked = new Set(["target_no_test_evaluation","target_no_evaluation","target_not_permitted","target_incompatible","target_draining","target_session_conflict","target_training_unavailable"]);
  const waiting = reason => reason && !blocked.has(reason) ? "지금은 대기합니다: " + (reasons[reason] || reason) : "";
  function reasonText(reason, node) {
    if (reason === "target_training_unavailable") {
      return ["학습 불가", window.Stage9Training.errorText(node.capabilities?.training?.reason)].filter(Boolean).join(" · ");
    }
    return waiting(reason) || reasons[reason];
  }
  const budgets = {rounds:"라운드", pretrain_updates:"사전학습 갱신", passes:"TRAIN 반복", batch:"배치",
    threads:"CPU 스레드", cache_mib:"캐시(MiB)", warmup:"warmup", validate_every:"검증 간격"};
  function element(tag, text) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    return node;
  }
  function action(key, label, callback) {
    const button = element("button", label);
    window.ClusterHelp.mark(button, key);
    button.type = "button";
    button.className = "button secondary";
    button.onclick = callback;
    return button;
  }
  async function api(path, options) {
    const response = await fetch("/api/cluster/" + path, {credentials:"same-origin", cache:"no-store", redirect:"error", ...options});
    const data = await response.json();
    if (!response.ok) throw Object.assign(new Error(data.error || "분산 작업 정보를 확인하지 못했습니다."), {reason:data.reason});
    return data;
  }
  async function catalog() {
    const assets = new Map();
    const query = new URLSearchParams({limit:"100"});
    let cursor;
    do {
      if (cursor) query.set("cursor", cursor);
      const page = await api("catalog?" + query);
      for (const asset of page.assets) assets.set(asset.asset_id, asset);
      cursor = page.next_cursor;
    } while (cursor);
    return assets;
  }
  function estimatedBytes(assets, roots, target, verified = new Set()) {
    const seen = new Set();
    function visit(id) {
      if (seen.has(id)) return 0;
      seen.add(id);
      const asset = assets.get(id);
      if (!asset) throw new Error("의존 자산의 크기를 확인할 수 없습니다.");
      const has = verified.has(id) || asset.replicas.some(r => r.node_id === target && r.availability === "confirmed");
      return Object.values(asset.dependencies || {}).reduce((sum, key) => sum + visit(key), has ? 0 : asset.bytes);
    }
    return roots.reduce((sum, id) => sum + visit(id), 0);
  }
  function waitReason(node, kind, evaluate = false) {
    if (!node?.permissions?.includes("execute")) return "target_not_permitted";
    if (kind === "collection" && !node.permissions.includes("serve")) return "target_not_permitted";
    // A node that cannot load PyTorch also drops its evaluation kinds; name the real cause.
    const unavailable = node.train_wait_reason === "target_training_unavailable";
    if (kind.startsWith("train_") && !unavailable && !node.capabilities?.job_kinds?.includes("evaluate_test")) return "target_no_test_evaluation";
    if (evaluate && !unavailable && !node.capabilities?.job_kinds?.includes("evaluate_valid")) return "target_no_evaluation";
    if (node.draining) return "target_draining";
    const caps = node.capabilities;
    if (node.duplicate_session) return "target_session_conflict";
    // A newly approved offline node has not advertised a protocol or job kinds yet.
    if (node.state !== "online" && caps?.protocol_version == null) return "target_offline";
    if ((kind.startsWith("train_") || kind === "evaluate_model") && unavailable) return node.train_wait_reason;
    if (node.compatible === false || (caps && (caps.protocol_version !== 1 || !caps.job_kinds?.includes(kind)))) return "target_incompatible";
    if (node.state !== "online") return "target_offline";
    if (!caps) return "target_incompatible";
    if (kind === "collection") return null;
    const generation = kind === "generate" || kind === "generate_batch";
    const slots = caps.slots[generation ? "generate" : "train"];
    const wait = generation ? node.generate_wait_reason : node.train_wait_reason;
    if (wait && wait !== "waiting_claim") return wait;
    return slots.used >= slots.total ? "target_busy" : null;
  }
  const nodeLabel = n => n ? n.label + " · " + n.display_no + "번" : "미등록";
  function remoteSources(data, localSources) {
    const choices = [];
    for (const asset of data.assets.values()) {
      if (!asset.usable_for_training || !["dataset","collection"].includes(asset.kind)) continue;
      const alias = asset.aliases.find(a => a.usable_for_training && a.summary?.profiles && a.origin_node_id !== data.self);
      if (!alias) continue;
      choices.push({...alias.summary, kind:asset.kind, id:"asset:" + asset.asset_id, asset_id:asset.asset_id,
        alias, pretrained:[], label:[alias.display_name, nodeLabel(data.nodes.get(alias.origin_node_id)),
          asset.asset_id.slice(0,12), asset.bytes.toLocaleString("ko-KR") + " 바이트"].join(" · ")});
    }
    return localSources.concat(choices);
  }
  function mount(submit, kind) {
    const prior = mounted.get(submit);
    prior?.panel?.remove();
    prior?.dialog?.remove();
    if (prior?.loginHidden) submit.hidden = false;
    const data = {submit, kind, nodes:new Map(), assets:new Map(), target:null, panel:null, loginHidden:false};
    mounted.set(submit, data);
    data.ready = initialize(data).catch(() => {});
    return data;
  }
  async function initialize(data) {
    const {submit, kind} = data;
    const status = await window.ClusterNodes.initialStatus;
    if (!status?.enabled || !submit.isConnected || mounted.get(submit) !== data) return;
    const current = await api("status");
    if (!current.network || !current.enabled || !submit.isConnected || mounted.get(submit) !== data) return;
    data.self = current.node_id;
    data.session = current.session;
    const panel = element("div"), label = element("label"), select = element("select");
    data.panel = panel;
    data.target = select;
    panel.className = "cluster-placement";
    label.className = "field";
    label.append(element("span","실행 위치"),select);
    window.ClusterHelp.mark(select, "placement");
    select.name = "cluster_target";
    select.append(new Option("이 PC",local,true,true));
    panel.append(label);
    submit.before(panel);
    if (!current.session) {
      select.append(new Option("원격 노드 선택", "login"));
      const hint = element("p"), login = element("a","노드 네트워크에서 로그인하세요");
      login.href = "#cluster";
      hint.append(login); panel.append(hint); hint.hidden = true;
      select.onchange = () => {
        data.loginHidden = select.value !== local;
        submit.hidden = data.loginHidden;
        hint.hidden = !data.loginHidden;
      };
      return;
    }
    try {
      const [{nodes}, assets] = await Promise.all([api("nodes"), catalog()]);
      data.nodes = new Map(nodes.map(n => [n.node_id,n]));
      data.assets = assets;
      const evaluate = submit.form?.elements.namedItem("evaluate_valid");
      const targets = nodes.filter(n => n.node_id === data.self || n.permissions.includes("execute")).map(node => {
        if (node.node_id === data.self) return [node, select.firstElementChild];
        const option = new Option("", node.node_id);
        select.append(option);
        return [node, option];
      });
      function updateTargets() {
        for (const [node, option] of targets) {
          const reason = waitReason(node, kind, evaluate?.checked);
          const unavailable = reason === "target_training_unavailable";
          if (node.node_id === data.self) {
            option.text = ["이 PC", unavailable ? reasonText(reason, node) : waiting(reason)].filter(Boolean).join(" · ");
            option.disabled = unavailable;
            continue;
          }
          option.text = [nodeLabel(node), node.state === "online" ? "온라인" : "오프라인",
            unavailable ? "" : node.capabilities?.protocol_version == null ? "호환 미확인" :
              node.compatible === false || ["target_no_test_evaluation","target_no_evaluation"].includes(reason) || !node.capabilities.job_kinds?.includes(kind) ? "비호환" : "호환",
            node.draining ? "drain 켬" : "drain 끔", reasonText(reason, node)].filter(Boolean).join(" · ");
          option.disabled = blocked.has(reason);
        }
      }
      updateTargets();
      evaluate?.addEventListener("change", updateTargets);
    } catch (e) { panel.append(element("p",e.message)); }
  }
  async function sources(data, localSources) {
    await data.ready;
    return remoteSources(data, localSources);
  }
  function findAlias(data, kind, id) {
    for (const asset of data.assets.values()) {
      if (asset.kind !== kind) continue;
      const alias = asset.aliases.find(a => a.origin_node_id === data.self && a.local_id === id);
      if (alias) return {asset, alias};
    }
    throw new Error("원격 실행에 쓸 입력을 공유 목록에 게시한 뒤 다시 선택하세요.");
  }
  function testWindowsRef(data, ref) {
    for (const asset of data.assets.values()) {
      if (asset.kind !== "test_windows") continue;
      const alias = asset.aliases.find(a => a.origin_node_id === ref.alias.origin_node_id &&
        a.local_id === ref.alias.local_id && a.summary?.source_asset_id === ref.asset.asset_id);
      if (alias) return {asset, alias};
    }
    throw new Error("TEST 창 공유가 아직 준비되지 않았습니다. 잠시 후 다시 시도하세요.");
  }
  async function prepare(data, request, info, target) {
    const {kind} = data;
    const refs = [];
    let params;
    if (kind === "generate" || kind === "generate_batch") {
      // A batch is sent as its request; the target builds every scenario again.
      const scenario = kind === "generate" ? request : request.base_config;
      params = kind === "generate" ? {document:request, name:request.name || ""} : {request, name:request.name || ""};
      if (scenario.orbit_source === "external") {
        const item = await api("placement/trajectory/" + encodeURIComponent(scenario.upload_id));
        const asset = data.assets.get(item.asset_id) || {...item, dependencies:{}, replicas:[{node_id:data.self,availability:"confirmed"}]};
        data.assets.set(asset.asset_id, asset);
        refs.push({asset, alias:asset.aliases?.[0] || {display_name:"업로드 궤적",origin_node_id:data.self}});
      }
    } else {
      const {source_kind, source_id, pretrained_sha256, ...settings} = request;
      const ref = info?.asset_id ? {asset:data.assets.get(info.asset_id), alias:info.alias} : findAlias(data, source_kind, source_id);
      if (!ref.asset) throw new Error("공유 목록에서 입력 버전을 다시 확인하세요.");
      refs.push(ref, testWindowsRef(data, ref));
      params = {...settings, source:{kind:source_kind, asset_id:ref.asset.asset_id}};
      if (settings.pretrained) {
        let model;
        for (const asset of data.assets.values()) {
          const alias = asset.kind === "training_result" && asset.aliases.find(a => a.summary?.sha256 === pretrained_sha256);
          if (alias) { model = {asset,alias}; break; }
        }
        if (!model) throw new Error("선택한 센서 가중치를 공유 목록에 게시하세요.");
        refs.push(model);
        params.pretrained = {asset_id:model.asset.asset_id, sha256:pretrained_sha256};
      }
    }
    const verified = new Set();
    if (refs.length && target === data.self) {
      const cache = await api("cache");
      for (const item of cache.items) if (item.state === "verified") verified.add(item.asset_id);
    }
    return {body:{kind, target_node_id:target, params}, refs, bytes:estimatedBytes(data.assets, refs.map(r => r.asset.asset_id), target, verified)};
  }
  const modeLabel = {joint:"연계 학습", frozen:"센서 고정", raw:"원시 센서", sensor:"센서 사전학습"};
  function trainingOptions(dialog, params, groups) {
    const training = window.Stage9Training;
    if (!groups) {
      dialog.append(element("p", modeLabel[params.mode] + " · " + params.profile),
        element("p", "학습 옵션 · " + training.optionLabel(params, true, params.mode !== "raw")));
      return;
    }
    dialog.append(element("h3", `제출할 학습 묶음 ${groups.length}개`));
    const list = element("ol");
    for (const group of groups) {
      const settings = group.payload;
      const counts = group.method_counts || training.filterCounts(settings.methods, settings.filter_variants);
      const detail = Object.entries(counts).map(([method, count]) => method.toUpperCase() + " " + count).join(" + ");
      const row = element("li", group.name + ` · 필터 학습 ${group.filter_count}개` + (detail ? " · " + detail : ""));
      const sensors = settings.methods.some(method => method !== "c3");
      row.append(element("p", training.optionLabel(settings, true, sensors)));
      const jobs = element("ol");
      const labels = training.trainingRowLabels(group.jobs, settings, job =>
        job.method.toUpperCase() + (job.dependency_only ? " · 공유 센서 사전학습" : ""));
      for (const label of labels) jobs.append(element("li", label));
      row.append(jobs);
      list.append(row);
    }
    dialog.append(list);
  }
  function confirmLocal(request, groups) {
    const dialog = element("dialog");
    dialog.className = "cluster-confirm cluster-card";
    dialog.setAttribute("aria-label", "학습 요청 확인");
    dialog.append(element("h2", "학습 요청 확인"));
    trainingOptions(dialog, request, groups);
    const cancel = element("button", "취소"), send = element("button", "학습 시작");
    cancel.type = send.type = "button";
    cancel.className = "button secondary";
    send.className = "button primary";
    cancel.onclick = () => dialog.close();
    send.onclick = () => dialog.close("submit");
    dialog.append(cancel, send);
    document.body.append(dialog);
    return new Promise(resolve => {
      const leave = () => dialog.close();
      window.addEventListener("hashchange", leave, {once:true});
      dialog.onclose = () => {
        window.removeEventListener("hashchange", leave);
        dialog.remove();
        resolve(dialog.returnValue === "submit");
      };
      dialog.showModal();
    });
  }
  function confirmation(data, plans, reason, onClose) {
    const plan = plans[0];
    const dialog = element("dialog");
    data.dialog?.remove(); data.dialog = dialog;
    const {params, target_node_id:target} = plan.body;
    dialog.className = "cluster-confirm cluster-card";
    dialog.setAttribute("aria-label", "분산 작업 제출 확인");
    const info = (key, tag, value) => window.ClusterHelp.mark(element(tag, value), key);
    const targetLine = info("confirm-target", "p","대상 노드 · " + nodeLabel(data.nodes.get(target)) + " · " + target.slice(0,8));
    targetLine.title = target;
    dialog.append(element("h2","분산 작업 제출 확인"),targetLine);
    const storesData = ["generate","generate_batch","collection"].includes(data.kind);
    if (storesData) {
      const check = element("input"), label = element("label"), locationLine = element("p");
      check.type = "checkbox";
      check.name = "home_copy";
      window.ClusterHelp.mark(check, "confirm-home-copy");
      const update = () => {
        plan.body.home_copy = check.checked;
        locationLine.textContent = "생성 자료 위치: " + data.nodes.get(target).label + "에 보관"
          + (check.checked ? ", 끝나면 이 PC로 가져옴" : "");
      };
      update();
      check.onchange = update;
      label.append(check, " 이 PC로 가져오기");
      dialog.append(locationLine, label);
    }
    if (waiting(reason)) dialog.append(element("p",waiting(reason)));
    dialog.append(info("confirm-input","h3","입력 버전"));
    if (data.kind === "collection") dialog.append(element("p", `원본 실행 ${params.members.length}개 · ${params.name}`));
    else if (!plan.refs.length) dialog.append(element("p","외부 입력 없음"));
    for (const {asset,alias} of plan.refs) {
      const id = element("code",asset.asset_id.slice(0,16));
      id.title = asset.asset_id;
      const line = element("p",alias.display_name + " · " + nodeLabel(data.nodes.get(alias.origin_node_id)) + " · ");
      line.dataset.originNodeId = alias.origin_node_id;
      line.append(id,action("copy-id", "전체 ID 복사",() => navigator.clipboard.writeText(asset.asset_id)));
      dialog.append(line);
      const summary = alias.summary || {};
      for (const key of ["manifest_sha256", "split_sha256"]) {
        if (summary[key]) dialog.append(element("p",key + " · " + summary[key].slice(0,12)));
      }
    }
    dialog.append(info("estimate","p","다운로드 예상 크기 · " + plan.bytes.toLocaleString("ko-KR") + " 바이트"));
    if (data.kind === "generate") {
      dialog.append(info("confirm-generate","p","생성 설정 · " + params.document.orbit_source + " · " + params.document.duration_s + "초"));
    } else if (data.kind === "generate_batch") {
      const r = params.request, runs = r.count * r.replicas;
      dialog.append(info("confirm-generate","p",`생성 설정 · ${r.base_config.orbit_source} · ${r.duration_s}초 · `
        + `실행 ${runs.toLocaleString("ko-KR")}개 (시나리오 ${r.count.toLocaleString("ko-KR")}개 × 반복 ${r.replicas}회)`));
    } else if (data.kind !== "collection") {
      const methods = params.methods?.map(m => m.toUpperCase());
      if (methods && !methods.includes("C2") && methods.some(m => !["C2","C3"].includes(m))) methods.push("의존 C2");
      dialog.append(info("confirm-method","p","선택 기법 · " + (methods?.join(", ") || (modeLabel[params.mode] + " · FiLM " + (params.features ? "켬" : "끔"))) + " · " + params.profile),
        info("confirm-budget","p","학습 예산 · " + Object.keys(budgets).filter(k => k in params).map(k => budgets[k] + " " + (params[k] ?? "자동")).join(" · ")));
      dialog.append(element("p","선정된 모델의 TEST 평가는 학습 노드에서 실행합니다."));
      const options = info("confirm-options", "section");
      trainingOptions(options, params, params.methods ? plans.map(plan => plan.preview) : null);
      dialog.append(options);
    }
    const feedback = element("p");
    feedback.setAttribute("role","alert");
    const cancel = action("confirm-cancel", "취소",() => dialog.close());
    const accepted = [];
    const send = action("confirm-submit", "제출",async () => {
      send.disabled = cancel.disabled = true;
      try {
        const {csrf} = await api("session");
        while (accepted.length < plans.length) {
          const {body} = plans[accepted.length];
          body.request_id ||= crypto.randomUUID().replaceAll("-","");
          const job = await api("jobs",{method:"POST",headers:{"Content-Type":"application/json","X-Orbit-CSRF":csrf},body:JSON.stringify(body)});
          accepted.push(job.job_id);
          if (plans.length > 1) feedback.textContent = `${plans.length}개 중 ${accepted.length}개 접수`;
        }
        dialog.close();
        if (!onClose) location.hash = "#cluster/jobs/" + accepted[0];
      } catch (error) {
        const pending = plans[accepted.length].body;
        feedback.textContent = plans.length === 1 ? error.message :
          `${plans.length}개 중 ${accepted.length}개 접수 · ${pending.params.name} · ${error.message}`;
        if (error.reason === "submission_unconfirmed" || error.reason === "operator_session_required") {
          const link = element("a",error.reason === "submission_unconfirmed" ? "기존 요청 확인 · " + pending.request_id : "노드 네트워크에서 로그인하세요");
          link.href = error.reason === "submission_unconfirmed" ? "#cluster/jobs" : "#cluster";
          feedback.append(" ", link);
          link.onclick = () => dialog.close();
        }
      } finally {send.disabled = cancel.disabled = false;}
    });
    dialog.oncancel = event => { if (send.disabled) event.preventDefault(); };
    send.className = "button";
    dialog.append(feedback,cancel,send);
    const leave = () => { if (dialog.open) dialog.close(); };
    window.addEventListener("hashchange",leave,{once:true});
    dialog.onclose = () => { window.removeEventListener("hashchange",leave); dialog.remove(); onClose?.(accepted[0]); };
    document.body.append(dialog);
    dialog.showModal();
  }
  function intercept(submit, request, info, groups) {
    const data = mounted.get(submit);
    if (!data?.target) return null;
    if (!data.target.value && !info?.asset_id) {
      const node = data.nodes.get(data.self);
      const reason = waitReason(node, data.kind);
      if (reason === "target_training_unavailable") return Promise.reject(new Error(reasonText(reason, node)));
      return null;
    }
    if (data.preparing) return data.preparing;
    const route = location.hash;
    data.preparing = (async () => {
      if (!data.session) throw new Error("노드 네트워크에서 로그인하세요.");
      const target = data.target.value || data.self;
      const [{nodes}, assets] = await Promise.all([api("nodes"), catalog(),
        data.kind.startsWith("train_") && window.Stage9Training?.loadOptionDefaults?.()]);
      data.assets = assets;
      data.nodes = new Map(nodes.map(n => [n.node_id,n]));
      const node = data.nodes.get(target);
      const reason = waitReason(node, data.kind, request.evaluate_valid);
      if (blocked.has(reason)) throw new Error(reasonText(reason, node));
      const plan = await prepare(data, request, info, target);
      const plans = groups ? groups.map(group => {
        const {source_kind, source_id, request_id, ...settings} = group.payload;
        return {...plan, preview:group, body:{...plan.body, params:{...settings, source:plan.body.params.source}, request_id:group.request_id}};
      }) : [plan];
      if (mounted.get(submit) === data && submit.isConnected && location.hash === route) confirmation(data, plans, reason);
    })().finally(() => { data.preparing = null; });
    return data.preparing;
  }
  async function collectionNodes() {
    if (!(await window.ClusterNodes?.initialStatus)?.enabled) return [];
    const current = await api("status");
    if (!current.enabled || !current.network || !current.session) return [];
    return (await api("nodes")).nodes.filter(n => n.node_id !== current.node_id &&
      n.permissions?.includes("execute") && n.permissions.includes("serve") &&
      n.capabilities?.job_kinds?.includes("collection") && !blocked.has(waitReason(n, "collection")));
  }
  async function collectionJob(node, params, active) {
    const body = {kind:"collection", target_node_id:node.node_id, params, request_id:crypto.randomUUID().replaceAll("-","")};
    let id;
    if (params.action === "create") {
      const data = {kind:"collection", nodes:new Map([[node.node_id,node]])};
      id = await new Promise(resolve => confirmation(data, [{body,refs:[],bytes:0}], waitReason(node, "collection"), resolve));
      if (!id) return null;
    } else {
      const {csrf} = await api("session");
      if (!active()) return null;
      id = (await api("jobs",{method:"POST",headers:{"Content-Type":"application/json","X-Orbit-CSRF":csrf},
        body:JSON.stringify(body)})).job_id;
    }
    while (active()) {
      const job = await api("jobs/" + encodeURIComponent(id));
      if (job.status === "succeeded") return {id, result:job.result};
      if (["failed","cancelled","unknown"].includes(job.status))
        throw new Error(job.summary?.error || job.events?.at(-1)?.summary?.error || "노드가 묶음 요청을 완료하지 못했습니다.");
      await new Promise(resolve => setTimeout(resolve, 900));
    }
    return null;
  }
  // 실행 위치로 고른 원격 노드의 계산 예산(논리 CPU 수). 원격 노드를 고르지 않았으면 이 PC의 값을 쓴다.
  function cpuCount(data, localCount) {
    const node = data?.target?.value ? data.nodes.get(data.target.value) : null;
    const caps = node?.capabilities;
    return caps?.resources?.cpu_total ?? caps?.cpu_count ?? localCount;
  }
  return {mount, sources, intercept, confirmLocal, estimatedBytes, waitReason, catalog, collectionNodes, collectionJob, cpuCount};
})();
