(function windowComparisonModule() {
  "use strict";
  const views = {
    error: ["자세 오차", "°"],
    rpy: ["Roll · Pitch · Yaw", "°", ["Roll", "Pitch", "Yaw"]],
    axisError: ["축별 자세 오차", "°", ["Roll", "Pitch", "Yaw"]],
    rate: ["각속도와 자이로", "°/s", ["X", "Y", "Z"]],
    mag: ["자기장과 자력계", "µT", ["X", "Y", "Z"]],
    bias: ["자이로 바이어스 추정", "°/s", ["X", "Y", "Z"]],
    magError: ["자력계 오차와 보정량", "µT", ["X", "Y", "Z"]]
  };
  const choices = (items, value) => items.map(([key, label]) => new Option(label, key, false, key === value));
  function gainSamples(values, rule) {
    const n = Math.min(values.length, 1200);
    if (!rule || n === values.length)
      return Array.from({length:n}, (_, i) => Math.floor(i * (values.length-1) / Math.max(1, n-1)));
    // 한 초만 강제로 열려도 그 앞뒤의 배율을 모두 그린다.
    const keep = new Set([0, values.length - 1]);
    for (let i = 1; i < values.length; i++) {
      if (values[i] !== values[i - 1]) { keep.add(i - 1); keep.add(i); }
    }
    const remaining = n - keep.size;
    for (let i = 1; i <= remaining; i++) keep.add(Math.floor(i * (values.length - 1) / (remaining + 1)));
    return Array.from(keep).sort((a, b) => a - b);
  }
  let transfer;
  function mount(host, run, rows, syncWindow) {
    let metadata, current, pendingWindow, revision = 0, cursorRevision = 0, summaryRevision = 0, closed = false;
    let lines = [], gainLines = [], bounds, gainBounds, cursor = 0, range, internals;
    let gainKey = "", gainRevision = 0;
    const state = transfer?.id === run.id ? transfer : {view: "error", axis: 0, scale: "linear", period: "all",
      passOnly: false, cutoff: 900, checked: new Map()};
    transfer = null;
    const names = new Map(run.conditions.map(c => [c.id, c.label]));
    const available = new Map();
    for (const r of rows) {
      if (r.status !== "done") continue;
      const key = r.dataset_id + "/" + r.window_id;
      if (!available.has(key)) available.set(key, new Set());
      available.get(key).add(r.condition_id);
    }
    const url = "/api/experiments/" + encodeURIComponent(run.id) + "/";
    const cache = new Map(), internalCache = new Map();
    const panel = document.createElement("section");
    panel.id = "cv-panel"; panel.className = "card dc-card exp-section";
    const field = (key, title, body) => `<div class="field" id="cv-field-${key}"><label for="cv-${key}">${title}</label>${body}</div>`;
    const select = (key, title) => field(key, title, `<select id="cv-${key}" data-help-key="cv-${key}"></select>`);
    const button = (id, title, attrs="") => `<button type="button" class="button secondary" id="cv-${id}" data-help-key="cv-${id}" ${attrs}>${title}</button>`;
    panel.innerHTML = `<h2>평가 창 비교</h2>
      <div class="exp-fields">${select("window","평가 창")}${select("version","교란")}${select("seed","학습 시드")}</div>
      <p id="cv-pair-hint" class="hint" hidden>교란 버전을 비교하려면 같은 생성 시드로 교란 설정만 바꿔 데이터를 생성한 뒤, 같은 평가 창과 필터 조건으로 실험을 실행하세요.</p>
      <div class="dc-actions">${button("prev","이전 창")}${button("next","다음 창")}
        <label class="exp-choice"><input type="checkbox" id="cv-pass-only" data-help-key="cv-pass-only">지상국 통과가 든 창만</label></div>
      <div class="exp-fields">${select("view","보는 값")}${select("axis","축")}${select("scale","세로축")}</div>
      <fieldset class="fw-model-group"><legend>겹쳐 볼 조건</legend><div class="exp-trace-options" id="cv-methods"></div></fieldset>
      <div class="dc-actions" aria-label="시간 범위">${button("range-event","교란 주변",'data-cv-range="event"')}
        ${button("range-pass","통과 주변",'data-cv-range="pass"')}${button("range-all","창 전체",'data-cv-range="all"')}</div>
      <div class="exp-fields cv-time-fields">${field("from","시간축 시작 (초)",'<input id="cv-from" type="number" min="0" step="any">')}
        ${field("to","시간축 종료 (초)",'<input id="cv-to" type="number" min="0" step="any">')}</div>
      <h3 id="cv-heading"></h3><p id="cv-status" class="history-notice" role="status"></p>
      <div class="cv-plot"><canvas class="exp-chart" id="cv-main" role="img" aria-labelledby="cv-heading"></canvas><div class="cv-end-labels"></div></div>
      <div id="cv-gain-block" hidden><h3>이득 배율 w</h3><p id="cv-gain-status" role="status"></p>
        <div class="cv-plot"><canvas id="cv-gain" class="exp-chart" role="img" aria-label="이득 배율 w (0–1)"></canvas><div class="cv-end-labels"></div></div></div>
      <p id="cv-view-note" class="hint"></p><p class="hint">그림. 각 선은 최대 1,200점으로 그립니다. 자세는 실제 표본을 고르고 센서는 연속 표본 구간의 시각과 값의 산술 평균을 씁니다. 참값은 점선, 교란은 붉은 띠, 지상국 통과는 빗금입니다.</p>
      <label class="field ec-sample-field">선택 시각 (초)<input id="cv-cursor" type="number" min="0" step="any"></label>
      <div class="exp-table-scroll"><table class="dc-counts exp-table"><caption>선택 시각의 원본 표본</caption><thead><tr><th>시계열</th><th id="cv-unit">값</th></tr></thead><tbody id="cv-values"></tbody></table></div>
      <div id="cv-internals"></div><h3>실험 전체 요약</h3>
      <div class="dc-actions">${field("cutoff","수렴 제외 시간 (초)",'<input id="cv-cutoff" data-help-key="cv-cutoff" type="number" min="0" step="1">')}
        <a class="button secondary" id="cv-download" data-help-key="cv-download" download>요약 표 CSV 내려받기</a></div>
      <div id="cv-summary" class="exp-table-scroll" aria-live="polite"></div>
      <p class="hint" id="cv-summary-note"></p>
      <p class="hint">창별 자세 오차 RMS에 같은 가중치를 주어 평균합니다. n은 창 수입니다. 교란 없는 창은 추적 시작 이후와 후반 절반을 따로 집계합니다. 교란 중 열은 추적 시작 이후이면서 수렴 제외 시간 뒤에 시작한 교란을 씁니다. 짝 실험의 같은 초와 교란 종료 뒤 120초도 비교합니다. 추적 시작 전 구간에 교란이 걸친 창은 따로 집계합니다. 시작 시각이 다른 조건을 비교할 때는 각 창에서 가장 늦은 공통 시작을 기준으로 분류합니다.</p>
      <p class="hint">교란 없는 창에서 수렴 제외 시간 뒤의 통과 중과 통과 밖이 각각 60초 이상이면 두 RMS와 창별 차이를 구합니다. 마지막 열은 추적 시작 전 구간에 통과가 걸친 창의 추적 시작 이후 전체입니다. 표와 선택 시각의 값은 줄이기 전 표본에서 계산합니다.</p>`;
    host.prepend(panel);
    const el = key => panel.querySelector("#cv-" + key);
    const values = Object.entries(views).map(([k,v]) => [k,v[0]]);
    el("view").replaceChildren(...choices(values, state.view));
    el("scale").replaceChildren(...choices([["linear","선형"],["log","로그 (양수만)"]], state.scale));
    el("cutoff").value = state.cutoff;
    el("pass-only").checked = state.passOnly;
    function windowList() { return metadata.windows.filter(w => !state.passOnly || w.passes.length); }
    function windowText(w) {
      const d = w.disturbances[0], extra = w.disturbances.length - 1;
      const epochMs = Date.parse(w.epoch_utc);
      const start = Number.isFinite(epochMs) ? new Date(epochMs).toISOString().replace(".000Z"," UTC") : `시작 ${w.start_s}초`;
      const disturbance = d ? `교란 ${d.start_s}초 · ${d.size || [d.magnitude, d.unit].filter(x => x != null).join(" ")}` + (extra ? ` 외 ${extra}개` : "") : "교란 없음";
      const passes = w.passes_known === false ? "통과 기록 없음" : `통과 ${w.passes.length}개`;
      const tracking = w.common_start_s == null ? "" : ` · 시작 ${w.common_start_s}초${w.fallback_all ? " · 모든 초로 시작한 창" : ""}`;
      return `${start} · 창 ${w.window_id}${tracking} · ${disturbance} · ${passes}`;
    }
    function windows() {
      const visible = windowList();
      current = visible.find(w => w.key === state.windowKey) || visible[0];
      if (current) state.windowKey = current.key;
      el("window").replaceChildren(...choices(visible.map(w => [w.key,windowText(w)]), current?.key));
      el("prev").disabled = !current || visible[0] === current;
      el("next").disabled = !current || visible.at(-1) === current;
      el("window").disabled = !visible.length;
      for (const key of ["event","pass","all"]) {
        el("range-"+key).disabled = !current || (key === "event" && !current.disturbances.length) || (key === "pass" && !current.passes.length);
      }
    }
    function members() {
      return metadata.families.flatMap((family, index) => {
        const seeds = new Set(family.members.map(m => m.seed));
        const list = family.members.filter(m => seeds.size === 1 || m.seed === state.seed);
        return list.map(m => ({...m, key:family.key, index, fixed:seeds.size === 1 && m.seed != null}));
      });
    }
    function selected() {
      const valid = available.get(current?.dataset_id + "/" + current?.window_id);
      return members().filter(m => state.checked.get(state.view)?.has(m.key) && valid?.has(m.condition_id));
    }
    function withSeed(label, member) {
      if (member?.seed == null) return label;
      return `${label} (${member.fixed ? "단일 시드" : "시드"} ${member.seed})`;
    }
    function methods() {
      if (!state.checked.has(state.view)) state.checked.set(state.view, new Set(metadata.families.map(f => f.key)));
      const on = state.checked.get(state.view);
      const valid = available.get(current?.dataset_id + "/" + current?.window_id);
      const box = el("methods");
      box.replaceChildren();
      for (const item of members()) {
        const label = document.createElement("label"), check = document.createElement("input");
        label.className = "exp-choice"; check.type = "checkbox"; check.value = item.condition_id;
        check.checked = on.has(item.key); check.disabled = !valid?.has(item.condition_id);
        check.onchange = () => { if (check.checked) on.add(item.key); else on.delete(item.key); refresh(); };
        label.append(check, withSeed(names.get(item.condition_id) || item.condition_id, item));
        box.append(label);
        panel.style.setProperty("--cv-color-" + item.index, `hsl(${Math.round((item.index * 137.5 + 195) % 360)} 65% var(--exp-luminance))`);
      }
      const [name,unit,axes] = views[state.view];
      el("axis").replaceChildren(...choices((axes || []).map((v,i) => [i,v]), state.axis));
      el("field-axis").hidden = !axes;
      el("heading").textContent = `${name}${axes ? " · "+axes[state.axis] : ""} (${unit})`;
      el("unit").textContent = "값 (" + unit + ")";
      el("view-note").textContent = ({
        bias:"이득 NN 필터에는 MEKF의 자이로 바이어스 상태가 없어 이 보기에 선이 없습니다.",
        axisError:"추정 자세의 켤레 × 참자세를 3-2-1 오일러각으로 나눈 값입니다.",
        rpy:"본체에서 관성계로의 자세를 ZYX 오일러각으로 표시합니다.",
        rate:"보정 자이로는 원시 자이로의 1초 평균에서 같은 초의 보정 NN 보정량을 뺀 값입니다.",
        magError:"보정 NN 보정량은 원시 자력계에서 필터에 사용한 자기장을 뺀 값입니다."
      })[state.view] || "";
    }
    function preset() {
      if (!current) return;
      const active = el("range-" + state.period).disabled ? "all" : state.period;
      const intervals = active === "event" ? current.disturbances : current.passes;
      const width = current.window_s;
      range = [0, width];
      if (state.zoom && state.zoom[0] < width) {
        range = [state.zoom[0], Math.min(width, state.zoom[1])];
        setRange(null);
        return;
      }
      if (active !== "all" && intervals.length) {
        const first = Math.min(...intervals.map(d => d.start_s)), last = Math.max(...intervals.map(d => d.end_s));
        range = active === "event" && first <= (current.common_start_s ?? 60) ? [0, Math.min(width,900)]
          : [Math.max(0, first-180), Math.min(width, last+(active === "event" ? 420 : 180))];
      }
      setRange(active);
    }
    function setRange(active) {
      for (const b of panel.querySelectorAll("[data-cv-range]")) b.setAttribute("aria-pressed", String(b.dataset.cvRange === active));
      el("from").value = range[0]; el("to").value = range[1];
      el("from").max = el("to").max = current.window_s;
      cursor = Math.max(range[0],Math.min(range[1],cursor)); el("cursor").value = cursor;
    }
    function request(action, params) {
      const q = new URLSearchParams({dataset_id:current.dataset_id, window_id:current.window_id, ...params});
      const key = url + action + "?" + q;
      const bucket = action === "internals" ? internalCache : cache;
      if (!bucket.has(key)) {
        if (bucket.size >= (bucket === cache ? 96 : 12)) bucket.delete(bucket.keys().next().value);
        const pending = api(key).catch(error => { if (bucket.get(key) === pending) bucket.delete(key); throw error; });
        bucket.set(key, pending);
      }
      return bucket.get(key);
    }
    function draw() {
      if (closed || !current || !range) return;
      const overlays = {disturbances:current.disturbances, passes:current.passes, common_start_s:current.common_start_s};
      bounds = ComparisonChart.plot(el("main"), lines, range, cursor, state.scale === "log", overlays);
      if (!el("gain-block").hidden) gainBounds = ComparisonChart.plot(el("gain"), gainLines, range, cursor, false, overlays, true);
      for (const key of ["main", "gain"]) {
        Object.assign(el(key).dataset, {windowKey:current.key, view:state.view, cursorTime:cursor,
          rangeStart:range[0], rangeEnd:range[1]});
      }
      internals?.sync(range, cursor);
    }
    async function series(at, active) {
      const results = [], errors = [];
      const params = {view:state.view, axis:state.axis, start_s:range[0], end_s:range[1]};
      if (at != null) params.at_s = at;
      const sources = ["rpy","rate","mag","magError"].includes(state.view) ? [null, ...selected()] : selected();
      for (const m of sources) {
        if (!active()) return {results, errors};
        try {
          const data = await request("comparison-curves", m ? {...params, condition_id:m.condition_id} : params);
          for (const s of data.lines) results.push({...s, condition:m?.condition_id, label:withSeed(s.label,m),
            color:m ? "--cv-color-" + m.index : s.truth ? "--ink" : "--muted"});
        } catch (error) { errors.push((m ? names.get(m.condition_id)+" · " : "") + error.message); }
      }
      return {results, errors};
    }
    async function readCursor() {
      const ticket = ++cursorRevision, rev = revision;
      const valid = () => !closed && rev === revision && ticket === cursorRevision;
      let results, errors = [];
      if (lines.some(s => s.reduced)) {
        ({results, errors} = await series(cursor, valid));
      } else {
        results = lines.map(s => {
          const i = s.times.findIndex(t => Math.abs(cursor-t) < 1e-8);
          return {...s, values:[s.values[i]]};
        });
      }
      if (!valid()) return;
      const body = el("values"); body.replaceChildren();
      for (const s of results) {
        const row = body.insertRow();
        row.insertCell().textContent = s.label; row.insertCell().textContent = ComparisonChart.format(s.values[0]);
      }
      if (errors.length) body.insertRow().insertCell().textContent = errors.join(" ");
    }
    function setCursor(value) {
      if (!current || !Number.isFinite(value)) return;
      cursor = Math.max(range[0], Math.min(range[1], value));
      el("cursor").value = cursor;
      draw(); readCursor();
    }
    async function gains(group, mainTask) {
      group = group.filter(m => m.gain_sigmoid || m.mag_gate || m.rule_gate);
      const key = JSON.stringify([current.key, ...group.map(m => m.condition_id)]);
      if (key === gainKey) return;
      gainKey = key;
      const ticket = ++gainRevision;
      gainLines = [];
      el("gain-block").hidden = !group.length;
      if (!group.length) return;
      el("gain-status").textContent = "내부 값에서 이득 배율을 계산하고 있습니다…";
      await mainTask;
      await new Promise(resolve => requestAnimationFrame(resolve));
      if (closed || ticket !== gainRevision) return;
      const errors = [];
      for (const m of group) {
        try {
          const data = await request("internals", {condition_id:m.condition_id, hidden:false});
          if (closed || ticket !== gainRevision) return;
          const values = data.series.gain_factor;
          if (values?.length) {
            const indices = gainSamples(values, m.rule_gate);
            gainLines.push({label:withSeed(names.get(m.condition_id), m), color:"--cv-color-"+m.index,
              times:indices.map(i => data.time_s[i]), values:indices.map(i => values[i])});
          } else errors.push(names.get(m.condition_id) + " · 이득 배율 표본 없음");
        } catch (error) { errors.push(error.message); }
        if (closed || ticket !== gainRevision) return;
      }
      el("gain-status").textContent = errors.join(" "); draw();
    }
    async function refresh() {
      const ticket = ++revision;
      const active = () => !closed && ticket === revision;
      el("main").dataset.ready = "false";
      lines = []; el("values").replaceChildren();
      if (!current) {
        gainKey = ""; gainRevision++;
        el("status").textContent = "조건에 맞는 평가 창이 없습니다.";
        el("main").parentElement.hidden = el("gain-block").hidden = true;
        internals?.clear(); internals = null;
        return;
      }
      el("main").parentElement.hidden = false;
      el("status").textContent = "시계열을 읽고 있습니다…";
      const group = selected();
      const mainTask = series(null, active);
      gains(group, mainTask);
      draw();
      const {results, errors} = await mainTask;
      if (!active()) return;
      lines = results;
      el("status").textContent = errors.join(" ") || (lines.some(s => s.values.some(v => Number.isFinite(v) && (state.scale !== "log" || v > 0))) ? "" : "표시할 표본이 없습니다.");
      draw(); el("main").dataset.ready = "true"; readCursor();
    }
    function mountInternals() {
      internals?.clear();
      if (current) {
        const availableHere = available.get(current.dataset_id + "/" + current.window_id);
        const choices = members().filter(m => availableHere?.has(m.condition_id));
        internals = FilterInternals.mount(el("internals"), choices.map(m => ({label:withSeed(names.get(m.condition_id),m),
          load:hidden => request("internals", {condition_id:m.condition_id, hidden})})), setCursor, draw);
      }
    }
    function windowChanged() {
      cache.clear(); windows(); methods(); preset();
      if (current) syncWindow(current.dataset_id, current.window_id, selected().map(m => m.condition_id));
      mountInternals();
      refresh();
    }
    async function summary() {
      const ticket = ++summaryRevision, params = new URLSearchParams({settled_s:state.cutoff});
      if (state.seed != null) params.set("seed", state.seed);
      el("download").href = url + "comparison-summary.csv?" + params;
      el("summary").textContent = "실험 전체 창의 요약을 계산하고 있습니다…";
      try {
        const result = await api(url + "comparison-summary?" + params);
        if (closed || ticket !== summaryRevision) return;
        const shown = new Map(members().map(m => [m.condition_id,m]));
        const rows = result.rows.map(r => ({...r, label:withSeed(r.label, shown.get(r.condition_id))}));
        ComparisonChart.summary(el("summary"), {...result, rows});
        el("summary-note").textContent = `수렴 제외 ${result.settled_s}초 · 창 재표집 ${result.bootstrap_samples.toLocaleString()}회 · 난수 시드 ${result.bootstrap_seed} · 교란 없음 짝 실험 ${result.pair_name || "없음"}`;
      } catch (e) { if (!closed && ticket === summaryRevision) el("summary").textContent = e.message; }
    }
    function selectWindow(dataset, id, ids) {
      if (!metadata) { pendingWindow = [dataset,id,ids]; return; }
      const match = metadata?.windows.find(w => w.dataset_id === dataset && w.window_id === id);
      if (!match) return;
      state.windowKey = match.key;
      if (!match.passes.length) { state.passOnly = false; el("pass-only").checked = false; }
      if (ids) {
        // Opening a report row must also reveal its selected model's checkpoint seed.
        const wanted = ids.at(-1);
        const family = metadata.families.find(f => f.members.some(m => m.condition_id === wanted));
        if (family && new Set(family.members.map(m => m.seed)).size > 1) {
          const seed = family.members.find(m => m.condition_id === wanted).seed;
          if (state.seed !== seed) { state.seed = seed; el("seed").value = String(seed); summary(); }
        }
        const picked = metadata.families.filter(f => f.members.some(m => ids.includes(m.condition_id)));
        state.checked.set(state.view, new Set(picked.map(f => f.key)));
      }
      windowChanged();
      panel.scrollIntoView({block:"start"});
    }
    el("window").onchange = e => { state.windowKey = e.target.value; windowChanged(); };
    for (const [key,delta] of [["prev",-1],["next",1]]) el(key).onclick = () => {
      const list = windowList(), w = list[list.indexOf(current)+delta];
      if (w) { state.windowKey = w.key; windowChanged(); }
    };
    el("pass-only").onchange = e => { state.passOnly = e.target.checked; windowChanged(); };
    el("view").onchange = e => { state.view = e.target.value; methods(); refresh(); };
    el("axis").onchange = e => { state.axis = Number(e.target.value); methods(); refresh(); };
    el("scale").onchange = e => { state.scale = e.target.value; refresh(); };
    el("cursor").onchange = e => setCursor(e.target.valueAsNumber);
    for (const key of ["from","to"]) el(key).onchange = () => {
      const a = el("from").valueAsNumber, b = el("to").valueAsNumber;
      if (!(a >= 0 && a < b && b <= current.window_s)) { el("status").textContent = "창 안에서 시작보다 큰 종료 시각을 지정하세요."; return; }
      state.zoom = range = [a,b]; setRange(null); refresh();
    };
    for (const b of panel.querySelectorAll("[data-cv-range]")) b.onclick = () => { state.zoom = null; state.period = b.dataset.cvRange; preset(); refresh(); };
    for (const k of ["main","gain"]) el(k).onclick = async e => {
      const b = k === "main" ? bounds : gainBounds;
      if (!b) return;
      const x = e.clientX - e.currentTarget.getBoundingClientRect().left - e.currentTarget.clientLeft;
      const time = b.minT + (x-b.left)/(b.right-b.left)*(b.maxT-b.minT);
      const grid = k === "main" && lines.filter(s => s.step_s > 0 && time >= s.first_s && time <= s.last_s)
        .sort((a,b) => a.step_s - b.step_s)[0];
      if (grid?.irregular) {
        const rev = revision, ticket = ++cursorRevision;
        try {
          const data = await request("comparison-curves", {view:state.view, axis:state.axis, at_s:time,
            snap_line:grid.key, ...(grid.condition ? {condition_id:grid.condition} : {})});
          if (rev === revision && ticket === cursorRevision) setCursor(data.lines.find(s => s.key === grid.key)?.times[0]);
        } catch (error) { if (rev === revision) el("status").textContent = error.message; }
        return;
      }
      if (k === "gain" && gainLines.some(s => s.times.some(t => !Number.isInteger(t)))) {
        const times = gainLines.flatMap(s => s.times);
        setCursor(times.reduce((a,b) => Math.abs(time-a) <= Math.abs(time-b) ? a : b));
        return;
      }
      const snapped = grid ? grid.first_s + grid.step_s * Math.round((time-grid.first_s) / grid.step_s) : Math.round(time);
      setCursor(Number(snapped.toFixed(8)));
    };
    el("seed").onchange = e => { state.seed = Number(e.target.value); methods(); mountInternals(); refresh(); summary(); };
    el("version").onchange = e => {
      transfer = {...state, id:e.target.value, cursor}; location.hash = "#experiments/run/" + encodeURIComponent(e.target.value);
    };
    el("cutoff").onchange = e => {
      if (e.target.value !== "" && e.target.reportValidity()) { state.cutoff = e.target.valueAsNumber; summary(); }
    };
    async function init() {
      panel.inert = true;
      el("status").textContent = "평가 창과 조건을 읽고 있습니다…";
      try {
        metadata = await api(url + "comparison");
        if (closed) return;
        cursor = state.cursor ?? 1;
        if (!metadata.seeds.includes(state.seed)) state.seed = metadata.default_seed;
        el("seed").replaceChildren(...choices(metadata.seeds.map(s => [s,"시드 "+s]), state.seed));
        el("field-seed").hidden = !metadata.seeds.length;
        el("version").replaceChildren(...choices(metadata.versions.map(v => [v.id,v.label]), run.id));
        el("field-version").hidden = metadata.versions.length < 2;
        el("pair-hint").hidden = metadata.versions.length > 1;
        if (pendingWindow) selectWindow(...pendingWindow);
        else windowChanged();
        summary();
      } catch (e) { if (!closed) el("status").textContent = e.message; }
      finally { panel.inert = false; }
    }
    let lastWidth = 0;
    const observer = new ResizeObserver(() => {
      if (panel.clientWidth !== lastWidth) { lastWidth = panel.clientWidth; draw(); }
    });
    observer.observe(panel); window.addEventListener("themechange", draw);
    init();
    return {selectWindow, leave() { closed = true; observer.disconnect(); window.removeEventListener("themechange",draw); internals?.clear(); cache.clear(); internalCache.clear(); }};
  }
  window.WindowComparison = {mount};
})();
