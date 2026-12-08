"use strict";

window.ExperimentCharts = (() => {
  const el = name => document.getElementById("ec-" + name);
  const option = (label,value) => new Option(label,value);
  const angles = ["Roll","Pitch","Yaw"];
  const components = [
    ...angles.map((angle,i) => [angle,"rpy",i]),
    ["w", "q", 0], ["x", "q", 1], ["y", "q", 2], ["z", "q", 3],
    ...["rate","bias"].flatMap(kind => [
      ...["X","Y","Z"].map((axis,i) => [axis,kind,i,"xyz"]),
      ...["Roll","Pitch","Yaw"].map((angle,i) => [angle,kind,i,"rpy"])
    ]),
    ...["magField","magBias","magCorrection"].flatMap(kind =>
      ["xyz","inertial"].flatMap(frame => ["X","Y","Z"].map((axis,i) => [axis,kind,i,frame])))
  ];
  const gyroKind = kind => kind === "rate" || kind === "bias";
  const sensorType = kind => gyroKind(kind) ? "gyro" : ["magField","magBias","magCorrection"].includes(kind) ? "mag" : null;
  const componentTitle = ([label,kind,,frame]) => ({
    rpy:label + " (°)", q:"Quaternion " + label,
    rate:frame === "rpy" ? label + " 변화율 (°/s)" : "각속도 " + label + " (°/s)",
    bias:frame === "rpy" ? label + " 변화율에 해당하는 바이어스 (°/s)" : "자이로 바이어스 " + label + " (°/s)",
    magField:`${frame === "inertial" ? "J2000" : "동체"} 자기장 ${label} (µT)`,
    magBias:`${frame === "inertial" ? "J2000" : "동체"} 물리 바이어스 ${label} (µT)`,
    magCorrection:`${frame === "inertial" ? "J2000" : "동체"} Mag NN 보정량 ${label} (µT)`
  })[kind];
  const valueFormat = new Intl.NumberFormat("ko-KR",{maximumFractionDigits:7});
  let record, members, available, windowStarts, focusData, scenarioTraces, truthCache, observer;
  let generation = 0, loadTicket = 0, adding = false;
  let internals, comparison;
  function leave() {
    comparison?.leave(); comparison = null;
    internals?.clear(); internals = null;
    generation++; loadTicket++;
    observer?.disconnect(); observer = null;
    focusData = null; scenarioTraces = []; truthCache = new Map(); adding = false;
  }
  function mount(host, run, col, rows, reference, selected) {
    leave();
    record = run;
    members = col.members.filter(m => m.split === run.split && m.windows.length);
    available = new Map();
    windowStarts = new Map();
    for (const r of rows) {
      if (r.status !== "done") continue;
      const key = r.dataset_id + "/" + r.window_id;
      if (!available.has(key)) available.set(key,new Set());
      available.get(key).add(r.condition_id);
      if (run.window_common_start) {
        const entry = windowStarts.get(key) || {start:r.common_start_s, fallback:false};
        entry.fallback ||= Boolean(r.metrics?.fallback_all);
        windowStarts.set(key, entry);
      }
    }
    host.innerHTML = `<details class="exp-scenes" open><summary>좌표계 상세와 시나리오별 참값 비교</summary>
      <section class="card dc-card exp-section" id="ec-panel"><h2>시간창 자세 그래프 · 좌표계 상세</h2>
      <div class="exp-fields">
        <label class="field"><span>센서 데이터셋</span><select id="ec-member"></select></label>
        <label class="field"><span>시간창</span><select id="ec-window"></select></label>
        <label class="field"><span>표시 항목</span><select id="ec-quantity">
          <option value="attitude">자세</option><option value="rate">각속도</option><option value="bias">자이로 바이어스</option>
          <option value="magField">자기장</option><option value="magBias">자력계 물리 바이어스</option>
          <option value="magCorrection">Mag NN 보정량</option>
        </select></label>
        <label class="field" id="ec-frame-field" hidden><span>좌표 표현</span><select id="ec-frame"></select></label>
        <label class="field"><span>표시 성분</span><select id="ec-component"></select></label>
      </div><fieldset class="fw-model-group"><legend>겹쳐 볼 추정값</legend><div class="exp-trace-options" id="ec-methods"></div></fieldset>
      <div class="dc-actions"><button class="button" type="button" id="ec-load">선택한 창의 그래프 보기</button>
        <button class="button secondary" type="button" id="ec-add">이 창을 Truth 비교에 추가</button></div>
      <p class="history-notice" id="ec-notice" role="status"></p><div id="ec-plots" hidden>
        <fieldset class="fw-model-group"><legend>Truth 겹쳐 보기</legend><div class="exp-trace-options">
          <label class="exp-choice"><input type="checkbox" id="ec-show-truth" checked><span id="ec-matching-label">표시 성분의 참값</span></label>
          <label class="field"><span>함께 볼 참자세</span><select id="ec-attitude-overlay">
            <option value="none">추가 안 함</option>${angles.map(a => `<option value="${a.toLowerCase()}">${a} (°)</option>`).join("")}
          </select></label>
        </div></fieldset>
        <details class="exp-settings"><summary>그래프 축 범위</summary>
          <form id="ec-scale-form">
            <div class="ec-scale-fields">
              ${rangeFields("x", "공통 시간축 (초)", "시작", "종료")}
              ${rangeFields("y", "자세 세로축", "최솟값", "최댓값")}
              ${rangeFields("right", "참자세 오른쪽 축 (°)", "최솟값", "최댓값")}
              ${rangeFields("error", "오차 세로축 (°)", "최솟값", "최댓값")}
            </div>
            <div class="dc-actions"><button type="submit" class="button secondary">범위 적용</button>
              <button type="button" class="button secondary" id="ec-scale-reset">자동 범위로 복원</button></div>
            <p class="history-notice" id="ec-scale-notice" role="status"></p>
          </form>
        </details>
        <h3 id="ec-attitude-label"></h3><p class="history-notice" id="ec-gyro-note" role="status"></p>
        <div class="exp-legend" id="ec-legend"></div>
        <canvas id="ec-attitude" class="exp-chart" role="img" aria-labelledby="ec-attitude-label"></canvas>
        <label class="field ec-sample-field"><span>값을 확인할 시각 (초)</span>
          <input id="ec-sample-time" type="number" step="1" aria-describedby="ec-sample-hint"></label>
        <p class="hint" id="ec-sample-hint">그래프를 클릭하거나 경과 초를 입력하세요.</p>
        <div class="exp-table-scroll"><table class="dc-counts exp-table">
          <caption id="ec-sample-label"></caption><thead><tr><th scope="col">시계열</th>
          <th scope="col" id="ec-value-label">자세</th><th scope="col" id="ec-value-error">자세 오차 (°)</th></tr></thead>
          <tbody id="ec-values"></tbody></table></div>
        <div id="ec-error-block"><h3 id="ec-error-heading">자세 오차 (°)</h3>
          <canvas id="ec-error" class="exp-chart" role="img" aria-labelledby="ec-error-heading"></canvas>
          <p id="ec-error-note" class="hint"></p></div><div id="ec-internals"></div></div></section>
      <section class="card dc-card exp-section"><h2>시나리오별 Truth 비교</h2>
        <p class="hint">추가한 시간창의 참자세를 비교합니다.</p>
        <div class="exp-fields"><label class="field"><span>자세 성분</span><select id="ec-truth-component"></select></label>
          <label class="field"><span>시간축</span><select id="ec-time"><option value="elapsed">창 시작 후 경과 초</option><option value="utc">UTC</option></select></label></div>
        <div class="exp-legend" id="ec-truth-legend"></div>
        <canvas id="ec-truth" class="exp-chart" role="img" hidden aria-label="선택한 시나리오들의 자세 참값"></canvas>
        <p class="history-notice" id="ec-truth-notice" role="status"></p></section></details>`;
    el("member").replaceChildren(...members.map(m => option(`${m.label} · ${m.epoch_utc || m.id}`,m.id)));
    el("truth-component").replaceChildren(...components.filter(c => !sensorType(c[1])).map((c,i) => option(componentTitle(c),String(i))));
    el("truth-component").onchange = draw;
    el("show-truth").onchange = draw;
    el("attitude-overlay").onchange = draw;
    let attitudeChoice = "0", axisChoice = 0;
    const frames = {gyro:"xyz",mag:"xyz"};
    function componentOptions() {
      const category = el("quantity").value;
      const type = sensorType(category);
      el("frame-field").hidden = !type;
      if (type) {
        el("frame").replaceChildren(option("동체 XYZ","xyz"),type === "gyro"
          ? option("Roll·Pitch·Yaw 변화율","rpy") : option("관성계 J2000 XYZ","inertial"));
        el("frame").value = frames[type];
      }
      const choices = components.flatMap((c,i) => {
        const matches = type ? c[1] === category && c[3] === frames[type] : !sensorType(c[1]);
        return matches ? [option(type ? c[0] : componentTitle(c),String(i))] : [];
      });
      el("component").replaceChildren(...choices);
      if (type) el("component").selectedIndex = axisChoice;
      else el("component").value = attitudeChoice;
    }
    componentOptions();
    el("quantity").onchange = () => { componentOptions(); el("component").onchange(); };
    el("frame").onchange = () => {
      frames[sensorType(el("quantity").value)] = el("frame").value;
      el("quantity").onchange();
    };
    const selectedIds = new Set([reference,selected]);
    el("methods").innerHTML = run.conditions.map(c => `<label class="exp-choice"><input type="checkbox" value="${esc(c.id)}" ${selectedIds.has(c.id) ? "checked" : ""}><span>${esc(c.label)}</span></label>`).join("");
    el("member").onchange = () => { populateWindows(); selectionChanged(); };
    el("window").onchange = selectionChanged;
    el("methods").onchange = selectionChanged;
    el("component").onchange = () => {
      const [,kind,idx,frame] = components[Number(el("component").value)];
      if (sensorType(kind)) axisChoice = idx;
      else attitudeChoice = el("truth-component").value = el("component").value;
      el("y-min").value = el("y-max").value = "";
      el("scale-notice").textContent = "";
      if (focusData) {
        focusData.yRange = null;
        if (focusData.frame !== frame || (focusData.kind !== kind && (sensorType(focusData.kind) || sensorType(kind)))) {
          el("error-min").value = el("error-max").value = "";
          focusData.errorRange = null;
        }
        if (sensorType(kind)) loadSensor(kind);
        if (!gyroKind(kind) || frame === "rpy") {
          focusData.sampleTime = Math.max(focusData.xRange[0],Math.min(focusData.xRange[1],Math.round(focusData.sampleTime)));
        }
      }
      draw();
    };
    el("scale-form").onsubmit = applyScale;
    el("scale-reset").onclick = () => { resetScale(); draw(); };
    el("sample-time").onchange = event => {
      if (focusData && event.target.value !== "" && event.target.reportValidity()) selectTime(event.target.valueAsNumber);
    };
    for (const name of ["attitude","error"]) {
      el(name).onclick = event => {
        const bounds = focusData?.layouts?.[name];
        if (!bounds) return;
        const px = event.clientX - event.currentTarget.getBoundingClientRect().left - event.currentTarget.clientLeft;
        const ratio = Math.min(1,Math.max(0,(px - bounds.left) / (bounds.right - bounds.left)));
        selectTime(bounds.minT + ratio * (bounds.maxT - bounds.minT),true);
      };
    }
    el("time").onchange = draw;
    el("load").onclick = loadFocus;
    el("add").onclick = addTruth;
    el("truth-legend").onclick = e => {
      const button = e.target.closest("button[data-remove]");
      if (button) { scenarioTraces.splice(Number(button.dataset.remove),1); draw(); }
    };
    populateWindows();
    selectionChanged();
    observer = new ResizeObserver(() => draw());
    observer.observe(host);
    let firstComparisonWindow = true;
    comparison = WindowComparison.mount(host, run, rows, (dataset, id, conditionIds) => {
      const keepOpen = firstComparisonWindow && el("member").value === dataset && el("window").value === String(id)
        && (focusData || el("load").disabled);
      firstComparisonWindow = false;
      if (keepOpen) return;
      el("member").value = dataset; populateWindows();
      el("window").value = String(id);
      for (const node of el("methods").querySelectorAll("input")) node.checked = conditionIds.includes(node.value);
      selectionChanged();
    });
  }
  function member() { return members.find(m => m.id === el("member").value); }
  function startLabel(id) {
    const entry = windowStarts.get(member()?.id + "/" + id);
    return entry ? ` · 시작 ${entry.start}초${entry.fallback ? " · 모든 초로 시작한 창" : ""}` : "";
  }
  function win() { return member()?.windows.find(w => w.id === Number(el("window").value)); }
  function rangeFields(key,title,lowLabel,highLabel) {
    const time = key === "x";
    const attrs = time ? 'step="any" required' : 'step="any" placeholder="자동"';
    return `<fieldset class="ec-axis"><legend id="ec-${key}-label">${title}</legend>
      <label class="field"><span>${lowLabel}</span><input type="number" id="ec-${key}-min" ${attrs}></label>
      <label class="field"><span>${highLabel}</span><input type="number" id="ec-${key}-max" ${attrs}></label></fieldset>`;
  }
  function resetScale() {
    const [start,end] = focusData.windowRange;
    focusData.xRange = [start,end];
    focusData.yRange = focusData.rightRange = focusData.errorRange = null;
    for (const side of ["min","max"]) {
      el("x-" + side).min = start;
      el("x-" + side).max = end;
      for (const key of ["y","right","error"]) el(key + "-" + side).value = "";
    }
    el("x-min").value = start;
    el("x-max").value = end;
    el("scale-notice").textContent = "";
  }
  function applyScale(event) {
    event.preventDefault();
    if (!focusData) return;
    const ranges = {};
    for (const [key,title] of [["x","시간축"],["y","값 세로축"],["right","참자세 오른쪽 축"],["error","오차 세로축"]]) {
      const low = el(key + "-min"), high = el(key + "-max");
      if (low.closest("fieldset").disabled) continue;
      const auto = key !== "x" && low.value === "" && high.value === "";
      if (!auto && !(low.valueAsNumber < high.valueAsNumber)) {
        el("scale-notice").textContent = title + " 범위의 시작값과 끝값을 작은 값부터 입력하세요.";
        return;
      }
      ranges[key] = auto ? null : [low.valueAsNumber,high.valueAsNumber];
    }
    focusData.xRange = ranges.x;
    focusData.yRange = ranges.y;
    if ("right" in ranges) focusData.rightRange = ranges.right;
    if ("error" in ranges) focusData.errorRange = ranges.error;
    el("scale-notice").textContent = "";
    selectTime(focusData.sampleTime);
  }
  function closestIndex(times,time) {
    let low = 0, high = times.length;
    while (low < high) {
      const mid = Math.floor((low + high)/2);
      if (times[mid] < time) low = mid+1;
      else high = mid;
    }
    return low && (low === times.length || time-times[low-1] < times[low]-time) ? low-1 : low;
  }
  function selectTime(seconds,snap = false) {
    const [start,end] = focusData.xRange;
    let grid = focusData.cursorGrid;
    if (grid?.length && (seconds < grid[0] || seconds > grid.at(-1))) grid = focusData.truthGrid;
    const value = snap && grid?.length ? grid[closestIndex(grid,seconds)] : seconds;
    focusData.sampleTime = Math.max(start,Math.min(end,value));
    draw();
  }
  function populateWindows() {
    el("window").replaceChildren(...(member()?.windows || []).map(w => option(`창 ${w.id}${startLabel(w.id)} · ${w.start_s}–${w.end_s}초`,String(w.id))));
  }
  function selectionChanged() {
    internals?.clear(); internals = null;
    loadTicket++;
    focusData = null;
    el("plots").hidden = true;
    const w = win(), m = member();
    const valid = available.get(m?.id + "/" + w?.id) || new Set();
    for (const node of el("methods").querySelectorAll("input")) {
      node.disabled = !valid.has(node.value);
      node.parentElement.title = node.disabled ? "이 시간창에 완료된 기법 기록이 없습니다." : "";
    }
    el("load").disabled = !w; el("add").disabled = !w || adding;
    el("notice").textContent = valid.size ? "" : "이 창에는 완료된 필터 기록이 없어 Truth만 표시할 수 있습니다.";
  }
  function selectWindow(dataset, id, selected) {
    if (comparison) { comparison.selectWindow(dataset,id,selected); return; }
    el("member").value = dataset; populateWindows();
    el("window").value = String(id);
    for (const node of el("methods").querySelectorAll("input")) node.checked = selected.includes(node.value);
    selectionChanged();
    el("panel").scrollIntoView({block:"start"});
    loadFocus();
  }
  function endpoint(type, dataset, windowId, conditionId) {
    const params = new URLSearchParams({dataset_id:dataset,window_id:String(windowId)});
    if (conditionId) params.set("condition_id",conditionId);
    return "/api/experiments/" + encodeURIComponent(record.id) + "/" + type + "?" + params;
  }
  async function truth(m,w) {
    const key = m.id + "/" + w.id;
    if (truthCache.has(key)) return truthCache.get(key);
    const v = generation;
    const value = await api(endpoint("truth",m.id,w.id));
    if (v === generation) {
      if (truthCache.size >= 24) truthCache.delete(truthCache.keys().next().value);
      truthCache.set(key,value);
    }
    return value;
  }
  async function loadFocus() {
    const m = member(), w = win();
    if (!m || !w) return;
    const token = ++loadTicket;
    const ids = Array.from(el("methods").querySelectorAll("input:checked:not(:disabled)"),node => node.value);
    el("plots").hidden = true; el("notice").textContent = "자세 시계열을 읽는 중…"; el("load").disabled = true;
    try {
      const traces = [];
      for (const id of ids) {
        const data = await api(endpoint("trace",m.id,w.id,id));
        if (token !== loadTicket) return;
        traces.push({id,data});
      }
      let reference, sourceNote;
      try {
        reference = await truth(m,w);
        sourceNote = "창 시작부터의 원본 참값";
      } catch (e) {
        if (!traces.length) throw e;
        reference = traces[0].data;
        sourceNote = "원본을 열 수 없어 평가 당시 저장한 1초 이후 참값";
      }
      if (token !== loadTicket) return;
      const attitudeTruth = angles.map((label,idx) => {
        const values = attitudeValues(reference,"rpy",idx);
        return values.some(Number.isFinite) ? line(`참자세 ${label}`,"--plot-violet",reference.time_s,values,
          {dashed:true,wrap:label !== "Pitch"}) : null;
      });
      focusData = {reference,attitudeTruth,traces,windowRange:[0,w.end_s-w.start_s],windowLabel:`${m.label} · 창 ${w.id}${startLabel(w.id)}`,
        start:windowStarts.get(m.id + "/" + w.id)?.start ?? record.common_start_s,sourceNote};
      resetScale();
      focusData.sampleTime = traces[0]?.data.time_s[0] ?? reference.time_s[0];
      focusData.sampled = [reference,...traces.map(t => t.data)].some(d => d.source_samples > d.time_s.length);
      internals?.clear();
      const valid = available.get(m.id + "/" + w.id);
      const conditions = [...ids, ...record.conditions.map(c => c.id).filter(id => valid?.has(id) && !ids.includes(id))];
      internals = FilterInternals.mount(el("internals"), conditions.map(id => ({
        label: record.conditions.find(c => c.id === id).label,
        load: hidden => api(endpoint("internals",m.id,w.id,id) + "&hidden=" + hidden),
      })), seconds => selectTime(seconds, true), draw);
      el("plots").hidden = false;
      const kind = components[Number(el("component").value)][1];
      if (sensorType(kind)) loadSensor(kind);
      draw();
    } catch (e) { if (token === loadTicket) el("notice").textContent = e.message; }
    finally { if (token === loadTicket) el("load").disabled = false; }
  }
  async function loadSensor(kind) {
    const focus = focusData;
    const type = sensorType(kind);
    if (!focus || !type) return;
    const dataset = member().id, windowId = win().id;
    const sensor = focus[type] ??= {source:null, pending:false, methods:new Map(), failures:[], requested:new Set(), needMethods:false};
    if (kind !== "magBias") sensor.needMethods = true;
    if (sensor.pending) return;
    sensor.pending = true;
    for (const id of [null,...focus.traces.map(t => t.id)]) {
      if (focus !== focusData) return;
      if (id && !sensor.needMethods) break;
      if (sensor.requested.has(id)) continue;
      sensor.requested.add(id);
      const label = id ? record.conditions.find(c => c.id === id).label : type === "mag" ? "원본 자력계" : "원본 자이로";
      try {
        const data = await api(endpoint(type,dataset,windowId,id));
        if (id) sensor.methods.set(id,data);
        else sensor.source = data;
      } catch (e) {
        sensor.failures.push(label + " · " + e.message);
      }
      sensor.chart = null;
      if (focus === focusData) draw();
    }
    sensor.pending = false;
    if (focus === focusData) draw();
  }
  async function addTruth() {
    const m = member(), w = win(), v = generation;
    if (!m || !w || adding) return;
    const key = JSON.stringify([m.scenario_id,m.epoch_utc,w.start_s,w.end_s]);
    if (scenarioTraces.some(t => t.key === key)) {
      el("truth-notice").textContent = "같은 물리 시나리오와 구간의 Truth가 이미 있습니다.";
      return;
    }
    adding = true; el("add").disabled = true;
    try {
      const data = await truth(m,w);
      if (v !== generation) return;
      scenarioTraces.push({key,label:`${m.label} · 창 ${w.id} · ${m.epoch_utc || m.id}`,data});
      draw();
      el("truth").scrollIntoView({block:"center"});
    } catch (e) { if (v === generation) el("truth-notice").textContent = e.message; }
    finally {
      if (v === generation) { adding = false; el("add").disabled = !win(); }
    }
  }
  function color(index) {
    // Spread condition colours across the hue circle, keeping IDs stable across charts.
    const prop = "--exp-color-" + index;
    el("panel").parentElement.style.setProperty(prop, `hsl(${Math.round((index * 137.5 + 195) % 360)} 62% var(--exp-luminance))`);
    return prop;
  }
  function line(label,color,times,values,extra = {}) {
    return {label,color,times,values,...extra};
  }
  function plot(canvas, lines, clock = {}) {
    if (!lines.length) { pixelCanvas(canvas); return; }
    const min = clock.xRange?.[0] ?? Math.min(...lines.map(s => s.times[0]));
    const max = clock.xRange?.[1] ?? Math.max(...lines.map(s => s.times.at(-1)));
    const series = {t_s:[min,(min+max)/2,max]};
    const styles = lines.map((s,i) => {
      const key = "series" + i;
      series[key] = s.values;
      return {key,color:s.color,times:s.times,wrap:s.wrap,dashed:s.dashed,axis:s.axis};
    });
    return drawTrace(canvas,series,styles,clock);
  }
  function legend(s,i,removable = false) {
    const swatch = `<i class="exp-swatch${s.dashed ? " exp-dashed" : ""}" style="--series-color:var(${s.color})"></i>`;
    return removable ? `<button type="button" data-remove="${i}" title="비교에서 제거">${swatch}${esc(s.label)} ×</button>` :
      `<span>${swatch}${esc(s.label)}</span>`;
  }
  function showValues(lines,component,errorTitle,overlay) {
    const time = focusData.sampleTime;
    const format = n => Number.isFinite(n) ? valueFormat.format(n) : "—";
    const kind = component[1];
    const unit = kind === "q" ? "" : kind === "rpy" ? "°" : gyroKind(kind) ? "°/s" : "µT";
    const rows = lines.map(s => {
      const i = closestIndex(s.times,time);
      const index = Math.abs(s.times[i]-time) < 1e-8 ? i : -1;
      const error = errorTitle ? `<td>${format(s.errors?.[index])}</td>` : "";
      const suffix = overlay && Number.isFinite(s.values[index]) ? (s === overlay ? "°" : unit) : "";
      return `<tr><th scope="row">${esc(s.label)}</th><td>${format(s.values[index])}${suffix ? " " + suffix : ""}</td>${error}</tr>`;
    });
    el("sample-time").min = focusData.xRange[0];
    el("sample-time").max = focusData.xRange[1];
    el("sample-time").value = time;
    el("sample-label").textContent = format(time) + "초";
    el("value-label").textContent = overlay ? "선택 시각의 값" : componentTitle(component);
    el("value-error").hidden = !errorTitle;
    el("value-error").textContent = errorTitle;
    el("values").innerHTML = rows.join("");
  }
  function attitudeValues(data,kind,idx,estimate = false) {
    const rows = kind === "rpy" ? (estimate ? data.estimate_rpy_deg : data.truth_rpy_deg) : (estimate ? data.q_est_wxyz : data.q_true_wxyz);
    return rows?.map(row => row?.[idx] ?? null) ?? [];
  }
  function attitudeLines([label,kind,idx]) {
    const wrap = label === "Roll" || label === "Yaw";
    const {reference,traces} = focusData;
    const values = kind === "rpy" ? focusData.attitudeTruth[idx]?.values : attitudeValues(reference,kind,idx);
    const truthLine = values?.some(Number.isFinite)
      ? line(`참자세 ${kind === "q" ? "Quaternion " : ""}${label} (Truth)`,"--ink",reference.time_s,values,{dashed:true,wrap}) : null;
    const lines = traces.map(({id,data}) => {
      const index = record.conditions.findIndex(c => c.id === id);
      return line(record.conditions[index].label,color(index),data.time_s,attitudeValues(data,kind,idx,true),
                  {wrap,errors:data.attitude_error_deg});
    });
    return {lines,truthLine,errorTitle:"자세 오차 (°)",grid:reference.time_s};
  }
  function axisErrors(measurement,truth) {
    return measurement.times.map((t,i) => {
      const j = truth.times[i] === t ? i : closestIndex(truth.times,t);
      if (Math.abs(truth.times[j]-t) >= 1e-8 || !Number.isFinite(measurement.values[i]) || !Number.isFinite(truth.values[j])) return null;
      return measurement.values[i]-truth.values[j];
    });
  }
  function gyroLines([label,kind,idx,frame]) {
    const gyro = focusData.gyro;
    if (gyro.chart?.kind === kind && gyro.chart.idx === idx && gyro.chart.frame === frame) return gyro.chart;
    const rate = kind === "rate", euler = frame === "rpy", lines = [], unavailable = [], missingFrame = [];
    const source = euler ? gyro.source?.rpy : gyro.source;
    if (euler && gyro.source && !source) missingFrame.push("원본 자이로");
    const grid = source?.gyro_time_s;
    const degrees = rows => rows.map(row => Number.isFinite(row?.[idx]) ? row[idx] * (180/Math.PI) : null);
    const truth = rate ? source?.gyro_true_rad_s : source?.bias_true_rad_s;
    const truthLabel = rate ? (euler ? "참 " + label + " 변화율 (Truth)" : "참각속도 (Truth)") : "센서 물리 바이어스 (Truth)";
    const truthValues = truth && degrees(truth);
    const truthLine = truthValues?.some(Number.isFinite) ? line(truthLabel,
      "--ink",grid,truthValues,{dashed:true}) : null;
    if (rate && source?.gyro_raw_rad_s?.length) {
      lines.push(line(euler ? "원시 자이로 환산" : "원시 자이로","--muted",grid,degrees(source.gyro_raw_rad_s)));
    }
    for (const [id,method] of gyro.methods) {
      const index = record.conditions.findIndex(c => c.id === id), name = record.conditions[index].label;
      const data = euler ? method.rpy : method;
      if (!data) { missingFrame.push(name); continue; }
      const rows = rate ? data.rate_est_rad_s : data.bias_est_rad_s;
      if (!rows?.length) {
        unavailable.push(name);
        continue;
      }
      const times = rate ? data.gyro_time_s : data.bias_time_s;
      const estimate = line(name,color(index),times,degrees(rows));
      if (rate && truthLine) estimate.errors = axisErrors(estimate,truthLine);
      lines.push(estimate);
    }
    const errorTitle = euler ? label + " 변화율 오차 (추정 − 참값, °/s)" : "축별 오차 (추정 − 참값, °/s)";
    const chart = {kind,idx,frame,lines,truthLine,unavailable,missingFrame,errorTitle:rate && truthLine ? errorTitle : "",
      grid:rate ? grid || lines[0]?.times : lines[0]?.times || truthLine?.times};
    gyro.chart = chart;
    return chart;
  }
  function magLines([,kind,idx,frame]) {
    const mag = focusData.mag;
    if (mag.chart?.kind === kind && mag.chart.idx === idx && mag.chart.frame === frame) return mag.chart;
    const field = kind === "magField", physical = kind === "magBias";
    const atFrame = data => frame === "inertial" ? data?.inertial : data;
    const axis = rows => rows.map(row => row?.[idx] ?? null);
    const source = atFrame(mag.source);
    const times = source?.mag_time_s;
    const truthRows = physical ? source?.bias_true_uT : source?.mag_true_uT;
    let truthValues = truthRows && axis(truthRows);
    let truthLabel = physical ? "자력계 물리 바이어스 (Truth)" : "참자기장 (Truth)";
    if (kind === "magCorrection") {
      truthLabel = "이상적 보정량 (원시 − 참자기장)";
      truthValues = truthValues?.map((value,i) => {
        const raw = source.mag_raw_uT?.[i]?.[idx];
        return Number.isFinite(value) && Number.isFinite(raw) ? raw - value : null;
      });
    }
    const truthLine = truthValues?.some(Number.isFinite)
      ? line(truthLabel,"--ink",times,truthValues,{dashed:true}) : null;
    const lines = [], unavailable = [];
    if (field && source?.mag_raw_uT?.length) lines.push(line("원시 자력계","--muted",times,axis(source.mag_raw_uT)));
    if (!physical) {
      for (const [id,method] of mag.methods) {
        const index = record.conditions.findIndex(c => c.id === id), name = record.conditions[index].label;
        const data = atFrame(method);
        const rows = field ? data?.mag_used_uT : data?.mag_correction_uT;
        if (rows?.length) {
          lines.push(line(name,color(index),field ? data.mag_time_s : data.correction_time_s,axis(rows)));
        } else {
          unavailable.push(name);
        }
      }
      if (truthLine) for (const s of lines) s.errors = axisErrors(s,truthLine);
    }
    mag.chart = {kind,idx,frame,lines,truthLine,unavailable,grid:lines[0]?.times ?? times,
      errorTitle:!truthLine || physical ? "" : field ? "축별 자기장 오차 (측정·필터 입력 − 참값, µT)" : "보정량 오차 (NN − 이상적 보정량, µT)"};
    return mag.chart;
  }
  function truthOverlays([,kind,idx],truthLine,pending) {
    const toggle = el("show-truth"), picker = el("attitude-overlay");
    toggle.disabled = !truthLine;
    el("matching-label").textContent = truthLine?.label ?? (pending ? "성분 참값 확인 중…" : "이 성분의 참값 없음");
    for (const [i,truth] of focusData.attitudeTruth.entries()) {
      const opt = picker.options[i + 1];
      opt.disabled = !truth || (kind === "rpy" && idx === i);
      if (opt.disabled && opt.selected) picker.value = "none";
    }
    picker.disabled = !Array.from(picker.options).slice(1).some(o => !o.disabled);
    const selectedTruth = focusData.attitudeTruth[picker.selectedIndex - 1];
    const rightAxis = kind !== "rpy";
    const overlay = selectedTruth && {...selectedTruth,axis:rightAxis ? "right" : "left",axisLabel:angles[picker.selectedIndex - 1] + " (°)",
      label:`${selectedTruth.label} (°${rightAxis ? ", 오른쪽 축" : ""})`};
    return {matching:toggle.checked ? truthLine : null,overlay};
  }
  function drawFocus(component) {
    const [,kind,,frame] = component, type = sensorType(kind), gyro = type === "gyro", euler = frame === "rpy";
    focusData.kind = kind;
    focusData.frame = frame;
    const chart = type === "mag" ? magLines(component) : gyro ? gyroLines(component) : attitudeLines(component);
    const {lines,truthLine,grid,errorTitle,unavailable,missingFrame} = chart;
    const title = componentTitle(component);
    const {matching,overlay} = truthOverlays(component,truthLine,focusData[type]?.pending);
    const rightAxis = overlay?.axis === "right";
    const display = [matching,...lines,overlay].filter(Boolean);
    const plotted = [...lines,matching,overlay].filter(Boolean);
    const errors = lines.filter(s => s.errors).map(s => line(s.label,s.color,s.times,s.errors));
    el("legend").innerHTML = display.map((s,i) => legend(s,i)).join("");
    el("attitude-label").textContent = title;
    el("y-label").textContent = title + (rightAxis ? " 왼쪽 축" : " 세로축");
    const rightScale = el("right-label").parentElement;
    rightScale.disabled = rightScale.hidden = !rightAxis;
    el("error-label").textContent = type === "mag" ? "축별 오차 세로축 (µT)" : gyro ? "축별 오차 세로축 (°/s)" : "오차 세로축 (°)";
    el("error-label").parentElement.disabled = el("error-label").parentElement.hidden = !errorTitle;
    el("error-block").hidden = !errorTitle;
    el("error-heading").textContent = errorTitle;
    el("attitude").hidden = !display.length;
    focusData.cursorGrid = grid?.length ? grid : overlay?.times;
    focusData.truthGrid = matching?.times ?? overlay?.times;
    const clock = {shadeUntil:focusData.start,shadeLabel:"시작 전",xRange:focusData.xRange,cursorTime:focusData.sampleTime,
      reserveRightAxis:internals?.open};
    internals?.sync(clock.xRange,clock.cursorTime);
    focusData.layouts = {
      attitude: plot(el("attitude"),plotted,{...clock,yRange:focusData.yRange,
        rightYRange:focusData.rightRange,rightAxisLabel:overlay?.axisLabel}),
      error: errorTitle ? plot(el("error"),errors,{...clock,yRange:focusData.errorRange}) : null
    };
    el("sample-time").step = (gyro && !euler) || !Number.isInteger(focusData.xRange[0]) ? "any" : "1";
    showValues(display,component,errorTitle,overlay);
    const notes = [];
    const {reference,windowLabel,sourceNote} = focusData;
    let origin = `${sourceNote} · ${reference.source_samples ?? reference.time_s.length}개 표본`;
    if (type === "mag") {
      const data = focusData.mag;
      const source = frame === "inertial" ? data.source?.inertial : data.source;
      origin = source ? `자력계 · ${valueFormat.format(source.mag_time_s.length)}개 표본` : "자력계 시계열";
      if (kind === "magField") notes.push("원시 측정값과 각 필터의 자기장 입력을 같은 시각의 참자기장과 비교합니다.");
      if (kind === "magBias") {
        notes.push("센서 생성 모델의 3축 가산 바이어스 참값입니다. MEKF와 Split은 자력계 바이어스를 별도 상태로 추정하지 않습니다.");
        if (source && !truthLine) notes.push("이 창의 물리 바이어스 참값을 확인할 수 없습니다.");
      }
      if (kind === "magCorrection") {
        notes.push("Mag NN 보정량은 보정이 적용된 시각의 원시 측정값 − 필터 입력입니다. 이상적 보정량은 같은 시각의 원시 측정값 − 참자기장입니다.");
        if (!focusData.traces.length) notes.push("Mag NN을 사용한 기법을 선택하세요.");
      }
      if (frame === "inertial") notes.push(kind === "magBias" ? "바이어스 참값을 같은 시각의 참자세로 관성계에 회전했습니다."
        : kind === "magCorrection" ? "이상적 보정량은 참자세로, 각 기법의 보정량은 해당 기법의 추정 자세로 관성계에 회전했습니다."
        : "원시 측정값과 참값은 참자세로, 각 필터 입력은 해당 기법의 추정 자세로 관성계에 회전했습니다.");
      if (data.pending) notes.push("자력계 시계열을 불러오는 중…");
      if (unavailable.length) notes.push(unavailable.join(", ") + (kind === "magCorrection" ? " · Mag NN 적용 표본 없음" : " · 자기장 입력 표본 없음"));
      notes.push(...data.failures);
    } else if (gyro) {
      const data = focusData.gyro;
      const source = euler ? data.source?.rpy : data.source;
      origin = source ? `${euler ? "RPY 변환 · 1 Hz" : "원본 자이로"} · ${valueFormat.format(source.gyro_time_s.length)}개 표본` : "자이로 시계열";
      if (kind === "bias") notes.push("MEKF의 자이로 바이어스 상태를 표시합니다. 센서 NN을 쓴 MEKF에서는 보정 뒤 남은 바이어스의 추정값입니다.");
      else if (!euler) notes.push("각 기법이 자세 전파에 사용한 동체 각속도입니다.");
      if (euler) {
        const values = kind === "rate" ? "각속도 표본" : "바이어스 표본";
        const inputs = kind === "rate" ? "원시값과 참값" : "바이어스 참값";
        notes.push(`매 정수 초의 ${values}을 ZYX 오일러각 변화율로 환산합니다. ${inputs}에는 같은 시각의 참자세를, 추정값에는 관측 갱신 후의 추정 자세를 사용합니다. Pitch ±90°의 특이점에서는 선을 끊고 표에 —를 표시합니다.`);
      }
      if (data.pending) notes.push("선택한 기법의 자이로 시계열을 불러오는 중…");
      if (kind === "bias" && source && !truthLine) notes.push("이 시간창의 물리 바이어스 참값을 확인할 수 없습니다.");
      if (unavailable.length) notes.push(unavailable.join(", ") + (kind === "bias" ? " · 바이어스 추정 상태 없음" : " · 각속도 표본 없음"));
      if (missingFrame.length) notes.push(missingFrame.join(", ") + " · RPY 변환 표본 없음");
      notes.push(...data.failures);
    }
    if (!display.length && !focusData[type]?.pending) notes.push("표시할 시계열이 없습니다.");
    el("notice").textContent = windowLabel + " · " + origin;
    el("sample-hint").textContent = !type && focusData.sampled
      ? "이 긴 시간창은 일부 표본을 표시합니다. 선택한 초의 표본이 없는 시계열은 —로 표시합니다."
      : "그래프를 클릭하거나 경과 초를 입력하세요. 해당 시각에 표본이 없으면 —로 표시합니다.";
    el("gyro-note").textContent = notes.join(" ");
    el("error-note").textContent = errors.length ? (focusData.start ? "음영은 이 창의 공통 추적 시작 전 구간입니다." : "모든 추정선에 같은 창 시작 시각을 적용했습니다.") : "완료된 기법을 선택하면 오차가 표시됩니다.";
  }
  function draw() {
    if (!el("component") || !record || !scenarioTraces) return;
    if (focusData) drawFocus(components[Number(el("component").value)]);
    const [label,kind,idx] = components[Number(el("truth-component").value)];
    const wrap = label === "Roll" || label === "Yaw";
    const utc = el("time").value === "utc";
    const invalidUTC = scenarioTraces.some(s => !Number.isFinite(Date.parse(s.data.epoch_utc)) || !Number.isFinite(s.data.start_s));
    const truths = scenarioTraces.map((t,i) => {
      const times = t.data.time_s;
      const offset = utc && !invalidUTC ? Date.parse(t.data.epoch_utc)/1000 + t.data.start_s : 0;
      return line(t.label,color(i),offset ? times.map(x => x+offset) : times,attitudeValues(t.data,kind,idx),{wrap});
    });
    el("truth-legend").innerHTML = truths.map((s,i) => legend(s,i,true)).join("");
    el("truth").hidden = !truths.length || (utc && invalidUTC);
    if (utc && invalidUTC) { el("truth-notice").textContent = "선택한 창에 시작 UTC 기록이 없습니다. 경과 초를 선택하세요."; return; }
    el("truth-notice").textContent = truths.length ? `${kind === "q" ? "Quaternion " : ""}${label}${kind === "rpy" ? " (°)" : ""} · ${utc ? "UTC" : "창 시작 후 경과 초"}` : "";
    if (truths.length) plot(el("truth"),truths,utc ? {epochMs:0,mode:"utc"} : {});
  }
  window.addEventListener("themechange",() => { if (observer) draw(); });
  return {mount,leave,selectWindow};
})();
