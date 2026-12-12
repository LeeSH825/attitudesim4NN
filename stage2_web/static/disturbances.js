"use strict";

window.Disturbances = (function disturbanceControls(replay, radioGroup = "dist") {
  const kinds = {bias_step:"바이어스 계단", bias_drift:"바이어스 드리프트", external_field:"외부 자기장",
    spike:"스파이크", noise_burst:"잡음 증가", stuck:"출력 고착", saturation:"포화"};
  const sensors = {gyro:"자이로", mag:"자력계"};
  const init = {allow:"허용", clear:"비움"};
  const inject = {before_response:"센서 응답 앞", output:"출력에 직접 더함"};
  const axes = {x:"X", y:"Y", z:"Z", xyz:"세 축 모두", vector:"본체 방향 벡터"};
  const shapes = {rectangle:"사각형", triangle:"삼각형"};
  const shapeChoices = {rectangle:"사각형 (켜진 동안 같은 크기)", triangle:"삼각형 (앞 절반 오름 · 뒤 절반 내림)"};
  // 무작위 생성기의 자세 구간별 시간당 발생 수. 자료의 자세 설정에 없는 자세의 칸은 0으로 잠근다.
  // 열린 칸이 모두 같으면 rate_per_hour 하나로 보낸다(예전 설정과 같음).
  const attitudeKinds = {sun:"평소 자세 중", slew:"회전 중", station:"지상국 지향 중"};
  const spreadAxes = ["x","y","z"];
  const magnitudeKeys = {bias_step:"magnitude", bias_drift:"rate", spike:"magnitude", noise_burst:"factor", saturation:"limit"};
  const magnitudeNames = {magnitude:"크기", rate:"증가율", factor:"잡음 배율", limit:"포화 한계", magnitude_uT:"자기장 크기"};
  const factorMax = 100;
  const root = replay ? () => replay.host.firstElementChild : () => document.getElementById("dist-editor");
  const replayChoice = () => root()?.querySelector("[data-replay-choice]:checked")?.value;
  const enabled = () => replay ? replayChoice() === "include" : Boolean(root()?.querySelector("[data-enable]").checked);
  const list = (host, selector) => [...host.querySelectorAll(selector)];
  const val = (host, key) => host.querySelector(`[data-key="${key}"]`)?.value || "";
  const displayUnit = unit => ({"deg/s":"°/s", "deg/s/h":"°/s/h", uT:"µT", "uT/h":"µT/h", ratio:"배"})[unit] ?? "";
  const numberText = value => Number.isFinite(value) ? String(Number(value.toPrecision(9))) : "—";
  const post = body => api("/api/disturbances/preview", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
  function unitFor(kind, sensor) {
    if (kind === "stuck") return null;
    if (kind === "noise_burst") return "ratio";
    const fieldUnit = sensor === "gyro" ? "deg/s" : "uT";
    return kind === "bias_drift" ? fieldUnit + "/h" : fieldUnit;
  }
  function pick(key, label, choices, current) {
    return `<label class="field"><span>${esc(label)}</span><select data-key="${key}"><option value="">선택하세요</option>${
      Object.entries(choices).map(([k,v]) => `<option value="${esc(k)}"${k === current ? " selected" : ""}>${esc(v)}</option>`).join("")}</select></label>`;
  }
  function numeric(key, label, data, placeholder="") {
    return `<label class="field"><span>${esc(label)}</span><input data-key="${key}" type="number" step="any"
      placeholder="${esc(placeholder)}" value="${esc(data[key] ?? "")}"></label>`;
  }
  function xyz(key, label, data) {
    return ["x","y","z"].map(axis => numeric(`${key}_${axis}`, `${label} ${axis.toUpperCase()}`, data)).join("");
  }
  function radio(name, title, opts, help) {
    return `<fieldset data-policy="${name}"><legend>${title}</legend>${Object.entries(opts).map(([k,v]) =>
      `<label><input type="radio" name="${radioGroup}-${name}" value="${k}"> ${v}</label>`).join("")}<p class="hint">${help}</p></fieldset>`;
  }
  function policy(name) {
    return root().querySelector(`[data-policy="${name}"] input:checked`)?.value;
  }
  function html() {
    const group = (key, title, action) => `<section><div class="section-bar"><h4>${title}</h4>
      <button type="button" class="mini-button" data-add="${key}">${action}</button></div>
      <table class="dist-edit-table"><tbody data-group="${key}"></tbody></table></section>`;
    const choice = replay ? `<fieldset><legend>센서 교란 넣기</legend>
      <label><input type="radio" name="${radioGroup}-choice" value="none" data-replay-choice> 넣지 않음</label>
      <label><input type="radio" name="${radioGroup}-choice" value="include" data-replay-choice> 넣음</label></fieldset>` :
      '<h3>센서 교란</h3><label><input type="checkbox" data-enable> 센서 교란 넣기</label>';
    return `<section class="form-section dist"${replay ? "" : ' id="dist-editor"'}>${choice}<div data-content hidden>
      ${radio("init_window", "창의 초기화 구간", init, "허용하면 저장 창의 첫 60초에도 적용합니다. 비움은 필터가 초기화에 사용하는 표본을 보존합니다.")}
      <div data-injection hidden>${radio("field_injection","외부 자기장 주입 위치", inject, "센서 응답 앞에서는 본체 교란 자기장이 축별 보정·온도·비선형 응답을 거칩니다.")}</div>
      ${group("manual","직접 지정","교란 행 추가")}${group("random","무작위","생성기 추가")}
      <button type="button" class="button secondary" data-preview>교란 미리보기</button>
      <p role="alert" data-error class="error"></p><div data-preview-area></div></div></section>`;
  }
  function profiles(sensor) {
    if (replay) {
      const {profile} = replay.context();
      return profile ? {[profile]:profile} : {};
    }
    const names = sensorChannelChoices(selectedSensorChannels()).filter(([s]) => s === sensor).map(([,choice]) => choice.profile);
    return names.length ? Object.fromEntries([["*","이 센서의 모든 프로파일"], ...names.map(n => [n,n])]) : {};
  }
  // 열린 자세 구간 칸. 태양 지향·지구 지향에 지상국 고도각 지향을 켠 자료만 세 칸이 열린다.
  // 그 밖의 자세(예약 지향, 반작용휠 포함)와 GRACE-FO 합성(측정 자세 그대로)은 «평소 자세 중» 칸만 열린다.
  // 서버도 같은 규칙으로 잠긴 칸을 검사한다.
  function openAttitudes() {
    if (replay) return ["sun"];
    const mode = document.getElementById("attitude-mode")?.value;
    const station = Boolean(document.getElementById("station-visibility-enabled")?.checked);
    return ["sun_pointing","earth_pointing"].includes(mode) && station ? ["sun","slew","station"] : ["sun"];
  }
  function rateField(k, label, data, open) {
    const locked = !open.includes(k);
    return `<label class="field"><span>${esc(label)} 시간당 평균 발생 수 (≥ 0)</span><input data-key="rate_${k}" type="number"
      step="any" value="${esc(locked ? 0 : data[`rate_${k}`] ?? "")}"${locked ? ' disabled title="이 자료의 자세 설정에 없는 자세라 0으로 잠겨 있습니다."' : ""}></label>`;
  }
  function refreshAttitudeLocks() {
    const open = openAttitudes();
    for (const input of list(root(),'[data-group="random"] [data-key^="rate_"]')) {
      const locked = !open.includes(input.dataset.key.slice(5));
      if (locked) input.value = "0";
      input.disabled = locked;
      if (locked) input.title = "이 자료의 자세 설정에 없는 자세라 0으로 잠겨 있습니다.";
      else input.removeAttribute("title");
    }
  }
  function drawRow(row, data) {
    const random = row.closest("[data-group]").dataset.group === "random";
    const {kind,sensor} = data;
    let fields = pick("kind","종류",kinds,kind);
    if (kind) fields += pick("sensor","센서",kind === "external_field" ? {mag:sensors.mag} : sensors,sensor);
    if (sensor) fields += pick("profile","프로파일",profiles(sensor),data.profile);
    if (kind && sensor) {
      const range = (key, title, hint) => numeric(`${key}_lo`, `${title} 최솟값 ${hint}`, data) +
        numeric(`${key}_hi`, `${title} 최댓값 ${hint}`, data);
      if (random) {
        const open = openAttitudes();
        fields += Object.entries(attitudeKinds).map(([k,label]) => rateField(k,label,data,open)).join("");
        fields += `<p class="hint">태양 지향 또는 지구 지향에 지상국 고도각 지향을 켠 자료는 세 칸이 모두 열리고, 그 밖의 자세(예약 지향, 반작용휠 포함)와 GRACE-FO 합성은 «평소 자세 중» 칸만 열립니다. 잠긴 칸은 0입니다. 열린 칸이 모두 같으면 임무 전체에 한 발생률로 놓고, 열린 칸이 «평소 자세 중» 하나면 그 값이 임무 전체에 적용됩니다. 열린 칸이 서로 다르면 참값을 만들 때 정해지는 자세 구간(평소 자세 중 · 지상국 쪽으로 또는 평소 자세 쪽으로 회전 중 · 지상국 지향 중)마다 그 칸의 발생률로 개수를 뽑고 그 구간 안에 놓습니다. 0인 칸의 자세 구간에서는 생기지 않으며, 하나 이상은 0보다 커야 합니다. 자세 구간은 자료를 만들 때 정해져 미리보기에 없습니다.</p>`;
      }
      if (kind === "spike") {
        fields += random ? range("length_samples","길이","(표본, 정수 ≥ 1)") :
          numeric("time_s","임무 시각 (s, 0 이상·임무 끝 미만)",data) + numeric("length_samples","길이 (표본, 정수 ≥ 1)",data);
      } else if (random) {
        fields += range("duration_s","지속시간","(s, > 0)");
      } else {
        fields += numeric("start_s","시작 임무 시각 (s, 0 이상·임무 끝 미만)",data);
        fields += pick("end_mode","지속 방식",{finite:"지속시간 지정", end:"임무 끝까지"},data.end_mode);
        if (data.end_mode === "finite") fields += numeric("duration_s","지속시간 (s, > 0)",data);
      }
      let key = magnitudeKeys[kind];
      if (kind === "external_field") {
        if (random) fields += pick("field_mode","본체 자기장 지정",{vector:"고정 벡터",direction:"방향과 크기 범위"},data.field_mode);
        if (!random || data.field_mode === "vector") fields += xyz("vector","자기장 (µT)",data);
        if (random && data.field_mode === "direction") {
          fields += pick("direction","자기장 방향",{...axes, random_direction:"무작위 방향"},data.direction);
          if (data.direction === "vector") fields += xyz("direction","방향 성분",data);
          if (data.direction === "random_direction") {
            // 처음 열면 세 값이 같다(1 = 표준정규 그대로, 모든 방향 균등). 같은 값이면 무엇이든 결과가 같다.
            fields += spreadAxes.map(axis => numeric(`spread_${axis}`,`방향 퍼짐 ${axis.toUpperCase()} (≥ 0)`,
              {[`spread_${axis}`]: data[`spread_${axis}`] ?? 1})).join("");
            fields += `<p class="hint">방향은 표준정규 세 값에 축별 퍼짐을 곱한 뒤 길이 1로 맞춥니다. 세 값이 같으면 모든 방향이 고르게 나오고, 0인 축의 성분은 정확히 0입니다. 축은 «센서 응답 앞»이면 본체 좌표의 X·Y·Z, «출력에 직접 더함»이면 자력계 출력의 X·Y·Z입니다.</p>`;
          }
          key = "magnitude_uT";
        }
        fields += pick("pulse","주기 펄스",{continuous:"연속", pulse:"주기적으로 켜짐"},data.pulse);
        if (data.pulse === "pulse")
          fields += numeric("period_s","주기 (s, > 0)",data) + numeric("duty","켜짐 비율 (0 초과 1 이하)",data);
        fields += pick("shape","모양",shapeChoices,data.shape);
      } else if (kind !== "noise_burst") {
        fields += pick("axis","축",random ? {...axes, random_axis:"무작위 단일 축", random_direction:"무작위 방향"} : axes,data.axis);
        if (data.axis === "vector") fields += xyz("axis","방향 성분",data);
      }
      if (key) {
        const unit = displayUnit(unitFor(kind,sensor));
        const bounds = key === "factor" ? `1 초과 ${factorMax} 이하` : key === "limit" ? "> 0" : "유한한 수";
        const note = `(${unit}, ${bounds})`;
        fields += random ? range(key,magnitudeNames[key],note) : numeric(key,`${magnitudeNames[key]} ${note}`,data);
      }
      if (kind === "bias_drift") fields += pick("after","드리프트 종료 후",{hold:"유지",zero:"0으로 복귀"},data.after);
    }
    row.innerHTML = `<td><div class="dist-row-fields">${fields}</div></td><td>
      <button type="button" class="mini-button" data-dist-remove>삭제</button></td>`;
  }
  function values(row) {
    return Object.fromEntries(list(row,"[data-key]").map(input => [input.dataset.key,input.value]));
  }
  function refreshPolicies() {
    const field = list(root(),'[data-key="kind"]').some(el => el.value === "external_field");
    root().querySelector("[data-injection]").hidden = !field;
    if (!field) list(root(),'[data-policy="field_injection"] input').forEach(r => { r.checked = false; });
  }
  function notice(message) {
    if (!enabled()) return;
    const box = root();
    list(box, "[data-row-error]").forEach(el => el.remove());
    box.querySelector("[data-error]").textContent = message;
    const row = /^(직접 지정|무작위) (\d+)행/.exec(message);
    if (row) {
      const group = row[1] === "직접 지정" ? "manual" : "random";
      const cell = box.querySelector(`[data-group="${group}"] tr:nth-child(${Number(row[2])}) td`);
      if (cell) {
        const label = document.createElement("p");
        label.dataset.rowError = "";
        label.className = "error";
        label.textContent = message;
        cell.append(label);
      }
    }
  }
  function reject(field, message) {
    notice(message);
    if (field) revealField(field);
    throw new Error(message);
  }
  function readRow(row, duration, stage) {
    const field = k => row.querySelector(`[data-key="${k}"]`);
    const fail = (k,msg) => reject(field(k),msg);
    function choose(k) {
      if (!val(row,k)) fail(k,`${field(k)?.closest("label").querySelector("span").textContent || k} 항목을 고르세요.`);
      return val(row,k);
    }
    function num(k) {
      const value = Number(val(row,k));
      if (!val(row,k) || !Number.isFinite(value)) fail(k,`${field(k)?.closest("label").querySelector("span").textContent || k}에 유한한 수를 입력하세요.`);
      return value;
    }
    function range(k, low, inclusive=false, integer=false) {
      const v = random ? [num(k+"_lo"),num(k+"_hi")] : [num(k)];
      if (v.some(n => (inclusive ? n < low : n <= low) || (integer && !Number.isSafeInteger(n))) || v[0] > v.at(-1))
        fail(random ? k+"_lo" : k,"입력한 값의 허용 범위와 최솟값·최댓값 순서를 확인하세요.");
      return random ? v : v[0];
    }
    function vector(k, direction) {
      const v = ["x","y","z"].map(a => num(k+"_"+a));
      if (direction && v.every(n => n === 0)) fail(k+"_x","방향 벡터에는 0이 아닌 성분이 하나 이상 필요합니다.");
      return v;
    }
    const kind = choose("kind"), sensor = choose("sensor"), profile = choose("profile");
    const random = row.closest("[data-group]").dataset.group === "random";
    const result = {kind,sensor,profile};
    const unit = unitFor(kind,sensor);
    if (unit) result.unit = unit;
    const targets = stage.sensors ? sensorChannelChoices(stage.sensors).filter(([s]) => s === sensor).map(([,s]) => s.profile) : stage.profiles;
    if (!targets?.length || (profile !== "*" && !targets.includes(profile))) fail("profile","선택한 센서가 생성하는 프로파일을 고르세요.");
    if (random) {
      const open = openAttitudes();
      // 잠긴 칸은 0이다(화면에도 0으로 보인다).
      const rates = Object.fromEntries(Object.keys(attitudeKinds).map(k => [k, open.includes(k) ? num(`rate_${k}`) : 0]));
      for (const [k,v] of Object.entries(rates)) if (v < 0) fail(`rate_${k}`,"자세 구간별 시간당 평균 발생 수는 0 이상이어야 합니다.");
      const values = open.map(k => rates[k]);
      if (values.every(v => v === 0)) fail(`rate_${open[0]}`,"자세 구간별 시간당 평균 발생 수 중 하나 이상은 0보다 커야 합니다.");
      // 열린 칸이 모두 같으면 예전처럼 한 값만 보낸다. 열린 칸이 하나면 그 값이 임무 전체의 발생률이다.
      if (values.every(v => v === values[0])) result.rate_per_hour = values[0];
      else result.rate_per_hour_by_attitude = rates;
    } else {
      const t = kind === "spike" ? "time_s" : "start_s";
      result[t] = num(t);
      if (result[t] < 0 || result[t] >= duration) fail(t,"임무 시각은 0 이상이고 임무 길이 미만이어야 합니다.");
    }
    if (kind === "spike") {
      result.length_samples = range("length_samples",1,true,true);
    } else {
      result.duration_s = !random && choose("end_mode") === "end" ? null : range("duration_s",0);
      if (!random && result.duration_s !== null && result.start_s + result.duration_s > duration)
        fail("duration_s","임무 끝까지 적용하려면 지속 방식에서 임무 끝까지를 고르세요.");
    }
    let key = magnitudeKeys[kind];
    if (kind === "external_field") {
      if (!random || choose("field_mode") === "vector") result.vector = vector("vector",false);
      else {
        result.direction = choose("direction") === "vector" ? vector("direction",true) : val(row,"direction");
        if (result.direction === "random_direction") {
          const spread = spreadAxes.map(axis => num(`spread_${axis}`));
          if (spread.some(v => v < 0)) fail("spread_x","방향 퍼짐은 0 이상이어야 합니다.");
          if (spread.every(v => v === 0)) fail("spread_x","방향 퍼짐이 모두 0이면 방향을 정할 수 없습니다.");
          // 세 값이 같으면 모든 방향 균등이다. 예전 설정처럼 항목을 보내지 않는다.
          if (!spread.every(v => v === spread[0])) result.direction_spread = spread;
        }
        key = "magnitude_uT";
      }
      if (choose("pulse") === "pulse") {
        result.period_s = num("period_s");
        result.duty = num("duty");
        if (result.period_s <= 0 || result.duty <= 0 || result.duty > 1) fail("period_s","주기는 양수, 켜짐 비율은 0 초과 1 이하여야 합니다.");
      }
      // 사각형은 항목 없이 보낸다(예전 설정과 같은 기록). 삼각형만 shape를 넣는다.
      if (choose("shape") === "triangle") {
        if (result.duration_s === null && result.period_s === undefined) fail("shape","삼각형 모양에는 지속시간 또는 주기 펄스를 지정하세요.");
        result.shape = "triangle";
      }
    } else if (kind !== "noise_burst") {
      result.axis = choose("axis") === "vector" ? vector("axis",true) : val(row,"axis");
    }
    if (key) {
      result[key] = range(key, key === "factor" ? 1 : key === "limit" ? 0 : -Infinity);
      if (key === "factor" && (random ? result[key][1] : result[key]) > factorMax) fail(random ? key+"_hi" : key,"잡음 배율의 상한을 확인하세요.");
    }
    if (kind === "bias_drift") result.after = choose("after");
    return result;
  }
  function settingsFor(duration, stage) {
    notice("");
    refreshAttitudeLocks();
    const settings = {version:1,init_window:policy("init_window")};
    if (!settings.init_window) reject(root().querySelector('[data-policy="init_window"] input'),"초기화 구간 정책을 고르세요");
    if (!root().querySelector("[data-injection]").hidden) {
      settings.field_injection = policy("field_injection");
      if (!settings.field_injection) reject(root().querySelector('[data-policy="field_injection"] input'),"외부 자기장 주입 위치를 고르세요");
    }
    for (const source of ["manual","random"]) {
      settings[source] = list(root(),`[data-group="${source}"] tr`).map(row => readRow(row,duration,stage));
    }
    if (!settings.manual.length && !settings.random.length)
      reject(root().querySelector("[data-add]"),"교란을 하나 이상 넣거나 센서 교란을 끄세요");
    return settings;
  }
  function attach(cfg) {
    if (!enabled()) {
      if (cfg.stage3) delete cfg.stage3.disturbances;
      return;
    }
    if (!cfg.stage3?.enabled) reject(root().querySelector("[data-enable]"),"교란을 넣으려면 생성할 센서를 선택하세요.");
    cfg.stage3.disturbances = settingsFor(cfg.duration_s,cfg.stage3);
  }
  function replayValue() {
    if (replayChoice() === "none") return "none";
    if (!enabled()) reject(root().querySelector("[data-replay-choice]"),"센서 교란 넣기에서 넣지 않음 또는 넣음을 고르세요");
    const {profile,source} = replay.context();
    if (!profile || !Number.isFinite(source?.duration_s)) reject(null,"원본 실측 묶음과 재생 프로파일을 선택하세요.");
    return settingsFor(source.duration_s,{profiles:[profile]});
  }
  function currentRequest() {
    if (replay) {
      const {source,...fields} = replay.context();
      return {replay:{source_id:source?.id,...fields,disturbances:replayValue()}};
    }
    return DatasetBatches.active() ? {batch:DatasetBatches.specification()} : {config:payload()};
  }
  function addRow(source,data={}) {
    const row = root().querySelector(`[data-group="${source}"]`).insertRow();
    drawRow(row,data);
    return row;
  }
  function updateProfileSelect(el) {
    const old = el.value;
    const names = profiles(val(el.closest("tr"),"sensor"));
    el.replaceChildren(new Option("선택하세요",""), ...Object.entries(names).map(([k,v]) => new Option(v,k)));
    el.value = Object.hasOwn(names,old) ? old : "";
  }
  function loadSettings(settings) {
    if (!settings) return;
    const box = root();
    box.querySelector("[data-enable]").checked = true;
    box.querySelector("[data-content]").hidden = false;
    for (const source of ["manual","random"]) {
      for (const item of settings[source] ?? []) {
        const data = {...item,end_mode:item.duration_s === null ? "end" : "finite",
          pulse:item.period_s == null ? "continuous" : "pulse",field_mode:item.vector ? "vector" : "direction",
          shape:item.shape ?? "rectangle"};
        // 한 칸 발생률은 열린 칸 모두에 같은 값으로 보인다(잠긴 칸은 drawRow가 0으로 둔다).
        if (source === "random") {
          const rates = item.rate_per_hour_by_attitude ?? Object.fromEntries(Object.keys(attitudeKinds).map(k => [k, item.rate_per_hour]));
          for (const k of Object.keys(attitudeKinds)) data[`rate_${k}`] = rates[k];
        }
        for (const [key,value] of Object.entries(item)) {
          if (!Array.isArray(value)) continue;
          if (key === "direction_spread") {
            spreadAxes.forEach((axis,i) => { data[`spread_${axis}`] = value[i]; });
          } else if (["vector","direction","axis"].includes(key)) {
            if (key !== "vector") data[key] = "vector";
            ["x","y","z"].forEach((v,i) => { data[key+"_"+v] = value[i]; });
          } else [data[key+"_lo"],data[key+"_hi"]] = value;
        }
        addRow(source,data);
      }
    }
    refreshPolicies();
    for (const key of ["init_window","field_injection"]) {
      const choice = list(box,`[data-policy="${key}"] input`).find(el => el.value === settings[key]);
      if (choice) choice.checked = true;
    }
  }
  function mount(settings) {
    const box = root();
    if (!box) return;
    loadSettings(settings);
    box.addEventListener("change", event => {
      const el = event.target;
      if (el.matches("[data-enable], [data-replay-choice]")) {
        box.querySelector("[data-content]").hidden = !enabled();
      }
      const key = el.dataset.key;
      if (["kind","sensor","axis","end_mode","field_mode","direction","pulse"].includes(key)) {
        const row = el.closest("tr"), data = values(row);
        if (key === "kind") drawRow(row,{kind:data.kind});
        else if (key === "sensor") drawRow(row,{kind:data.kind,sensor:data.sensor});
        else drawRow(row,data);
        row.querySelector(`[data-key="${key}"]`)?.focus();
        refreshPolicies();
      }
    });
    box.addEventListener("focusin", event => {
      if (event.target.dataset.key !== "profile") return;
      updateProfileSelect(event.target);
    });
    box.addEventListener("click", async event => {
      const button = event.target.closest("button");
      if (!button) return;
      if (button.dataset.add || button.hasAttribute("data-dist-remove")) {
        if (button.dataset.add) addRow(button.dataset.add).querySelector("select").focus();
        else button.closest("tr").remove();
        refreshPolicies();
        box.dispatchEvent(new Event("input",{bubbles:true}));
      }
      if (button.hasAttribute("data-preview")) {
        const host = box.querySelector("[data-preview-area]");
        button.disabled = true;
        try {
          const body = currentRequest();
          const result = await post(body);
          if (JSON.stringify(currentRequest()) === JSON.stringify(body)) renderPreview(host,result);
        } catch (error) { notice(error.message); }
        finally { button.disabled = false; }
      }
    });
  }
  function invalidate() {
    if (!enabled()) return;
    notice("");
    root().querySelector("[data-preview-area]").replaceChildren();
  }
  if (!replay) document.addEventListener("input", event => {
    if (event.target.closest("#editor, #batch-form")) invalidate();
  });
  // 지향 모드나 지상국 고도각 조건을 바꾸면 열린 칸이 바뀐다.
  if (!replay) document.addEventListener("change", event => {
    if (root() && event.target.matches("#attitude-mode, #station-visibility-enabled")) refreshAttitudeLocks();
  });
  const preview = async (host,body) => renderPreview(host, await post(body));
  async function confirmRequest(body) {
    const settings = body.replay?.disturbances ?? (body.config || body.batch?.base_config)?.stage3?.disturbances;
    if (!settings || settings === "none") return true;
    const data = await post(body);
    if (JSON.stringify(currentRequest()) !== JSON.stringify(body)) throw new Error("설정이 바뀌었습니다. 교란 설정을 다시 확인하세요.");
    const count = data.disturbance_counts?.reduce((a,b) => a+b,0) ?? data.runs[0].disturbances.length;
    const dialog = document.createElement("dialog");
    dialog.className = "dist dist-confirm";
    dialog.setAttribute("aria-label","센서 교란 생성 확인");
    dialog.innerHTML = `<form method="dialog"><h2>센서 교란 생성 확인</h2><p>${esc(policyText(settings))}</p><p>교란 ${count}개</p>
      ${warningList(data)}<div class="dist-actions"><button class="button secondary" value="cancel" autofocus>취소</button>
      <button class="button" value="ok">이 설정으로 생성</button></div></form>`;
    document.body.append(dialog);
    return new Promise(resolve => {
      const leave = () => dialog.close("cancel");
      window.addEventListener("hashchange",leave,{once:true});
      dialog.addEventListener("close",() => {
        window.removeEventListener("hashchange",leave);
        resolve(dialog.returnValue === "ok");
        dialog.remove();
      },{once:true});
      dialog.showModal();
    });
  }
  function segmentText(record) {
    const segments = record.attitude_segments;
    if (!Array.isArray(segments)) return "";
    const totals = Object.fromEntries(Object.keys(attitudeKinds).map(k => [k,0]));
    for (const s of segments) totals[s.kind] += s.end_s - s.start_s;
    return `<p>자세 구간 (구간별 발생률에 사용) · ${Object.entries(attitudeKinds).map(([k,label]) => `${label} ${numberText(totals[k])} s`).join(" · ")}
      · 구간 ${segments.length}개 (교란 기록 JSON의 attitude_segments)</p>`;
  }
  function policyText(settings) {
    return `초기화 구간 ${init[settings.init_window]}${settings.field_injection ? " · 외부 자기장 "+inject[settings.field_injection] : ""}`;
  }
  function warningList(data) {
    const warnings = [...new Set([...(data.warnings ?? []),...(data.runs ?? []).flatMap(r => r.warnings ?? [])])];
    return warnings.length ? `<ul class="dc-warnings">${warnings.map(w => `<li>${esc(w)}</li>`).join("")}</ul>` : "<p>미리보기 경고 없음</p>";
  }
  function magnitude(e) {
    const key = magnitudeKeys[e.kind];
    const value = key ? e[key] : e.vector;
    if (value == null) return "—";
    const shape = e.kind === "external_field" ? " · " + shapes[e.shape ?? "rectangle"] : "";
    return `${Array.isArray(value) ? value.map(numberText).join(", ") : numberText(value)} ${displayUnit(e.unit)}${shape}`;
  }
  function table(record) {
    const head = ["종류","센서","프로파일","축","시작 (s)","끝 (s)","크기","저장 창 활성 표본 수 (교란 전체)"];
    const rows = record.disturbances.flatMap(e => {
      const axis = e.axis ?? (e.vector ? "본체 벡터" : "세 축 모두");
      const intervals = e.applied_intervals.length ? e.applied_intervals : [null];
      return intervals.flatMap(interval => e.profiles.map(profile => [
        kinds[e.kind], sensors[e.sensor], profile, Array.isArray(axis) ? axis.map(numberText).join(", ") : axes[axis] ?? axis,
        interval ? numberText(interval.start_s) : "적용되는 표본이 없습니다", interval ? numberText(interval.end_s) : "—",
        magnitude(e), e.saved_samples?.[profile] ?? "기록 없음",
      ]));
    });
    return `<div class="dist-table-scroll"><table class="dist-table"><thead><tr>${head.map(v => `<th scope="col">${v}</th>`).join("")}</tr></thead>
      <tbody>${rows.map(cols => `<tr>${cols.map(v => `<td>${esc(v)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
  }
  function renderPreview(host,data) {
    const counts = data.disturbance_counts;
    host.innerHTML = (counts?.length ? `<p>실행별 교란 수 · 최소 ${counts.reduce((a,b) => Math.min(a,b),Infinity)}개 · 최대 ${counts.reduce((a,b) => Math.max(a,b),-Infinity)}개 · 합계 ${counts.reduce((a,b) => a+b,0)}개</p>` : "") +
      warningList(data) + data.runs.map(r => `<h4>${r.index+1}번째 실행 · 교란 ${r.disturbances.length}개</h4>${table(r)}`).join("");
  }
  const palette=["#3681ba","#ce702d","#2e9678","#9863b5","#b55661","#737ac6","#508c98"];
  function shape(parent,tag,attrs,text) {
    const el=document.createElementNS("http://www.w3.org/2000/svg",tag);
    for (const [key,value] of Object.entries(attrs)) el.setAttribute(key,value);
    if (text!=null) el.textContent=text;
    parent.append(el);
    return el;
  }
  function svg(host,label,height) {
    const el=shape(host,"svg",{viewBox:`0 0 840 ${height}`,role:"group","aria-label":label,class:"dist-svg"});
    shape(el,"title",{},label);
    return el;
  }
  const scale=(a,b,c,d)=>v=>c+(v-a)/(b-a||1)*(d-c);
  function clockAxis(g,y,left,right,start,end) {
    shape(g,"line",{x1:left,x2:right,y1:y,y2:y,class:"dist-axis"});
    for (let i=0;i<=4;i++) {
      shape(g,"text",{x:left+(right-left)*i/4,y:y+16,class:"dist-tick","text-anchor":i===0?"start":i===4?"end":"middle"},
        `${numberText(start+(end-start)*i/4)} s`);
    }
  }
  const color=e=>palette[Object.keys(kinds).indexOf(e.kind)];
  const windowStart = (record,id,width) => record.window_starts_s?.[id] ?? id*width;
  function timeline(host,record,width,onSelect) {
    const lanes=new Map(), end=record.mission_duration_s;
    for (const e of record.disturbances) for (const p of e.profiles) {
      const name=`${sensors[e.sensor]} · ${p}`;
      if (!lanes.has(name)) lanes.set(name,[]);
      lanes.get(name).push(e);
    }
    const groups=[...lanes].map(([name,events])=>{
      const ends=[];
      const bars=events.flatMap(e=>e.applied_intervals.map(i=>({e,i}))).sort((a,b)=>a.i.start_s-b.i.start_s);
      for (const bar of bars) {
        let slot=ends.findIndex(end=>end<bar.i.start_s);
        if (slot<0) slot=ends.length;
        ends[slot]=bar.i.end_s;
        bar.slot=slot;
      }
      return {name,bars,height:22+Math.max(1,ends.length)*14};
    });
    const bottom=groups.reduce((n,g)=>n+g.height,20),left=155,right=824,x=scale(0,end,left,right);
    const g=svg(host,"교란 타임라인 · 임무 시각",bottom+30);
    let cursor=0;
    function unsaved(a,b) {
      if (a<b) shape(g,"rect",{x:x(a),y:5,width:x(b)-x(a),height:bottom-5,class:"dist-unsaved"});
    }
    const starts = Object.keys(record.windows).map(id => windowStart(record,id,width)).sort((a,b) => a-b);
    for (const start of starts) {
      unsaved(cursor,start);
      cursor=start+width;
    }
    unsaved(cursor,end);
    let y=15;
    for (const lane of groups) {
      const name=shape(g,"text",{x:1,y:y+9,class:"dist-tick"},lane.name.length>22?lane.name.slice(0,20)+"…":lane.name);
      shape(name,"title",{},lane.name);
      shape(g,"line",{x1:left,x2:right,y1:y+6,y2:y+6,class:"dist-axis"});
      for (const {e,i,slot} of lane.bars) {
        const t=x(i.start_s),top=y+slot*14;
        const attrs={fill:color(e),role:"button",tabindex:0,"data-event":e.id,
          "aria-label":`교란 ${e.id} ${kinds[e.kind]} ${numberText(i.start_s)}초 ~ ${numberText(i.end_s)}초 상세`};
        const bar=e.kind==="spike" ? shape(g,"polygon",{...attrs,points:`${t},${top} ${t+5},${top+6} ${t},${top+12} ${t-5},${top+6}`}) :
          shape(g,"rect",{...attrs,x:t,y:top,width:Math.max(2,x(i.end_s)-t),height:11,rx:2});
        shape(bar,"title",{},`${kinds[e.kind]} · ${magnitude(e)}`);
        bar.addEventListener("click",()=>onSelect(e));
        bar.addEventListener("keydown",event=>{
          if (event.key==="Enter" || event.key===" ") {event.preventDefault();onSelect(e);}
        });
      }
      y+=lane.height;
    }
    clockAxis(g,bottom,left,right,0,end);
  }
  function chart(host,sensor,data,events,components) {
    const times=data.t_s;
    if (!times.length) return;
    const label=`${sensors[sensor]} (${sensor==="gyro"?"°/s":"µT"})`;
    const header=document.createElement("h5");
    header.textContent=label;
    host.append(header);
    const left=80,right=824,top=14,bottom=145,x=scale(times[0],times.at(-1),left,right);
    const g=svg(host,label,175);
    const series=components?[data.raw,data.component]:[data.raw];
    let lo=Infinity,hi=-Infinity;
    for (const group of series) for (const row of group) for (const v of row) {lo=Math.min(lo,v);hi=Math.max(hi,v);}
    if (lo===hi) {lo-=1;hi+=1;}
    const y=scale(lo,hi,bottom,top);
    for (const e of events) for (const i of e.applied_intervals) {
      const a=Math.max(times[0],i.start_s),b=Math.min(times.at(-1),i.end_s);
      if (a>b) continue;
      const band=shape(g,"rect",{x:x(a),y:top,width:Math.max(2,x(b)-x(a)),height:bottom-top,fill:color(e),opacity:.2,"data-shade":e.id});
      shape(band,"title",{},`${kinds[e.kind]} · ${magnitude(e)}`);
    }
    for (let i=0;i<3;i++) {
      const v=lo+(hi-lo)*i/2;
      shape(g,"line",{x1:left,x2:right,y1:y(v),y2:y(v),class:"dist-axis"});
      shape(g,"text",{x:left-6,y:y(v)+4,"text-anchor":"end",class:"dist-tick"},Number(v.toPrecision(4)).toString());
    }
    for (const [k,values] of series.entries()) for (let axis=0;axis<3;axis++) {
      const points=values.map((v,i)=>`${x(times[i]).toFixed(2)},${y(v[axis]).toFixed(2)}`).join(" ");
      const attrs={points,fill:"none",stroke:palette[axis],"stroke-width":1.5,"pointer-events":"none"};
      if (k) Object.assign(attrs,{"stroke-dasharray":"5 3","data-component":""});
      shape(g,"polyline",attrs);
    }
    clockAxis(g,bottom,left,right,times[0],times.at(-1));
  }
  function result(card,job) {
    return renderResult(card, job.summary?.stage3, `/api/jobs/${encodeURIComponent(job.id)}/`);
  }

  async function assetResult(card, id) {
    const path = `/api/datasets/${encodeURIComponent(id)}/`;
    const summary = await api(path + "disturbance-summary");
    if (!summary.disturbances) {
      card.textContent = "이 데이터셋에는 센서 교란 기록이 없습니다.";
      return;
    }
    card.replaceChildren();
    await renderResult(card, summary, path);
  }

  async function renderResult(card,summary,path) {
    if (!summary?.disturbances) return;
    const block=document.createElement("section");
    block.className="dist dist-result";
    block.innerHTML="<h3>센서 교란</h3><p role='status'>교란 기록을 불러오는 중입니다.</p>";
    card.append(block);
    try {
      const record=await api(path+"disturbances.json");
      if (!block.isConnected) return;
      const count=summary.disturbances, profileNames=summary.profiles;
      const winIds=Object.keys(record.windows).map(Number).sort((a,b)=>a-b);
      const breakdown=Object.entries(count.by_kind).map(([k,n])=>`${kinds[k]} ${n}개`).join(" · ");
      block.innerHTML=`<h3>센서 교란</h3><p>교란 ${esc(count.count)}개 · 교란이 든 저장 창 ${esc(count.windows)}개</p>
        <p>${esc(policyText(record.settings))}</p>${segmentText(record)}${breakdown?`<p>${esc(breakdown)}</p>`:""}
        <div class="dist-actions"><a class="button secondary" data-help-key="dist-record-zip" href="${path}disturbances.zip" download="disturbances.zip">${ico("download")}교란 기록 내려받기</a>
        <a class="button secondary" href="${path}disturbances.json" download="disturbances.json">교란 기록 JSON</a>
        <a class="button secondary" href="${path}disturbances.csv" download="disturbances.csv">교란 목록 CSV</a></div>
        <h4>교란 타임라인</h4><p class="hint">막대와 스파이크 표식을 선택하면 상세를 봅니다. 회색은 저장하지 않은 구간입니다.</p>
        <div data-timeline class="dist-timeline"></div><div data-detail aria-live="polite"></div><h4>교란 표</h4>${table(record)}
        <h4>센서 그래프</h4><div class="dist-tools">
        <label class="field"><span>저장 창</span><select data-window>${winIds.map(w=>{
          const start = windowStart(record,w,summary.window_s);
          return `<option value="${w}">${w} · ${numberText(start)} ~ ${numberText(start+summary.window_s)} s</option>`;
        }).join("")}</select></label>
        <label class="field"><span>프로파일</span><select data-profile>${profileNames.map(p=>`<option>${esc(p)}</option>`).join("")}</select></label>
        <label><input type="checkbox" data-component-toggle> 교란 성분</label></div>
        <div class="dist-legend"><span>X</span><span>Y</span><span>Z</span> · 실선 측정값 · 점선 교란 성분</div><div data-plots aria-live="polite"></div>`;
      const win=block.querySelector("[data-window]"),profile=block.querySelector("[data-profile]"),toggle=block.querySelector("[data-component-toggle]");
      paintIcons(block);
      const plots=block.querySelector("[data-plots]"),detail=block.querySelector("[data-detail]");
      const first = winIds.find(id => record.windows[id].length);
      if (first != null) {
        win.value = String(first);
        const firstEvent = record.disturbances.find(e => e.id === record.windows[first][0]);
        if (firstEvent) profile.value = firstEvent.profiles[0];
      }
      let loaded=null,ticket=0,selected=null;
      function details() {
        if (!selected) return;
        const e=selected;
        detail.innerHTML=`<h4>교란 ${esc(e.id)} 상세 · ${esc(kinds[e.kind])}</h4>
          <p>${e.source==="manual"?"직접 지정":"무작위"} · ${esc(sensors[e.sensor])} · ${esc(e.profiles.join(", "))} · ${esc(magnitude(e))}</p>
          <p>저장 창 활성 표본 수 (교란 전체) · ${e.profiles.map(p => `${esc(p)} ${esc(e.saved_samples?.[p] ?? "기록 없음")}`).join(" · ")}</p>
          <details><summary>모든 기록 항목</summary><pre>${esc(JSON.stringify(e,null,2))}</pre></details>`;
        if (record.settings.field_injection==="before_response" && e.kind==="external_field") {
          const m=loaded?.channels.mag;
          const samples=m && e.profiles.includes(profile.value) ? m.t_s.map((t,i)=>({t,v:m.component[i]})).filter(({t})=>e.applied_intervals.some(r=>r.start_s<=t && t<=r.end_s)) : [];
          detail.innerHTML+=`<p>입력 본체 자기장 d<sub>B</sub>${e.shape === "triangle" ? " 꼭대기" : ""} (${esc(e.vector.map(numberText).join(", "))}) µT · ${shapes[e.shape ?? "rectangle"]}</p>
            <details><summary>실제 출력 변화 · 선택 창의 표시 표본 (${samples.length}개)</summary>
            <p>겹치는 교란을 모두 적용한 뒤 측정값에서 원 측정값을 뺀 성분입니다.</p>
            ${samples.length?`<div class="dist-table-scroll"><table><thead><tr><th>임무 시각 (s)</th><th>X (µT)</th><th>Y (µT)</th><th>Z (µT)</th></tr></thead>
            <tbody>${samples.map(({t,v})=>`<tr>${[t,...v].map(n=>`<td>${numberText(n)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`:"<p>해당 표본이 있는 창과 프로파일을 선택하세요.</p>"}</details>`;
        }
      }
      function plot() {
        plots.replaceChildren();
        if (!loaded) return;
        for (const [sensor,data] of Object.entries(loaded.channels))
          chart(plots,sensor,data,record.disturbances.filter(e=>e.sensor===sensor && e.profiles.includes(profile.value)),toggle.checked);
        details();
      }
      async function fetchWindow() {
        const serial=++ticket;
        loaded=null;
        plots.textContent="센서 표본을 불러오는 중입니다.";
        details();
        try {
          const next=await api(path+"disturbance-window?"+new URLSearchParams({window:win.value,profile:profile.value}));
          if (serial!==ticket || !block.isConnected) return;
          loaded=next;
          plot();
        } catch (error) { if (serial===ticket) plots.textContent=error.message; }
      }
      timeline(block.querySelector("[data-timeline]"),record,summary.window_s,e=>{
        selected=e;
        const w=winIds.find(id=>record.windows[id].includes(e.id));
        if (w!=null && (win.value!==String(w) || !e.profiles.includes(profile.value))) {
          win.value=String(w);
          if (!e.profiles.includes(profile.value)) profile.value=e.profiles[0];
          fetchWindow();
        }
        details();
      });
      win.addEventListener("change",fetchWindow);
      profile.addEventListener("change",fetchWindow);
      toggle.addEventListener("change",plot);
      if (winIds.length && profileNames.length) await fetchWindow();
    } catch (error) {
      const el=document.createElement("p"); el.setAttribute("role","alert"); el.textContent=error.message; block.append(el);
    }
  }
  function badge(count) {
    return Number.isInteger(count) ? ` · 교란 포함 (교란 창 ${count}개)` : "";
  }
  if (replay) {
    replay.host.innerHTML = html();
    mount();
    return {choice:replayChoice, value:replayValue, request:currentRequest, confirmRequest, invalidate,
      refreshProfiles:() => list(root(),'[data-key="profile"]').forEach(updateProfileSelect)};
  }
  // context() supplies the current source (id, duration_s), profile, seed, realizations and temperature choice.
  let replayEditors = 0;
  const mountReplay = (host, context) => disturbanceControls({host,context}, "dist-replay-" + ++replayEditors);
  return {html,mount,attach,notice,confirmRequest,preview,result,assetResult,badge,mountReplay};
})();
