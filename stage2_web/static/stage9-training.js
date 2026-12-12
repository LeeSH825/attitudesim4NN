"use strict";

window.Stage9Training = (() => {
  const instances = new WeakMap();
  const names = {queued: "대기", running: "학습 중", done: "완료", failed: "실패", cancelled: "중단"};
  const errors = {
    torch_dll_failed: "학습 프로세스가 PyTorch를 불러오지 못했습니다(DLL 초기화 실패). Microsoft Visual C++ 재배포 가능 패키지(x64) 최신 버전을 설치한 뒤 앱을 다시 시작하세요.",
    torch_missing: "학습 프로세스에서 PyTorch를 찾을 수 없습니다.",
    torch_import_failed: "학습 프로세스가 학습에 필요한 모듈을 불러오지 못했습니다.",
    check_timeout: "학습 실행 환경 확인 시간이 초과되었습니다.",
    check_failed: "학습 실행 환경 확인 결과를 읽을 수 없습니다."
  };
  function errorText(error) {
    if (typeof error !== "string") return error;
    return error.split(" · ").map(token => {
      if (Object.hasOwn(errors, token)) return errors[token];
      const exit = /^exit_(-?\d+)$/.exec(token);
      return exit ? "학습 프로세스 종료 코드 " + exit[1] : token;
    }).join(" · ");
  }
  const post = (url, body) => api(url, {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body)});
  const field = (key, title, control) => `<label class="field" data-field="${key}"><span>${title}</span>${control}</label>`;
  const select = (key, title, choices = "") => field(key, title, `<select name="${key}">${choices}</select>`);
  const num = (key, title, value, min) => field(key, title,
    `<input type="number" name="${key}" min="${min}" step="1" value="${value}" ${value === "" ? 'placeholder="전체 일정"' : "required"}>`);
  const calibration = {
    gyro_nn: {label:"자이로 보정 NN", choices:{
      legacy:"잔차 CNN (기존)", affine:"척도·오프셋 보정 (학습 없음)", affine_cnn:"척도·오프셋 + 잔차 CNN",
      legacy_uncapped:"잔차 CNN (상한 없음)", brossard:"행렬 학습 + CNN (Brossard, 상한 없음)"}},
    mag_nn: {label:"자력계 보정 NN", choices:{legacy:"축별 잔차 손실 (기존)", direction:"방향 오차 손실 추가"}},
    mag_disturbance_loss: {label:"연계 학습의 자력계 교란 초", jointOnly:true,
      choices:{include:"포함 (기존)", exclude:"보정 NN 손실에서 제외"}}
  };
  const calibrationDefaults = {gyro_nn:"legacy", mag_nn:"legacy", mag_disturbance_loss:"include"};
  // 학습 화면에서 고를 수 있는 보정 NN. 맨 앞 값이 처음 선택값이다. 서버 기본값(calibrationDefaults)은 바꾸지 않는다.
  const shownCalibration = {gyro_nn:["brossard", "legacy_uncapped"], mag_nn:["legacy"]};
  const shownChoices = (key, spec) => Object.hasOwn(shownCalibration, key)
    ? shownCalibration[key].map(value => [value, spec.choices[value]]) : Object.entries(spec.choices);
  const uncappedModes = ["legacy_uncapped", "brossard"];
  const disturbanceHint = "연계 학습에서 보정 NN을 갱신할 때 자력계 교란이 들어간 초를 자력계·자세 손실에서 뺍니다. 이득망 학습에는 모든 초를 씁니다. 데이터 생성에서 센서 교란을 기록한 경우에만 효과가 있습니다.";
  const disturbanceLabel = options => options?.mag_disturbance_loss === "exclude" ? "자력계 교란 초 제외" : "";
  const gateForms = {none:"없음", log_linear:"꼴 1 (로그 선형)", square_linear:"꼴 2 (제곱 선형)", mlp:"꼴 3 (작은 NN)"};
  const gateMethods = {attitude:"A · 자세 오차로 이득 NN과 함께 학습", frozen:"B · 교란 기록으로 먼저 학습한 뒤 고정",
    finetune:"C · B의 결과에서 시작해 자세 오차로 함께 학습"};
  function gateLabel(options = {}) {
    if (!options?.mag_gate || options.mag_gate === "none") return "";
    return "자력계 배율 " + gateForms[options.mag_gate].split(" (")[0] + " · 방법 " + gateMethods[options.mag_gate_training][0];
  }
  // 자력계 배율의 사전학습·척도·추적 설정. 처음 값은 서버(MAG_GATE_SETTINGS)와 같다.
  const gateSettings = [
    {key:"mag_gate_min_disturbance_uT", label:"교란으로 볼 크기 기준 (µT)", value:2, min:0, above:true, allowed:"0보다 큰 수"},
    {key:"mag_gate_quantile", label:"척도를 잴 때의 분위", value:0.99, min:0, max:1, above:true, allowed:"0보다 크고 1 이하인 수"},
    {key:"mag_gate_change_floor", label:"변화 척도 하한 (크기 척도의 배수)", value:0.5, min:0, allowed:"0 이상인 수"},
    {key:"mag_gate_alpha", label:"기준 벡터가 측정값을 따라가는 속도 α", value:0.3, min:0, max:1, allowed:"0 이상 1 이하인 수"},
    {key:"mag_gate_gamma_uT_s", label:"배율이 닫혀 있는 동안 허용 오차가 커지는 속도 γ (µT/s)", value:0.05, min:0, allowed:"0 이상인 수"},
    {key:"mag_gate_t_max_s", label:"기준 벡터를 다시 잡는 최대 시간 T_max (s)", value:180, min:0, above:true, allowed:"0보다 큰 수"},
    {key:"mag_gate_lr", label:"배율 사전학습 학습률", value:0.01, min:0, above:true, allowed:"0보다 큰 수"},
    {key:"mag_gate_steps_per_cycle", label:"배율 사전학습 한 번의 갱신 횟수", value:100, min:1, integer:true, allowed:"1 이상의 정수"},
    {key:"mag_gate_max_cycles", label:"배율 사전학습 최대 번 수", value:60, min:1, integer:true, allowed:"1 이상의 정수"},
    {key:"mag_gate_patience", label:"연속으로 나아지지 않으면 멈출 번 수", value:5, min:1, integer:true, allowed:"1 이상의 정수"},
  ];
  function gateSettingFields() {
    const field = s => `<label class="field"><span>${s.label}</span><input type="number" name="${s.key}" value="${s.value}" ` +
      `step="${s.integer ? 1 : "any"}" min="${s.min}"${s.max === undefined ? "" : ` max="${s.max}"`} required></label>`;
    return `<fieldset class="fw-model-group wide" data-gate-settings hidden disabled><legend>자력계 배율 설정</legend>
      <div class="field-grid">${gateSettings.map(field).join("")}</div></fieldset>`;
  }
  const gateSettingValues = form => Object.fromEntries(gateSettings.map(s => [s.key, form.elements[s.key].valueAsNumber]));
  function gateSettingError(values) {
    const wrong = gateSettings.find(s => {
      const value = values[s.key];
      return !Number.isFinite(value) || (s.above ? value <= s.min : value < s.min) || (s.max !== undefined && value > s.max) ||
        (s.integer && !Number.isInteger(value));
    });
    return wrong ? `${wrong.label} 값은 ${wrong.allowed}여야 합니다.` : "";
  }
  function gateFields() {
    const choices = values => Object.entries(values).map(([value, label]) => `<option value="${value}">${label}</option>`).join("");
    return select("mag_gate", "자력계 배율 (크기·변화 검사)", choices({none:gateForms.none, mlp:gateForms.mlp, log_linear:gateForms.log_linear})) +
      gateSettingFields() +
      select("mag_gate_training", "배율 학습 방법", '<option value="">방법을 선택하세요.</option>' + choices({frozen:gateMethods.frozen})) +
      '<p class="hint" data-role="gate-note" role="status"></p>';
  }
  function gateDataReason(info, profile) {
    if (info?.gracefo?.data_kind === "실측" || info?.mag_gate_no_disturbance_profiles?.includes(profile)) return "이 데이터에는 2 µT 이상 교란 초가 없어 방법 B·C를 쓸 수 없습니다 (자료 목록 판정은 2 µT 기준).";
    if (info?.mag_gate_no_clean_profiles?.includes(profile)) return "이 데이터에는 교란 없는 초가 없어 방법 B·C를 쓸 수 없습니다.";
    return "";
  }
  const trustedRollNote = "다른 창의 특징으로 바꿔 넣기는 믿을 초 60개 시작과 함께 쓸 수 없습니다.";
  function trustedReason(frozen, info, profile) {
    return frozen ? gateDataReason(info, profile) : "믿을 초 60개 시작은 보정 NN을 고정한 학습에서만 고를 수 있습니다.";
  }
  function gateState(form, frozen, sigmoid, info, profile) {
    const gate = form.elements.mag_gate, method = form.elements.mag_gate_training;
    const reason = !frozen ? "보정 NN을 고정한 Split-KalmanNet에서만 고를 수 있습니다." :
      sigmoid ? "자력계 배율은 이득 배율 0–1 전달 방식과 함께 쓸 수 없습니다." : "";
    gate.disabled = Boolean(reason);
    const noDisturbance = gateDataReason(info, profile);
    // 직접 고르기 전에는 처음값(꼴 3 · 방법 B)을 쓰고, 이 학습 방식이나 자료에서 쓸 수 없으면 «없음»으로 둔다.
    if (!gate.dataset.chosen) {
      if (!gate.dataset.watching) {
        gate.dataset.watching = "1";
        // 폼의 input 처리보다 먼저 표시해야 직접 고른 값이 처음값으로 되돌아가지 않는다.
        for (const type of ["input", "change"]) gate.addEventListener(type, () => { gate.dataset.chosen = "1"; });
      }
      gate.value = reason || noDisturbance ? "none" : defaultGate;
    }
    if (reason) gate.value = "none";
    const selected = gate.value !== "none";
    for (const option of method.options) option.disabled = Boolean(noDisturbance && ["frozen", "finetune"].includes(option.value));
    method.value = selected && !noDisturbance ? "frozen" : "";
    method.closest("label").hidden = !selected;
    method.disabled = true;
    method.required = selected;
    const box = form.querySelector("[data-gate-settings]");
    box.hidden = box.disabled = !selected;
    const settings = gateSettingValues(form);
    const error = !selected ? "" : !method.value ? (noDisturbance || "교란 기록 사전학습을 사용할 수 없습니다.") : gateSettingError(settings);
    const note = form.querySelector('[data-role="gate-note"]');
    note.textContent = [reason, noDisturbance, error !== noDisturbance && error].filter(Boolean).join(" ");
    note.hidden = !note.textContent;
    return {error, options:selected && method.value ? {mag_gate:gate.value, mag_gate_training:method.value, ...settings} : {}};
  }
  const recordedLabels = {nominal:"궤도로 계산한 공칭 자세에서 시작", reference_first:"기준 자세(SCA1B) 첫 값에서 시작"};
  const recordedStart = mode => Object.hasOwn(recordedLabels, mode);
  const startsAtZero = mode => mode === "direct" || recordedStart(mode);
  const startChoices = {raw60:"원시 60초 초기화 (기존 방식)", calibrated60:"보정값 60초 초기화", direct:"0초 직접 시작", trusted60:"믿을 초 60개 시작", ...recordedLabels};
  const missingAttitude = {
    nominal:"이 자료에는 궤도로 계산한 공칭 자세가 없어 이 시작 방식을 쓸 수 없습니다.",
    reference_first:"이 자료에는 기준 자세(SCA1B) 첫 값이 없어 이 시작 방식을 쓸 수 없습니다.",
  };
  const gracefoHints = {
    attitude_std_deg:{GF1:"0.0651 / 0.0268 / 0.0094", GF2:"0.0600 / 0.0240 / 0.0096"},
    bias_std_rad_s:"GRACE-FO 추천: 초기 바이어스 0, 표준편차 1e-4 °/s",
    qb_rad2_s3:"GRACE-FO 추천: Qb = 0",
    separation:"공칭 자세와 SCA1B 첫 값의 차이: 크기 중앙값 0.04°, 95 % 0.13–0.18°, 최대 0.27° (TRAIN·VAL)",
    source:"출처: GRACE-FO 구간 조사 보고와 실측·합성 명세 §14",
  };
  const initialFields = [
    ["attitude_std_deg", "몸체 축별 초기 자세 표준편차", "°", ["X", "Y", "Z"]],
    ["bias_rad_s", "초기 바이어스", "rad/s", ["X", "Y", "Z"]],
    ["bias_std_rad_s", "초기 바이어스 표준편차", "rad/s", [""]],
    ["qb_rad2_s3", "바이어스 랜덤워크 Qb (PSD)", "rad²/s³", [""]],
  ];
  const gyroScaleKey = "gyro_cnn_scale_deg_s", attitudeScaleKey = "attitude_scale_deg";
  const legacyGyroScale = [1, 2, 5], legacyAttitudeScale = 2;
  function scaleFields() {
    const fields = (key, labels) => labels.map(label =>
      `<label class="field"><span>${label}</span><input type="number" step="any" required data-scale="${key}"></label>`).join("");
    return `<fieldset class="fw-model-group wide" data-scales><legend>모델의 출력 크기와 자세 단위</legend>
      <div class="field-grid">${fields(gyroScaleKey, ["X", "Y", "Z"].map(axis => "자이로 CNN 출력 크기 " + axis + " (°/s)"))}</div>
      <small data-cnn-unused hidden>자이로 CNN 출력 크기 · 이 모델에는 쓰이지 않음</small>
      <p class="hint" data-scale-hint hidden>GRACE-FO 추천: 세 축 2e-4 °/s (TRAIN |자이로 − SCA1B| 99 % 값의 최대값)</p>
      ${fields(attitudeScaleKey, ["이득망 자세 단위 D (°)"])}
      <small data-gain-unused hidden>이득망 자세 단위 D · 이 모델에는 쓰이지 않음</small>
      <p class="hint" data-scale-hint hidden>GRACE-FO 추천: 0.2° (공칭 시작 오차 95 % 0.13–0.18°, 최대 0.27°)</p>
      <p class="hint" role="status" data-scale-error></p></fieldset>`;
  }
  function configureScales(box, data, keep = false) {
    const grace = Boolean(data?.gracefo || data?.gracefo_measured);
    if (!keep) {
      const defaults = [...legacyGyroScale, legacyAttitudeScale];
      Array.from(box.querySelectorAll("input")).forEach((input, i) => { input.value = grace ? "" : defaults[i]; });
    }
    box.dataset.grace = String(grace);
    for (const hint of box.querySelectorAll("[data-scale-hint]")) hint.hidden = !grace;
  }
  function scaleForm(box, usesCNN, usesGain) {
    box.querySelector("[data-cnn-unused]").hidden = usesCNN;
    box.querySelector("[data-gain-unused]").hidden = usesGain;
    const numbers = Array.from(box.querySelectorAll("input"), input => input.valueAsNumber);
    const error = numbers.every(n => Number.isFinite(n) && n > 0) ? "" :
      "자이로 CNN 출력 크기 세 축과 이득망 자세 단위 D에 양수를 모두 입력하세요.";
    box.querySelector("[data-scale-error]").textContent = error;
    const grace = box.dataset.grace === "true", options = {};
    if (grace || legacyGyroScale.some((n, i) => n !== numbers[i])) options[gyroScaleKey] = numbers.slice(0, 3);
    if (grace || legacyAttitudeScale !== numbers[3]) options[attitudeScaleKey] = numbers[3];
    return {error, options};
  }
  function scaleLabel(record = {}, usesCNN = true, usesGain = true) {
    const options = record.options || record;
    const label = (key, used) => [key in options ? "" : "기존 값", used ? "" : "이 모델에는 쓰이지 않음"].filter(Boolean).join(" · ");
    return [`자이로 CNN 출력 크기 ${(options[gyroScaleKey] || legacyGyroScale).join(" / ")} °/s`,
      label(gyroScaleKey, usesCNN && options.gyro_nn !== "affine"),
      `자세 단위 D ${options[attitudeScaleKey] ?? legacyAttitudeScale}°`, label(attitudeScaleKey, usesGain)].filter(Boolean).join(" · ");
  }
  function initialStateFields() {
    return `<fieldset class="fw-model-group wide" data-initial-fields hidden disabled><legend>0초의 초기 상태</legend>
      ${initialFields.map(([key, label, unit, axes]) => `<div class="field-grid">${axes.map(axis =>
        `<label class="field"><span>${label} ${axis} (${unit})</span><input type="number" step="any" required
          ${key === "bias_rad_s" ? "" : 'min="0"'} data-initial-key="${key}"></label>`).join("")}</div>
          ${gracefoHints[key] ? `<p class="hint" data-gracefo-hint="${key}" hidden>${key === "attitude_std_deg" ? "" : gracefoHints[key]}</p>` : ""}`).join("")}
      <p class="hint" data-bias-degrees></p><p class="hint" data-state-usage hidden>초기 공분산·바이어스·랜덤워크는 이 모델에는 쓰이지 않음. MEKF에서는 입력값을 사용합니다.</p>
      <p class="hint" data-reference-start hidden>기준 자세(SCA1B)의 첫 값을 시작 자세로 사용하는 참고 행입니다.</p>
      <p class="hint" data-initial-error role="status"></p>
      <div data-gracefo-hint hidden><p class="hint">${gracefoHints.separation}</p><p class="hint">${gracefoHints.source}</p></div></fieldset>`;
  }
  function initialStateValues(box) {
    return Object.fromEntries(initialFields.map(([key, , , axes]) => {
      const numbers = Array.from(box.querySelectorAll(`[data-initial-key="${key}"]`), input => input.valueAsNumber);
      return [key, axes.length === 1 ? numbers[0] : numbers];
    }));
  }
  function updateInitialFields(box, modes, data, unused) {
    const active = Boolean(data) && modes.some(recordedStart);
    if (!active && !box.hidden) for (const input of box.querySelectorAll("input")) input.value = "";
    box.hidden = box.disabled = !active;
    if (!active) return "";
    box.querySelector("[data-state-usage]").hidden = !unused;
    box.querySelector("[data-reference-start]").hidden = !modes.includes("reference_first");
    for (const hint of box.querySelectorAll("[data-gracefo-hint]")) hint.hidden = !(data.gracefo || data.gracefo_measured);
    const attitudeHint = box.querySelector('[data-gracefo-hint="attitude_std_deg"]');
    const satellites = new Set((data.gracefo?.members || [data.gracefo]).map(m => m?.satellite));
    attitudeHint.textContent = [...satellites].filter(s => gracefoHints.attitude_std_deg[s]).map(s =>
      `${s} 추천: 축별 ${gracefoHints.attitude_std_deg[s]}° (TRAIN 공칭 자세 오차의 축별 RMS)`).join(" · ");
    attitudeHint.hidden = !attitudeHint.textContent;
    const values = initialStateValues(box);
    const degrees = n => Number.isFinite(n) ? (n * (180 / Math.PI)).toLocaleString("ko-KR", {maximumSignificantDigits:6}) : "—";
    box.querySelector("[data-bias-degrees]").textContent = `초기 바이어스 ${values.bias_rad_s.map(degrees).join(" / ")} °/s · 표준편차 ${degrees(values.bias_std_rad_s)} °/s`;
    let error = "";
    if (Array.from(box.querySelectorAll("input")).some(input => !input.validity.valid || !Number.isFinite(input.valueAsNumber))) {
      error = "초기 자세 표준편차·바이어스·바이어스 표준편차·Qb를 모두 입력하세요. 표준편차와 Qb는 0 이상이어야 합니다.";
    } else if (![...values.attitude_std_deg.map(n => n * (Math.PI / 180)), values.bias_std_rad_s]
      .every(n => Number.isFinite(n * n))) {
      error = "초기 표준편차의 제곱은 유한해야 합니다.";
    }
    box.querySelector("[data-initial-error]").textContent = error;
    return error;
  }
  function missingStartReason(data, mode) {
    return data && recordedStart(mode) && !data.recorded_starts?.includes(mode) ? missingAttitude[mode] : "";
  }
  function missingStartNote(data) {
    return Object.keys(recordedLabels).map(mode => missingStartReason(data, mode)).filter(Boolean).join(" ");
  }
  function stateDescription(state) {
    if (!state) return "";
    return `자세 σ ${state.attitude_std_deg.join(" / ")}° · 바이어스 ${state.bias_rad_s.join(" / ")} rad/s · 바이어스 σ ${state.bias_std_rad_s} rad/s · Qb ${state.qb_rad2_s3} rad²/s³`;
  }
  const startLabel = (value = "raw60") => startChoices[value] || value;
  function startWarning(run, initial) {
    const trained = run?.options?.start ?? "raw60";
    return run && initial !== trained
      ? `학습과 추론의 초기화 방식이 다릅니다. 모델 학습은 ‘${startLabel(trained)}’, 현재 추론은 ‘${startLabel(initial)}’입니다.` : "";
  }
  const startNote = "공칭 자세와 기준 자세 첫 값은 해당 자세를 저장한 자료에서 선택할 수 있습니다. 보정값 60초·믿을 초·0초 직접 시작은 센서 고정 Split(C4, C5)에서 선택합니다(보정값 60초는 C2도 가능). 원시 입력 Split(C3)은 보정 NN이 없어 보정값 60초 대신 원시 60초로 시작합니다.";
  const uncappedNote = "잔차 CNN (상한 없음)은 보정량·불확실도(calibrator) 특징과 함께 쓸 수 없습니다.";
  const uncappedNoteFor = mode => calibration.gyro_nn.choices[mode] + "은 보정량·불확실도(calibrator) 특징과 함께 쓸 수 없습니다.";
  function sensorStartLabel(record = {}, sensor = true) {
    const options = record.options || record;
    const gyro = options.gyro_nn ?? "legacy";
    const state = recordedStart(options.start) ? stateDescription(options.initial_state) : "";
    return [startLabel(options.start), state, "자이로 보정 NN " + (sensor ? calibration.gyro_nn.choices[gyro] || gyro : "미사용")].filter(Boolean).join(" · ");
  }
  const sources = {
    hidden:["보정 NN 은닉값 (기존)", "은닉"], calibrator:["보정량·불확실도", "보정량"],
    window:["최근 변동 통계", "변동"], physical:["회전량·자기장 신뢰도", "물리량"],
    oracle_vector:["참값 오차 벡터", "참값 벡터"], oracle_magnitude:["참값 오차 크기", "참값 크기"],
    mag_check:["자력계 검사값(크기 차이·방향 차이)", "자력계 검사"]
  };
  const featureSettings = {
    feature_control:{label:"대조군", short:"대조군", choices:{
      none:["없음", "없음"], batch_roll:["다른 창의 특징으로 바꿔 넣기", "다른 창"]}},
    feature_norm:{label:"특징 정규화", short:"정규화", choices:{
      legacy:["60~70초 구간 (기존)", "60~70초"], spread:["창 전체 8개 구간", "창 전체"]}},
    injection:{label:"전달 방식", short:"전달", choices:{
      film:["FiLM: 배율과 이동 (기존)", "FiLM"], shift:["이동만", "이동"],
      gain_scale:["이득 배율", "이득 배율"], attention:["어텐션: 최근 32초 특징", "어텐션"],
      gain_sigmoid:["이득 배율 0–1(sigmoid)", "이득 0–1"]}}
  };
  const featureDefaults = {feature_sources:null, feature_control:"none", feature_norm:"legacy", injection:"film"};
  const oracle = source => source === "oracle_vector" || source === "oracle_magnitude";
  const diagnostic = options => options.feature_control === "batch_roll" || options.feature_sources?.some(oracle);
  const diagnosticNote = "이 모델은 필터 화면에서 쓸 수 없고 평가 도구로 평가합니다.";
  const affineNote = "척도·오프셋 보정에는 자이로 은닉값과 보정량이 없어 그 부분은 비워 둡니다.";
  const magGateHints = `<p class="hint">자력계 검사값은 보정된 자력계 값과 기준 자기장의 크기 차이, 필터가 예측한 방향과의 차이를 매초 계산해 이득망의 자력계 쪽에만 전달합니다.</p>
    <p class="hint">이득 배율 0–1을 선택하면 이득망이 0~1 사이의 값 하나를 더 내고, 그 값을 칼만 이득 전체에 곱합니다. 0에 가까우면 그 초의 자력계 관측을 거의 반영하지 않습니다. 자력계 검사값과 함께 쓰는 것을 권합니다.</p>`;
  const checked = (container, selector = "input:checked") => Array.from(container.querySelectorAll(selector), n => n.value);
  function sourceChecks(hiddenChecked) {
    function choices(isOracle) {
      return Object.entries(sources).filter(([key]) => oracle(key) === isOracle).map(([key, [label]]) =>
        `<label class="exp-choice"><input type="checkbox" name="feature_sources" value="${key}"
          ${hiddenChecked && key === "hidden" ? "checked" : ""}><span>${label}</span></label>`).join("");
    }
    return `<div class="s9-source-groups"><fieldset class="ft-calibration"><legend>일반</legend>${choices(false)}</fieldset>
      <fieldset class="ft-calibration"><legend>진단용 (참값 사용)</legend>${choices(true)}
        <p class="hint">참값을 쓰므로 평가 도구로만 평가할 수 있습니다.</p></fieldset></div>`;
  }
  function sparseVariant(selected, control, norm, injection = featureDefaults.injection) {
    const options = {};
    if (selected.length !== 1 || selected[0] !== "hidden") {
      options.feature_sources = Object.keys(sources).filter(key => selected.includes(key));
    }
    if (control !== featureDefaults.feature_control) options.feature_control = control;
    if (norm !== featureDefaults.feature_norm) options.feature_norm = norm;
    if (injection !== featureDefaults.injection) options.injection = injection;
    return options;
  }
  function variantLabel(options = {}, defaults = true) {
    const parts = [];
    if (defaults || Object.hasOwn(options, "feature_sources")) {
      const selected = options.feature_sources ?? ["hidden"];
      parts.push("특징 " + selected.map(key => sources[key]?.[1] || key).join("+"));
    }
    for (const [key, field] of Object.entries(featureSettings)) {
      if (!defaults && !Object.hasOwn(options, key)) continue;
      const value = options[key] ?? featureDefaults[key];
      parts.push(field.short + " " + (field.choices[value]?.[1] ?? value));
    }
    if (diagnostic(options)) parts.push("진단용");
    return parts.join(" · ");
  }
  const filmMethod = method => method === "c5" || method === "c7";
  function trainingRowLabels(rows, settings, title) {
    const nextVariant = {};
    return rows.map(row => {
      let options;
      if (settings.filter_variants && filmMethod(row.method)) {
        const index = nextVariant[row.method] || 0;
        options = settings.filter_variants[index];
        nextVariant[row.method] = index + 1;
      }
      const method = title(row);
      const label = options ? variantLabel(options) : settings.features && variantLabel(settings, false);
      const frozen = row.method ? ["c4", "c5"].includes(row.method) : settings.mode === "frozen";
      const joint = row.method ? ["c6", "c7"].includes(row.method) : settings.mode === "joint";
      const actual = {start:row.start ?? (frozen || recordedStart(settings.start) ? settings.start : "raw60"),
        initial_state:row.initial_state ?? settings.initial_state, gyro_nn:row.gyro_nn ?? settings.gyro_nn};
      const scales = scaleLabel({...settings, ...row}, row.method !== "c3" && settings.mode !== "raw",
        row.method !== "c2" && settings.mode !== "sensor");
      return [method, joint && disturbanceLabel(settings), label, frozen && gateLabel(settings),
        sensorStartLabel(actual, row.method !== "c3" && settings.mode !== "raw"), scales].filter(Boolean).join(" · ");
    });
  }
  const filterCounts = (methods, variants = [{}]) => Object.fromEntries(methods.filter(m => m !== "c2")
    .map(m => [m, filmMethod(m) ? variants.length : 1]));
  function batchRollError(info, batch) {
    if (info && (!(batch >= 2) || info.train_windows % batch === 1 || info.validation_windows < 2 ||
        info.validation_windows % batch === 1)) {
      return "다른 창의 특징을 쓰려면 TRAIN과 선택 VALID의 모든 배치에 창이 2개 이상 있어야 합니다.";
    }
    return "";
  }
  const defaultSeed = 11, maxSeed = 2 ** 31 - 1;
  // 학습 화면의 처음값: 묶음 학습 시드 목록, 센서 사전학습 횟수, 자력계 배율 꼴.
  const defaultGroupSeeds = "11, 12, 13", defaultPretrainUpdates = 1500, defaultGate = "mlp";
  // 창 캐시 상한 처음값(MiB). CPU 스레드 처음값은 학습을 실행할 PC의 논리 CPU 수다(followThreads).
  const defaultCacheMib = 2048;
  function followThreads(field, count) {
    if (!field.dataset.watching) {
      field.dataset.watching = "1";
      field.addEventListener("input", () => { field.dataset.edited = "1"; });
    }
    if (!field.dataset.edited && Number.isInteger(count) && count > 0) field.value = String(count);
  }
  function watchPlacementThreads(placement, field, localCount) {
    const apply = () => followThreads(field, window.ClusterPlacement.cpuCount(placement, localCount()));
    const target = placement?.target;
    if (target && !target.dataset.threadsWatching) {
      target.dataset.threadsWatching = "1";
      target.addEventListener("change", apply);
    }
    apply();
  }
  const validSeed = seed => Number.isInteger(seed) && seed >= 0 && seed <= maxSeed;
  const seedRange = `0 이상 ${maxSeed} 이하의 정수`;
  const optionDefaults = {...calibrationDefaults, seed:defaultSeed, ...featureDefaults};
  let defaultsRequest;
  function loadOptionDefaults() {
    defaultsRequest ??= Promise.resolve().then(() => api("/api/stage9/options")).then(({defaults}) => {
      if (defaults && typeof defaults === "object" && !Array.isArray(defaults)) Object.assign(optionDefaults, defaults);
    }).catch(() => {}); // 예전 서버에서는 기본 세 항목과 저장된 options를 표시한다.
    return defaultsRequest;
  }
  function optionLabel(record = {}, defaults = false, sensor = true, includeScales = true) {
    const options = record.options || record;
    const parts = [sensorStartLabel(record, sensor)];
    if (includeScales) parts.push(scaleLabel(record, sensor, record.kind !== "sensor" && record.mode !== "sensor"));
    if (sensor) {
      const value = options.mag_nn ?? optionDefaults.mag_nn;
      if (defaults || value !== optionDefaults.mag_nn) parts.push(calibration.mag_nn.choices[value] || value);
      if (disturbanceLabel(options)) parts.push(disturbanceLabel(options));
    }
    const seed = options.seed ?? optionDefaults.seed;
    if (defaults || seed !== optionDefaults.seed) parts.push("시드 " + seed);
    if (record.features || Object.keys(featureDefaults).some(k => Object.hasOwn(options, k))) {
      const features = variantLabel(options, defaults);
      if (features) parts.push(features);
    }
    const gate = gateLabel(options);
    if (gate || defaults) parts.push(gate || "자력계 배율 없음");
    for (const key of new Set([...Object.keys(optionDefaults), ...Object.keys(record.options || {})])) {
      if ([gyroScaleKey, attitudeScaleKey, "start", "seed", "mag_gate", "mag_gate_training"].includes(key) || Object.hasOwn(calibration, key) || Object.hasOwn(featureDefaults, key) ||
          (!sensor && !Object.hasOwn(options, key))) continue;
      const value = Object.hasOwn(options, key) ? options[key] : optionDefaults[key];
      if (defaults || JSON.stringify(value) !== JSON.stringify(optionDefaults[key])) {
        const label = typeof value === "string" ? value : JSON.stringify(value);
        parts.push(key + " " + label);
      }
    }
    return parts.join(" · ");
  }
  function methodLabel(run, withOptions = true, includeScales = true) {
    const mode = run.joint ? "연계 학습" : run.sensor_nn ? "센서 고정" : "원시 센서";
    const options = run.options || run;
    let name = run.kind === "sensor" ? "MEKF 센서 사전학습" : "Split " + mode;
    if (run.kind !== "sensor" && run.features) {
      if (options.injection !== "gain_sigmoid") name += " · FiLM";
      else if (!withOptions) name += " · " + featureSettings.injection.choices.gain_sigmoid[0];
    }
    if (!withOptions) return [name, gateLabel(options), diagnostic(options) && "진단용"].filter(Boolean).join(" · ");
    return [name, optionLabel(run, false, run.kind === "sensor" || run.sensor_nn, includeScales)].filter(Boolean).join(" · ");
  }
  function evaluationText(record) {
    return record.evaluation?.split === "TEST" ? "TEST 평가" : "";
  }

  function jobLabel(job) {
    const variant = !job.method && job.request?.features ? variantLabel(job.request, false) : "";
    const state = names[job.status] || job.status;
    return [job.name, !job.method && disturbanceLabel(job.request), variant, !job.method && gateLabel(job.request),
      sensorStartLabel(job.request, job.request?.mode !== "raw"), state].filter(Boolean).join(" · ");
  }

  function unmount(host) { instances.get(host)?.(); instances.delete(host); }

  function mount(host, {getSource, onComplete}) {
    unmount(host);
    const single = host.id === "fw-training";
    host.innerHTML = `<details class="s9-box ${single ? "" : "card dc-card exp-section"}" ${single ? "open" : ""}>
      <summary>모델 학습</summary>
      <form class="s9-form">
        <div class="field-grid">
          ${select("source", "학습 데이터 · 고정 분할")}
          ${select("profile", "학습 프로파일")}
        </div>
        <button type="button" class="button secondary" data-action="follow">현재 평가 데이터 사용</button>
        <p class="hint" data-role="source"></p><div data-role="gracefo-info"></div>
        <div class="field-grid">
          ${select("mode","학습 방식",'<option value="frozen">센서 고정 · 이득망 학습</option><option value="raw">원시 센서 · 이득망 학습</option><option value="sensor">센서 사전학습만</option>')}
          ${field("start", "초기화 방식", `<select name="start" required aria-describedby="${host.id}-start-note ${host.id}-start-error">
            <option value="">초기화 방식을 선택하세요.</option>${Object.entries(startChoices).map(([value, label]) =>
              `<option value="${value}">${label}</option>`).join("")}</select><small id="${host.id}-start-note">${startNote}</small>`)}
          ${initialStateFields()}${scaleFields()}
          <label class="field"><span>시간 간격 입력</span><input type="checkbox" name="gyro_dt_input"></label>
          ${select("features","센서 특징 전달",'<option value="off">FiLM 끔</option>')}
          ${select("pretrained","사전학습 센서")}
          ${gateFields()}
          ${Object.entries(calibration).map(([key, spec]) => select(key, spec.label,
            shownChoices(key, spec).map(([value, label]) => `<option value="${value}">${label}</option>`).join(""))).join("")}
          ${num("seed","난수 시드",defaultSeed,0)}
          ${field("name","학습 이름",'<input name="name" maxlength="100" placeholder="선택 입력">')}
        </div>
        <p class="hint" data-role="disturbance-hint">${disturbanceHint}</p>
        <p class="hint" id="${host.id}-start-error" data-role="start-error" role="status" hidden>선택한 초기화에는 센서 고정 학습이 필요합니다. 초기화 방식을 다시 선택하세요.</p>
        <p class="hint" data-role="uncapped-note" hidden></p>
        <p class="hint" data-role="seed-note" role="status" hidden>난수 시드는 ${seedRange}로 입력하세요.</p>
        <fieldset class="ft-calibration" data-role="feature-settings">
          <legend>전달 특징</legend>${sourceChecks(true)}
          <div class="field-grid">${Object.entries(featureSettings).map(([key, spec]) =>
            select(key, spec.label, Object.entries(spec.choices).map(([value, [label]]) =>
              `<option value="${value}">${label}</option>`).join(""))).join("")}</div>
          <p class="hint">이득 배율은 특징에 따라 이득 행렬의 행과 열을 키우거나 줄입니다. 어텐션은 최근 32초의 특징을 함께 봅니다.</p>
          ${magGateHints}
          <p class="hint" data-role="trusted-roll-note" hidden>${trustedRollNote}</p>
          <p class="hint" data-role="diagnostic-note" hidden>${diagnosticNote}</p>
          <p class="hint" data-role="feature-error" role="status" hidden></p>
        </fieldset>
        <p class="hint" data-role="feature-note" hidden>${affineNote}</p>
        <p class="hint" data-role="mode"></p>
        <details class="s9-budget" open><summary>학습 예산</summary><div class="field-grid">
          ${num("pretrain_updates","사전학습 갱신 횟수",defaultPretrainUpdates,0)}${num("batch","배치 크기",128,1)}
          ${num("passes","TRAIN 반복 횟수",1,1)}${num("rounds","실행 라운드","",1)}
          ${num("warmup","이득만 학습할 라운드 (warmup)",100,0)}${num("validate_every","검증 간격 (라운드)",200,1)}
          ${num("threads","CPU 스레드",1,1)}${num("cache_mib","창 캐시 상한 (MiB)",defaultCacheMib,0)}
        </div></details>
        <p class="hint">학습 중에는 VALID 전체로 모델을 선택하고, 선택이 끝나면 이 PC에서 TEST 전체를 평가합니다.</p>
        <p class="hint" data-role="plan"></p>
        <button type="submit" class="button primary" disabled>학습 시작</button>
        <p class="history-notice" role="status" data-role="notice"></p>
      </form>
      <div class="s9-history">
        ${select("job","학습 기록")}
        <div class="dc-actions"><button type="button" class="button secondary" data-action="refresh">목록 새로고침</button>
        ${single ? '<test-graph-arrays data-id="all"></test-graph-arrays>' : ""}
        <button type="button" class="button secondary" data-action="cancel" hidden>학습 중단</button></div>
        <p role="status" class="hint" data-role="progress"></p><div class="dc-actions" data-role="evaluation-actions"></div>

        <div data-role="curve"></div><button type="button" class="button secondary" data-action="import-curve" hidden>곡선만 가져오기</button>
        <div data-role="gyro-correction"></div>
      </div></details>`;
    const q = selector => host.querySelector(selector);
    const form = q("form"), box = q(".s9-box"), submit = q('[type="submit"]');
    const placement = window.ClusterPlacement.mount(submit, "train_single");
    let localCpu = null;
    const input = key => q(`[name="${key}"]`);
    const role = key => q(`[data-role="${key}"]`);
    const button = key => q(`[data-action="${key}"]`);
    const setField = (key, show) => { q(`[data-field="${key}"]`).hidden = !show; input(key).disabled = !show; };
    input("seed").max = maxSeed;
    let info, timer, generation = 0, jobRequest = 0, reloadRequest = 0, stopped = false, sending = false;
    let sources = [], jobs = [], imported = [], loaded = false;
    let curveRun, curveRequest = 0, gyroView = null;
    const notified = new Set();
    const active = () => !stopped && host.isConnected && box.open && host.getClientRects().length > 0;
    const notice = msg => { role("notice").textContent = msg; };
    function preferred() {
      const current = getSource?.() || {};
      return current.collection_id ? "collection:" + current.collection_id : "dataset:" + (current.dataset || "");
    }
    function selectedVariant() {
      return sparseVariant(checked(role("feature-settings"), '[name="feature_sources"]:checked'),
        input("feature_control").value, input("feature_norm").value, input("injection").value);
    }
    function state() {
      const mode = input("mode").value;
      // 원시 입력 Split(C3)은 보정 NN이 없으므로 보정값 60초 대신 원시 60초로 시작한다.
      // 다른 기법으로 돌아가면, 그사이 직접 고른 값이 없을 때 보정값 60초로 되돌린다.
      const startBox = input("start");
      if (!startBox.dataset.watching) {
        startBox.dataset.watching = "1";
        for (const type of ["input", "change"]) startBox.addEventListener(type, () => { delete startBox.dataset.rawFallback; });
      }
      if (mode === "raw" && startBox.value === "calibrated60") {
        startBox.value = "raw60";
        startBox.dataset.rawFallback = "1";
      } else if (mode !== "raw" && startBox.dataset.rawFallback) {
        if (startBox.value === "raw60") startBox.value = "calibrated60";
        delete startBox.dataset.rawFallback;
      }
      const gain = mode !== "sensor", sensor = mode !== "raw", both = gain && sensor;
      const film = both && input("features").value === "on", variant = selectedVariant();
      const trusted = input("start").value === "trusted60";
      const roll = film && variant.feature_control === "batch_roll";
      input("feature_control").querySelector('[value="batch_roll"]').disabled = trusted;
      role("trusted-roll-note").hidden = !trusted || !film;
      const reason = roll ? trustedRollNote : trustedReason(mode === "frozen", info, input("profile").value);
      document.getElementById(host.id + "-start-note").textContent = [startNote, reason, missingStartNote(info)].filter(Boolean).join(" ");
      for (const option of input("start").options) {
        option.disabled = recordedStart(option.value) ? !info?.recorded_starts?.includes(option.value)
          : option.value === "trusted60" ? Boolean(reason) : Boolean(option.value && option.value !== "raw60" && mode !== "frozen" && !(mode === "sensor" && option.value === "calibrated60"));
      }
      const invalidStart = input("start").selectedOptions[0]?.disabled;
      const stateError = updateInitialFields(q("[data-initial-fields]"), [input("start").value], info, true);
      input("start").setAttribute("aria-invalid", String(Boolean(invalidStart)));
      role("start-error").hidden = !invalidStart || (trusted && roll) || recordedStart(input("start").value);
      const reuse = both && Boolean(input("pretrained").value);
      setField("features", false); setField("pretrained", false); setField("pretrain_updates", sensor && !reuse);
      const saved = reuse && info?.pretrained?.find(run => run.id === input("pretrained").value);
      for (const [key, spec] of Object.entries(calibration)) {
        if (spec.jointOnly) {
          setField(key, mode === "joint");
          continue;
        }
        setField(key, sensor);
        if (saved) input(key).value = saved.options?.[key] ?? "legacy";
        input(key).disabled = !sensor || reuse;
      }
      const usesCNN = sensor && input("gyro_nn").value !== "affine";
      const dt = input("gyro_dt_input");
      dt.disabled = !usesCNN || reuse;
      if (!usesCNN || reuse) dt.checked = Boolean(usesCNN && saved?.options?.gyro_dt_input);
      const scales = scaleForm(q("[data-scales]"), usesCNN, gain);
      const gate = gateState(form, mode === "frozen", film && variant.injection === "gain_sigmoid", info, input("profile").value);
      role("disturbance-hint").hidden = mode !== "joint";
      role("feature-settings").disabled = !film;
      role("feature-settings").hidden = !film;

      role("feature-note").hidden = !(both && input("gyro_nn").value === "affine");
      role("diagnostic-note").hidden = !film || !diagnostic(variant);
      const uncapped = sensor && uncappedModes.includes(input("gyro_nn").value);
      role("uncapped-note").hidden = !uncapped;
      role("uncapped-note").textContent = uncapped ? uncappedNoteFor(input("gyro_nn").value) : "";
      let featureError = "";
      if (film && variant.feature_sources?.length === 0) featureError = "전달 특징을 하나 이상 선택하세요.";
      else if (film && uncapped && variant.feature_sources?.includes("calibrator")) featureError = uncappedNoteFor(input("gyro_nn").value);
      else if (film && variant.feature_control === "batch_roll") featureError = batchRollError(info, input("batch").valueAsNumber);
      role("feature-error").textContent = featureError;
      role("feature-error").hidden = !featureError;
      input("pretrain_updates").min = gain ? 0 : 1;
      for (const key of ["rounds","passes","validate_every"]) setField(key, gain);
      setField("warmup", mode === "joint");
      role("mode").textContent = {joint:"warmup 이후 매 라운드에서 이득망을 먼저 갱신하고 센서망을 갱신합니다.",
        frozen:"사전학습한 센서를 고정하고 Split 이득망을 갱신합니다.",
        raw:"원시 센서 측정값으로 Split 이득망을 학습합니다.",
        sensor:"VALID 손실이 가장 낮은 센서를 저장합니다. 다른 Split 학습에서 재사용할 수 있습니다."}[mode];
      const total = info ? Math.ceil(info.train_windows / input("batch").valueAsNumber) *
        ((info.window_s - (startsAtZero(input("start").value) ? 0 : 60)) / 10) * input("passes").valueAsNumber : 0;
      const rounds = input("rounds").value === "" ? total : input("rounds").valueAsNumber;
      const invalid = gain && info && (rounds > total || (mode === "joint" && rounds <= input("warmup").valueAsNumber));
      role("plan").textContent = !info ? "" : !gain ? "센서 사전학습 후 종료" :
        (invalid ? `실행 라운드는 전체 ${total} 이하이고 연계 학습에서는 warmup보다 커야 합니다.` :
          `10초 구간 · 전체 ${total}라운드 중 ${rounds}라운드 실행`);
      const seedOK = validSeed(input("seed").valueAsNumber);
      role("seed-note").hidden = seedOK;
      submit.disabled = sending || !info || Boolean(info.unavailable_reason) || !info.profiles.includes(input("profile").value) ||
        !input("start").value || invalidStart || Boolean(stateError || scales.error) || Boolean(invalid) || !seedOK || Boolean(featureError) || Boolean(gate.error) ||
        (reuse && input("pretrained").value === "unavailable");
    }
    function unavailable(control, label) {
      const option = new Option(label, "unavailable", false, true);
      option.disabled = true;
      control.append(option);
      control.value = option.value;
    }
    function reusable(previous = "", digest) {
      const runs = (info?.pretrained || []).filter(r => r.profile === input("profile").value);
      input("pretrained").replaceChildren(new Option("이번 실행에서 사전학습",""),
        ...runs.map(r => new Option(`${methodLabel(r)} · 선택 step ${r.selected_step ?? "—"}`, r.id)));
      if (previous && !runs.some(r => r.id === previous && r.checkpoint_sha256 === digest)) {
        unavailable(input("pretrained"), "이전 가중치가 변경되었거나 없습니다 · 다시 선택");
      } else if (previous) input("pretrained").value = previous;
    }
    async function loadSource() {
      const seq = ++generation;
      const keep = info && info.kind + ":" + info.id === input("source").value;
      const profile = keep ? input("profile").value : "", previousWeights = keep ? input("pretrained").value : "";
      const digest = info?.pretrained?.find(r => r.id === previousWeights)?.checkpoint_sha256;
      role("gracefo-info").replaceChildren();
      info = null; input("profile").replaceChildren(); reusable(); state();
      const src = sources.find(s => s.kind + ":" + s.id === input("source").value);
      if (!src) { role("source").textContent = "학습할 데이터셋이나 저장된 묶음을 선택하세요."; return; }
      role("source").textContent = "분할과 센서 프로파일 확인 중…";
      try {
        const row = src.asset_id ? src : await api("/api/stage9/source?" + new URLSearchParams({kind:src.kind, id:src.id}));
        if (seq !== generation || stopped) return;
        info = row;
        if (!keep) input("start").value = row.gracefo ? "nominal" : "calibrated60";
        configureScales(q("[data-scales]"), row, keep);
        role("gracefo-info").innerHTML = window.GracefoData?.markup(row.gracefo) || "";
        input("profile").replaceChildren(...row.profiles.map(p => new Option(p,p)));
        if (profile && row.profiles.includes(profile)) input("profile").value = profile;
        else if (profile) unavailable(input("profile"), "이전 프로파일이 없습니다 · 다시 선택");
        else if (row.profiles.includes("MTI2_COMMON_SPEC")) input("profile").value = "MTI2_COMMON_SPEC";
        role("source").textContent = row.unavailable_reason || `${row.window_s}초 창 · TRAIN ${row.train_windows.toLocaleString()}개 · 선택 VALID ${row.validation_windows}개`;
        reusable(previousWeights, digest); state();
      } catch (e) { if (seq === generation && !stopped) role("source").textContent = e.message; }
    }
    async function showCurve(id, seq, pending = false) {
      if (!id || stopped || seq !== jobRequest) return;
      const request = ++curveRequest;
      const host = role("curve");
      if (curveRun !== id) host.textContent = "학습 곡선을 읽고 있습니다.";
      curveRun = id;
      try {
        const curve = await window.TrainingCurves.load(id);
        if (stopped || seq !== jobRequest || request !== curveRequest) return;
        window.TrainingCurves.show(host, curve, id);
        button("import-curve").hidden = !(curve.source === "imported" && curve.curve_available === false &&
          imported.some(run => run.id === id && run.asset_id));
      } catch (error) {
        if (!stopped && seq === jobRequest && request === curveRequest)
          host.textContent = pending && error.status === 404 ? "첫 학습 기록을 기다립니다." : error.message;
      }
    }
    function showGyro(run, state, seq) {
      // 같은 실행과 TEST 상태면 다시 그리지 않아 펼친 칸과 고른 창을 유지한다.
      const key = run + ":" + state;
      if (stopped || seq !== jobRequest || gyroView === key) return;
      gyroView = key;
      window.GyroCorrection?.show(role("gyro-correction"), run);
    }
    async function inspect(notify = false) {
      clearTimeout(timer);
      const seq = ++jobRequest, id = input("job").value;
      button("cancel").hidden = true;
      button("import-curve").hidden = true;
      if (input("job").dataset.view !== id) {
        input("job").dataset.view = id;
        curveRun = null;
        role("curve").replaceChildren();
        role("gyro-correction").replaceChildren();
        gyroView = null;
      }
      role("evaluation-actions").replaceChildren();
      if (!id) { role("progress").textContent = "저장된 학습 기록이 없습니다."; return; }
      const importedRun = imported.find(run => run.id === id);
      if (importedRun) {
        const count = importedRun.selected_validation_windows;
        role("progress").textContent = "노드에서 가져온 학습 실행" +
          (Number.isInteger(count) ? ` · 모델 선택 VALID ${count}창` : "");
        await showCurve(id, seq);
        showGyro(id, "imported", seq);
        role("progress").textContent += " · " + window.ModelEvaluation.settingsText(importedRun);
        window.ModelEvaluation.actions(role("evaluation-actions"), [{run:id, label:importedRun.name}]);
        return;
      }
      try {
        const job = await api("/api/stage9/jobs/" + encodeURIComponent(id));
        if (stopped || seq !== jobRequest) return;
        const evaluating = ["queued","running"].includes(job.test_evaluation?.state);
        const test = job.test_evaluation;
        const parts = [evaluating ? (test.total == null ? "TEST 평가 중" : window.ModelEvaluation.progress(test.done, test.total))
          : names[job.status] || job.status], p = job.progress || {}, r = job.result || {};
        if (p.round != null) parts.push(`이득 학습 ${p.round}/${job.request.rounds}라운드`);
        else if (p.pretrain_step != null) parts.push(`센서 사전학습 ${p.pretrain_step}/${job.request.pretrain_updates}회`);
        else if (job.status === "running" && !job.evaluation && !evaluating) parts.push("입력 준비·TRAIN 정규화");
        if (job.gracefo && job.status === "done" && Number.isInteger(job.source?.validation_windows))
          parts.push(`모델 선택 VALID ${job.source.validation_windows}창`);
        if (r.best_round != null) parts.push(`선택 라운드 ${r.best_round}`);
        if (r.selected_step != null) parts.push(`사전학습 선택 step ${r.selected_step}`);
        if (job.status === "done") parts.push(window.ModelEvaluation.settingsText(job));
        const options = optionLabel(job.request, false, job.request.mode !== "raw");
        if (options) parts.push(options);
        if (job.error) parts.push(errorText(job.error));
        if (job.worker_log) parts.push("작업 기록 파일 · " + job.worker_log);
        role("progress").textContent = parts.join(" · ");
        input("job").selectedOptions[0].textContent = jobLabel(job);
        window.ModelEvaluation.actions(role("evaluation-actions"), [window.ModelEvaluation.forJob(job)], {refresh:() => inspect()});
        const pending = ["queued","running"].includes(job.status) || evaluating;
        button("cancel").hidden = !["queued","running"].includes(job.status);
        button("cancel").dataset.job = evaluating && job.evaluation_job_id || job.id;
        button("cancel").textContent = evaluating ? "평가 중단" : "학습 중단";
        if (job.run_id && job.kind !== "evaluate_model") await showCurve(job.run_id, seq, pending);
        if (job.status === "done" && job.run_id && job.kind !== "evaluate_model")
          showGyro(job.run_id, test?.state || "missing", seq);
        if (stopped || seq !== jobRequest) return;
        if (pending && active()) timer = setTimeout(() => inspect(true), 1800);
        if (job.status === "done" && notify && !notified.has(job.id)) {
          notified.add(job.id);
          if (info && job.request.mode === "sensor") await loadSource();
          await onComplete?.(job.run_id);
        }
      } catch (e) { if (!stopped && seq === jobRequest) role("progress").textContent = e.message; }
    }
    async function reload(follow = false) {
      const seq = ++reloadRequest;
      try {
        const [data] = await Promise.all([api("/api/stage9"), loadOptionDefaults()]);
        if (seq !== reloadRequest || stopped) return;
        const old = input("source").value, job = input("job").value;
        sources = await window.ClusterPlacement.sources(placement, data.sources); jobs = data.jobs;
        if (seq !== reloadRequest || stopped) return;
        if (Number.isInteger(data.cpu_count)) localCpu = data.cpu_count;
        watchPlacementThreads(placement, input("threads"), () => localCpu);
        input("source").replaceChildren(...sources.map(s => new Option(s.label, s.kind + ":" + s.id)));
        const preferredKey = follow || !old ? preferred() : old;
        const all = Array.from(input("source").options, o => o.value);
        if (all.includes(preferredKey)) input("source").value = preferredKey;
        else if (old || (follow && loaded)) unavailable(input("source"), "선택한 데이터가 없습니다 · 다시 선택");
        else if (all.includes("dataset:project-600s")) input("source").value = "dataset:project-600s";
        imported = data.imported_runs || [];
        input("job").replaceChildren(...jobs.map(j => new Option(jobLabel(j), j.id)),
          ...imported.map(r => new Option((r.name || r.id) + " · 노드에서 가져옴", r.id)));
        if (jobs.some(j => j.id === job) || imported.some(r => r.id === job)) input("job").value = job;
        loaded = true;
        await Promise.all([loadSource(), inspect(true)]);
      } catch(e) {
        if (!stopped && seq === reloadRequest) notice(e.status === 404 || e.message.includes("404")
          ? "현재 서버에 모델 학습 API가 로드되지 않았습니다. 진행 중인 작업이 끝난 후 서버를 다시 시작하세요."
          : e.message);
      }
    }
    form.oninput = state;
    input("source").onchange = loadSource;
    input("profile").onchange = () => { reusable(); state(); };
    input("job").onchange = () => inspect(true);
    button("follow").onclick = () => reload(true);
    button("refresh").onclick = () => reload();
    button("import-curve").onclick = async () => {
      const run = imported.find(r => r.id === input("job").value);
      if (!run) return;
      const seq = jobRequest, control = button("import-curve");
      control.disabled = true;
      try {
        const {csrf} = await api("/api/cluster/session");
        const result = await api("/api/cluster/import", {method:"POST",
          headers:{"Content-Type":"application/json", "X-Orbit-CSRF":csrf},
          body:JSON.stringify({kind:"training_result", asset_id:run.asset_id, curve_only:true})});
        if (seq !== jobRequest || stopped) return;
        if (result.curve_available) await inspect();
        else role("progress").textContent = "원본 노드에 게시된 학습 곡선이 없습니다.";
      } catch (error) { if (seq === jobRequest && !stopped) role("progress").textContent = error.message; }
      finally { control.disabled = false; }
    };
    button("cancel").onclick = async () => {
      try { await post("/api/stage9/jobs/" + encodeURIComponent(button("cancel").dataset.job) + "/cancel", {}); await inspect(); }
      catch(e) { notice(e.message); }
    };
    form.onsubmit = async event => {
      event.preventDefault();
      if (submit.disabled || !form.reportValidity()) return;
      const v = key => input(key).value, n = key => input(key).valueAsNumber;
      const selected = info.pretrained.find(r => r.id === v("pretrained"));
      const payload = {source_kind:info.kind, source_id:info.id, profile:v("profile"), mode:v("mode"), start:v("start"), name:v("name"),
        features:!input("features").disabled && v("features") === "on", batch:n("batch"), threads:n("threads"), cache_mib:n("cache_mib")};
      Object.assign(payload, scaleForm(q("[data-scales]"), payload.mode !== "raw" && v("gyro_nn") !== "affine",
        payload.mode !== "sensor").options);
      if (input("gyro_dt_input").checked) payload.gyro_dt_input = "normalized";
      if (payload.features) Object.assign(payload, selectedVariant());
      if (recordedStart(payload.start)) payload.initial_state = initialStateValues(q("[data-initial-fields]"));
      if (v("mag_gate") !== "none") Object.assign(payload, {mag_gate:v("mag_gate"), mag_gate_training:v("mag_gate_training")}, gateSettingValues(form));
      if (n("seed") !== defaultSeed) payload.seed = n("seed");
      if (payload.mode !== "raw") for (const [key, spec] of Object.entries(calibration)) {
        if ((!spec.jointOnly || payload.mode === "joint") && v(key) !== calibrationDefaults[key]) payload[key] = v(key);
      }
      for (const key of ["pretrain_updates","passes","rounds","warmup","validate_every"]) {
        if (!input(key).disabled) payload[key] = v(key) === "" ? null : n(key);
      }
      if (!input("pretrained").disabled && selected) {
        payload.pretrained = selected.id; payload.pretrained_sha256 = selected.checkpoint_sha256;
      }
      sending = true; state(); notice("");
      try {
        const remote = window.ClusterPlacement.intercept(submit, payload, info);
        if (remote) return await remote;
        if (!await window.ClusterPlacement.confirmLocal(payload) || stopped) return;
        const job = await post("/api/stage9/jobs", payload);
        if (stopped) return;
        input("job").prepend(new Option(job.name, job.id)); input("job").value = job.id;
        await inspect(true);
      } catch(e) { notice(e.message); }
      finally { sending = false; if (!stopped) state(); }
    };
    const wake = () => {
      if (!active()) {
        clearTimeout(timer);
        if (placement.target?.value) { placement.target.value = ""; placement.target.onchange?.(); }
        return;
      }
      if (!loaded) reload(true); else inspect(true);
    };
    box.ontoggle = wake;
    const observer = new IntersectionObserver(wake);
    observer.observe(host);
    instances.set(host, () => { stopped = true; observer.disconnect(); clearTimeout(timer); });
    state();
  }
  return {mount, unmount, methodLabel, optionLabel, loadOptionDefaults, calibration, defaultSeed, defaultGroupSeeds,
    defaultPretrainUpdates, defaultCacheMib, watchPlacementThreads, validSeed, seedRange,
    scaleFields, configureScales, scaleForm, scaleLabel, recordedLabels, recordedStart, startsAtZero, initialStateFields, initialStateValues, updateInitialFields,
    missingStartReason, missingStartNote, stateDescription,
    sourceChecks, featureSettings, featureDefaults, sparseVariant, variantLabel, filmMethod, filterCounts, batchRollError,
    trainingRowLabels, startChoices, startLabel, startWarning, sensorStartLabel, startNote, uncappedNote, uncappedNoteFor, uncappedModes,
    shownChoices, evaluationText, errorText,
    checked, diagnostic, diagnosticNote, affineNote, magGateHints, calibrationDefaults, disturbanceHint, disturbanceLabel,
    gateLabel, gateFields, gateState, trustedReason, trustedRollNote};
})();
