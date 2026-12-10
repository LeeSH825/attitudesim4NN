"use strict";

const noTorquerTermText = "토커 항 없음 (이 시뮬레이션에는 토커 전류가 없음)";

// 설정 파일의 원래 단위로 표시한다. 교차축 계수만 입력 순서가 XY, XZ, YZ다.
const sensorModelLabels = {
  rng_id: "프로파일 공통 난수 ID",
  reference_C: "계수 기준 온도 (°C)",
  sunlit_C: "일조 목표 온도 (°C)",
  eclipse_C: "식 구간 목표 온도 (°C)",
  tau_s: "열 시상수 (s)",
  noise_asd_deg_s_sqrt_hz: "백색 잡음 밀도 (°/s/√Hz)",
  noise_rms_uT: "백색 잡음 RMS (µT)",
  b0_deg_s: "기준 바이어스 (°/s)",
  b0_uT: "기준 바이어스 (µT)",
  scale_percent: "감도 오차 (%)",
  kb_deg_s_per_C: "바이어스 온도 계수 (°/s/°C)",
  kb_uT_per_C: "바이어스 온도 계수 (µT/°C)",
  ks_percent_per_C: "감도 온도 계수 (%/°C)",
  cross_percent: "교차축 감도 (%)",
  cross_deg: "교차축 각도 (°)",
  slow_bias_sd_deg_s: "느린 바이어스 표준편차 (°/s)",
  slow_bias_sd_uT: "느린 바이어스 표준편차 (µT)",
  slow_bias_tau_s: "느린 바이어스 상관 시간 (s)",
  platform_sunlit_uT: "태양전지 전류 자기장 (µT)",
  platform_heater_uT: "히터 전류 자기장 (µT)",
  heater_period_s: "히터 주기 (s)",
  heater_duty: "히터 작동 비율 (0–1)",
  heater_phase_s: "히터 시작 위상 (s)",
  gyro_asd_deg_s_sqrt_hz: "자이로 백색 잡음 밀도 (°/s/√Hz)",
  mag_output_rms_uT: "자력계 백색 잡음 RMS (µT)",
};
const modelScalarKeys = new Set([
  "rng_id", "reference_C", "sunlit_C", "eclipse_C", "tau_s", "noise_asd_deg_s_sqrt_hz",
  "noise_rms_uT", "slow_bias_tau_s", "heater_period_s", "heater_duty", "heater_phase_s",
  "gyro_asd_deg_s_sqrt_hz", "mag_output_rms_uT",
]);

function sensorModelField(key, value) {
  if (key === "matrix_A" || key === "torquer_C_uT_per_mA") return sensorMatrix(key, value);
  const nonlinear = /^nonlinear_a([23])_uT_at_(.+)uT$/.exec(key);
  const knownTitle = nonlinear ? `${nonlinear[2]} µT에서 ${nonlinear[1]}차 비선형 오차 (µT)` : sensorModelLabels[key];
  // 새 센서가 등록한 숫자 계수도 표시한다. 단위·축 이름이 정해지면 위 표에서 지정한다.
  if (!knownTitle && typeof value !== "number" && !(Array.isArray(value) && value.length && value.every(Number.isFinite)))
    return "";
  const title = knownTitle || key;
  const nonnegative = /^(?:noise_|slow_bias_sd_|gyro_asd_|mag_output_rms_)/.test(key);
  const positive = ["tau_s", "slow_bias_tau_s", "heater_period_s"].includes(key);
  let limits = `step="any"`;
  if (key === "rng_id") limits = `step="1" min="0" max="${Number.MAX_SAFE_INTEGER}"`;
  else if (key === "heater_duty") limits += ' min="0" max="1"';
  else if (nonnegative || positive) limits += ' min="0"';
  function input(current, index) {
    return `<input type="number" required ${limits} data-param="${esc(key)}"` +
      `${positive ? ' data-positive' : ''}${index === undefined ? "" : ` data-axis="${index}"`} value="${esc(current)}">`;
  }
  if (modelScalarKeys.has(key) || typeof value === "number")
    return `<label class="field"><span>${esc(title)}</span>${input(value)}</label>`;
  const axes = Array.isArray(value) && value.length !== 3 ? value.map((_, i) => i + 1) :
    key.startsWith("cross_") ? ["XY", "XZ", "YZ"] : ["X", "Y", "Z"];
  return `<fieldset class="sensor-vector wide"><legend>${esc(title)}</legend><div class="sensor-axes">${
    axes.map((axis, i) => `<label>${axis}${input(value?.[i], i)}</label>`).join("")
  }</div></fieldset>`;
}

function sensorModelSection(key, title, values, open = false) {
  return `<details class="fold" data-model-section="${esc(key)}"${open ? " open" : ""}><summary>${esc(title)}</summary>${
    grid(Object.entries(values).map(([name, value]) => sensorModelField(name, value)).join(""))
  }</details>`;
}

function sensorRate(kind) {
  // 센서 카드를 제거해도 두 참값을 계속 생성한다.
  return get(kind)?.value ?? state.sensorRates[kind];
}

function sensorRateField(kind) {
  if (!Object.hasOwn(state.sensorRates, kind)) return "";
  return field(esc(kind), "샘플링 주파수 (Hz)", state.sensorRates[kind], "number",
    'data-sensor-rate step="1" min="1" required');
}

function isGracefoProfile(name) {
  return Object.hasOwn(state.options.choices.gracefo_sensor_profiles ?? {}, name);
}

function hasTorquerCoefficients(profile) {
  return profile?.mag?.torquer_C_uT_per_mA?.some(row => row.some(value => value !== 0));
}

function syncSensorRateHints(channel) {
  const names = [...channel.querySelectorAll("[data-channel-profile]")].map(select => select.value);
  channel.querySelector("[data-gracefo-rate]").hidden = !names.some(isGracefoProfile);
  const notice = channel.querySelector("[data-torquer-term]");
  if (notice) notice.hidden = !names.some(name => hasTorquerCoefficients(state.sensorProfiles[name]));
}

function readSensorRates() {
  const rates = {};
  for (const kind of Object.keys(state.sensorRates)) {
    const rate = Number(sensorRate(kind));
    if (!Number.isSafeInteger(rate) || rate < 1) {
      revealField(get(kind) ?? get("manage-sensors"));
      throw new Error(`${kind} 센서 카드의 샘플링 주파수에 양의 정수를 입력하세요.` +
        (get(kind) ? "" : " 센서 추가·제거에서 해당 카드를 다시 추가할 수 있습니다."));
    }
    rates[kind + "_rate_hz"] = rate;
  }
  return validateSensorRates(rates);
}

function validateSensorRates(rates) {
  if (![rates?.gyro_rate_hz, rates?.mag_rate_hz].every(hz => Number.isSafeInteger(hz) && hz > 0))
    throw new Error("자이로와 자력계에 양의 정수 Hz를 입력하세요.");
  if (rates.gyro_rate_hz % rates.mag_rate_hz !== 0)
    throw new Error("자이로 샘플링 주파수는 자력계 주파수의 정수배여야 합니다.");
  return rates;
}

// 한 센서에 프로파일을 여러 개 고르면 같은 참값에서 프로파일마다 측정값을 만든다.
function sensorProfileRow(type, selection, index, count) {
  const kind = esc(type.id);
  const name = count > 1 ? `${esc(type.label)} 프로파일 ${index + 1}` : `${esc(type.label)} 프로파일`;
  return `<div class="sensor-profile-row" data-sensor-row>
    <label class="field"><span>센서 프로파일</span><select data-channel-profile required aria-label="${name}">
      ${type.profiles.map(profile => opt(profile, profile, selection.profile)).join("")}
    </select></label>
    <div class="sensor-channel-actions"><button type="button" class="mini-button" data-edit-sensor="${kind}"
      aria-label="${name} 계수 편집" aria-haspopup="dialog" aria-controls="sensor-profile-dialog">계수 편집</button>
      ${type.supports_temperature ? `<label><input type="checkbox" data-channel-temperature${selection.use_temperature ? " checked" : ""}>
        온도 효과 적용</label>` : ""}
      ${count > 1 ? `<button type="button" class="mini-button" data-remove-profile aria-label="${name} 빼기">빼기</button>` : ""}
    </div></div>`;
}

function sensorChannelEditor(type, rows) {
  const kind = esc(type.id);
  const full = rows.length >= type.profiles.length;
  return `<fieldset class="sensor-channel" data-sensor-channel="${kind}"><legend>${esc(type.label)}</legend>
    ${rows.map((row, index) => sensorProfileRow(type, row, index, rows.length)).join("")}
    ${sensorRateField(type.id)}
    <p class="hint" data-gracefo-rate hidden>GRACE-FO 실측 자이로는 공칭 8 Hz이며 표본 간격이 불규칙합니다. 시나리오 표본은 입력한 주파수로 균일하게 생성합니다.</p>
    ${type.id === "mag" ? `<p class="hint" data-torquer-term hidden>${noTorquerTermText}</p>` : ""}
    <div class="sensor-channel-actions"><button type="button" class="mini-button" data-add-profile="${kind}"${full ? " disabled" : ""}
      aria-label="${esc(type.label)} 프로파일 추가">프로파일 추가</button>
      <button type="button" class="mini-button" data-remove-sensor="${kind}" aria-label="${esc(type.label)} 제거">제거</button>
    </div></fieldset>`;
}

function renderSensorChannels(kinds) {
  const types = state.options.choices.stage3_sensor_types;
  get("stage3-profiles").innerHTML = types.filter(type => kinds.includes(type.id)).map(type =>
    sensorChannelEditor(type, state.sensorChannelProfiles[type.id].map(profile => ({
      profile, use_temperature: type.supports_temperature && state.sensorProfiles[profile][type.id].use_temperature,
    })))
  ).join("") + Object.keys(state.sensorRates).filter(kind => !kinds.includes(kind)).map(kind =>
    `<fieldset class="sensor-channel"><legend>${kind === "gyro" ? "자이로" : "자력계"} 참값</legend>${sensorRateField(kind)}</fieldset>`).join("");
  get("stage3-profiles").querySelectorAll("[data-sensor-channel]").forEach(syncSensorRateHints);
  get("stage3-no-sensors").hidden = kinds.length > 0;
}

function rememberSensorRows(channel) {
  state.sensorChannelProfiles[channel.dataset.sensorChannel] =
    [...channel.querySelectorAll("[data-channel-profile]")].map(select => select.value);
}

function addSensorProfile(button) {
  const kind = button.dataset.addProfile;
  const channel = button.closest("[data-sensor-channel]");
  rememberSensorRows(channel);
  const type = state.options.choices.stage3_sensor_types.find(type => type.id === kind);
  const used = state.sensorChannelProfiles[kind];
  const next = type.profiles.find(profile => !used.includes(profile));
  if (!next) return;
  used.push(next);
  renderSensorChannels(Object.keys(selectedSensorChannels()));
  [...get("stage3-profiles").querySelectorAll(`[data-sensor-channel="${CSS.escape(kind)}"] [data-channel-profile]`)].at(-1)?.focus();
}

function removeSensorProfile(button) {
  const channel = button.closest("[data-sensor-channel]");
  const kind = channel.dataset.sensorChannel;
  const index = [...channel.querySelectorAll("[data-sensor-row]")].indexOf(button.closest("[data-sensor-row]"));
  rememberSensorRows(channel);
  state.sensorChannelProfiles[kind].splice(index, 1);
  renderSensorChannels(Object.keys(selectedSensorChannels()));
  get("stage3-profiles").querySelector(`[data-add-profile="${CSS.escape(kind)}"]`)?.focus();
}

function openSensorList(button) {
  const selected = selectedSensorChannels();
  get("sensor-list-choices").innerHTML = state.options.choices.stage3_sensor_types.map(type =>
    `<label><input type="checkbox" name="sensor" value="${esc(type.id)}"${Object.hasOwn(selected, type.id) ? " checked" : ""}>
      ${esc(type.label)}</label>`
  ).join("");
  button.focus();
  get("sensor-list-dialog").showModal();
}

function installSensorListDialog() {
  const dialog = get("sensor-list-dialog");
  get("sensor-list-cancel").addEventListener("click", () => dialog.close());
  get("sensor-list-form").addEventListener("submit", event => {
    event.preventDefault();
    const kinds = new FormData(event.currentTarget).getAll("sensor");
    renderSensorChannels(kinds);
    setError("submit-error", "");
    dialog.close();
    sync();
  });
}

// 프로파일 하나는 기존 요청과 같은 객체로, 둘 이상은 목록으로 보낸다.
function selectedSensorChannels() {
  const entries = [];
  for (const channel of document.querySelectorAll("#stage3-profiles [data-sensor-channel]")) {
    const rows = [...channel.querySelectorAll("[data-sensor-row]")].map(row => ({
      profile: row.querySelector("[data-channel-profile]").value,
      use_temperature: row.querySelector("[data-channel-temperature]")?.checked ?? false,
    }));
    entries.push([channel.dataset.sensorChannel, rows.length === 1 ? rows[0] : rows]);
  }
  return Object.fromEntries(entries);
}

function sensorChannelChoices(channels) {
  return Object.entries(channels).flatMap(([kind, entry]) =>
    (Array.isArray(entry) ? entry : [entry]).map(choice => [kind, choice]));
}

function channelProfileNames(channels) {
  return [...new Set(sensorChannelChoices(channels).map(([, choice]) => choice?.profile))];
}

function sensorMatrix(key, values) {
  const torquer = key === "torquer_C_uT_per_mA";
  const title = torquer ? "기록된 토커 전류 계수 (µT/mA)" : "자력계 전체 응답 행렬 (무차원)";
  const columns = torquer ? ["1A", "2A", "3A", "1B", "2B", "3B"] : ["x", "y", "z"];
  return `<table class="wide"><caption>${title}</caption><thead><tr><th>출력축</th>${columns.map(c =>
    `<th scope="col">${c}</th>`).join("")}</tr></thead><tbody>` + values.map((row, i) =>
    `<tr><th scope="row">${"xyz"[i]}</th>${row.map(v => `<td>${esc(String(v))}</td>`).join("")}</tr>`).join("") + "</tbody></table>";
}

function gracefoProfileTables(profiles) {
  return Object.entries(profiles || {}).map(([name, {mag}]) =>
    `<details class="run-settings gracefo-profile"><summary>${esc(name)}</summary>` +
    sensorMatrix("matrix_A", mag.matrix_A) + sensorMatrix("torquer_C_uT_per_mA", mag.torquer_C_uT_per_mA) +
    "</details>").join("");
}

function sensorModelEditor(model) {
  if (!model) return hint("센서 모델 계수를 편집하려면 웹 서버를 다시 시작하고 새로고침하세요.");
  const native = model.schema === "bee1012-sensor-model-v1";
  const shared = native ? sensorModelSection("temperature", "공통 온도 모델 · 일조와 식", {
    reference_C: model.reference_C,
    sunlit_C: model.temperature.sunlit_C,
    eclipse_C: model.temperature.eclipse_C,
    tau_s: model.temperature.tau_s,
  }) : "";
  return `<div id="sensor-model-editor">${shared}<button type="button" class="mini-button" id="sensor-model-reset">모든 센서 모델 기본값 복원</button></div>`;
}

function resetSensorModel() {
  const model = state.options.choices?.stage3_sensor_model;
  state.sensorProfiles = model ? structuredClone(model.profiles) : {};
  if (!get("stage3-profiles")) return;
  const defaults = state.settings.stage3.sensors;
  state.sensorChannelProfiles = {};
  // 제거한 종류를 다시 추가하면 마지막 프로파일 목록과 편집한 계수를 사용한다.
  for (const type of state.options.choices.stage3_sensor_types) {
    const entry = defaults[type.id] ?? type.default_selection;
    const choices = Array.isArray(entry) ? entry : [entry];
    state.sensorChannelProfiles[type.id] = choices.map(choice => choice.profile);
    if (type.supports_temperature)
      for (const choice of choices)
        state.sensorProfiles[choice.profile][type.id].use_temperature = choice.use_temperature;
  }
  renderSensorChannels(Object.keys(defaults));
  for (const input of document.querySelectorAll("#sensor-model-editor [data-param]"))
    input.value = input.defaultValue;
}

function syncTemperatureControls() {
  // 선택을 바꿨다가 같은 모델로 돌아오면 그 센서에서 편집한 값을 다시 표시한다.
  for (const row of document.querySelectorAll("#stage3-profiles [data-sensor-row]")) {
    const input = row.querySelector("[data-channel-temperature]");
    if (!input) continue;
    const name = row.querySelector("[data-channel-profile]").value;
    input.checked = state.sensorProfiles[name][row.closest("[data-sensor-channel]").dataset.sensorChannel].use_temperature;
  }
}

function openSensorProfile(button) {
  const kind = button.dataset.editSensor;
  const type = state.options.choices.stage3_sensor_types.find(type => type.id === kind);
  const name = button.closest("[data-sensor-row]").querySelector("[data-channel-profile]").value;
  const profile = state.sensorProfiles[name];
  const fields = state.options.choices.stage3_sensor_model.schema === "bee1012-sensor-model-v1"
    ? sensorModelSection(kind, type.label + " 계수", profile[kind], true)
    : grid(sensorModelField(type.legacy_field, profile[type.legacy_field]));
  const dialog = get("sensor-profile-dialog");
  dialog.dataset.profile = name;
  get("sensor-profile-title").textContent = type.label + " · " + name;
  get("sensor-profile-fields").innerHTML = sensorModelField("rng_id", profile.rng_id) + fields;
  setError("sensor-profile-error", "");
  button.focus();  // 대화상자를 닫으면 native dialog가 이 버튼으로 포커스를 돌려준다.
  dialog.showModal();
}

function readSensorFields(container, target) {
  for (const input of container.querySelectorAll("[data-param]")) {
    const { param, axis } = input.dataset;
    const section = input.closest("[data-model-section]")?.dataset.modelSection;
    const value = input.valueAsNumber;
    const positive = input.hasAttribute("data-positive");
    if (!Number.isFinite(value) || !input.checkValidity() || (positive && value <= 0)) {
      revealField(input);
      const title = [input.closest(".sensor-vector")?.querySelector("legend").textContent,
                     input.labels[0]?.textContent.trim()].filter(Boolean).join(" ");
      throw new Error(`${title || param}에 ${
        positive ? "0보다 큰 수" : "허용 범위의 수"
      }를 입력하세요.`);
    }
    const values = section && param !== "reference_C" ? target[section] : target;
    if (axis === undefined) values[param] = value;
    else {
      if (!Array.isArray(values[param])) values[param] = [];
      values[param][Number(axis)] = value;
    }
  }
}

function checkSensorRngIds(profiles, editedId) {
  const known = new Map();
  for (const [name, profile] of Object.entries(profiles)) {
    // 개별 팝업에서는 현재 ID만 대조해, 별개의 중복 ID를 한 프로파일씩 고칠 수 있게 한다.
    if (editedId !== undefined && profile.rng_id !== editedId) continue;
    if (known.has(profile.rng_id))
      throw new Error(`${known.get(profile.rng_id)}와 ${name}의 난수 ID ${profile.rng_id}가 중복됩니다.`);
    known.set(profile.rng_id, name);
  }
}

function installSensorProfileDialog() {
  const dialog = get("sensor-profile-dialog");
  const form = get("sensor-profile-form");
  get("sensor-profile-cancel").addEventListener("click", () => dialog.close());
  form.addEventListener("input", () => setError("sensor-profile-error", ""));
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const name = dialog.dataset.profile;
    // 편집 중인 값은 팝업 안에만 둔다. 모든 검사가 끝난 뒤 적용할 때만 실행 설정에 기록한다.
    const draft = structuredClone(state.sensorProfiles[name]);
    try {
      readSensorFields(form, draft);
      const selected = channelProfileNames(selectedSensorChannels());
      if (selected.includes(name)) {
        const profiles = Object.fromEntries(selected.map((id) => [id, id === name ? draft : state.sensorProfiles[id]]));
        checkSensorRngIds(profiles, draft.rng_id);
      }
    } catch (error) {
      setError("sensor-profile-error", error.message);
      return;
    }
    state.sensorProfiles[name] = draft;
    syncTemperatureControls();
    window.DatasetBatches.scenarioChanged();
    setError("submit-error", "");
    dialog.close();
  });
}

function readSensorModel(model, names) {
  if (new Set(names).size !== names.length || names.some((name) => !Object.hasOwn(state.sensorProfiles, name)))
    throw new Error("센서 모델 목록에서 사용할 프로파일을 중복 없이 선택하세요.");
  const profiles = Object.fromEntries(names.map((name) => [name, state.sensorProfiles[name]]));
  checkSensorRngIds(profiles);
  // 고급 설정 병합이나 다음 데이터 생성 요청이 팝업에서 확정한 계수를 변경하지 않도록 복사한다.
  const copy = structuredClone({ ...model, profiles });
  readSensorFields(get("sensor-model-editor"), copy);
  return copy;
}
