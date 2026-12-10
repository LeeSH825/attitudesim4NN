"use strict";

const get = (id) => document.getElementById(id);
const esc = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;",
      }[c])
  );
const ico = (name) => `<i data-icon="${name}"></i>`;
// 태양·지구 지향은 한 대상만 추적하므로 전환 일정과 반복을 쓰지 않는다.
const singleTargetMode = (mode) => mode === "sun_pointing" || mode === "earth_pointing";
const labels = {
  tle: "TLE 기록",
  elements: "궤도 요소",
  cartesian: "상태 벡터",
  external: "외부 CSV",
  sun_pointing: "태양 지향",
  earth_pointing: "지구 지향",
  scheduled_pointing: "예약 지향",
  reaction_wheels: "반작용휠",
  j2: "지구 J2",
  point_mass: "점질량",
  wmm2025: "WMM2025",
  centered_dipole: "중심 쌍극자",
  first: "첫 번째 기록",
  on_tle_arrival: "새 TLE 수신 시 갱신 (Basilisk 전파)",
  nearest_each_sample: "매 시각 가장 가까운 TLE (SGP4)",
  index: "기록 직접 선택",
  latest_before_start: "시작 시각 이전 최신 기록",
  manual: "TLE 두 줄 입력",
  sun: "태양",
  earth: "지구 중심",
  moon: "달",
  yonsei_science_hall: "연세대학교 과학관",
  done: "완료",
  running: "생성 중",
  queued: "대기 중",
  failed: "실패",
};
const stageNames = {
  queued: "작업 대기",
  environment: "궤도·환경 생성",
  attitude: "자세·지향 생성",
  truth: "참값 신호 생성",
  sensors: "센서 데이터셋 생성",
  archive: "데이터 압축",
  done: "데이터 생성 완료",
  failed: "실행 실패",
};
Object.assign(labels, {
  mercury: "수성",
  venus: "금성",
  "mars barycenter": "화성계 질량중심",
  "jupiter barycenter": "목성계 질량중심",
  "saturn barycenter": "토성계 질량중심",
  "uranus barycenter": "천왕성계 질량중심",
  "neptune barycenter": "해왕성계 질량중심",
});
const state = {
  options: null,
  spacecraftCatalog: null,
  savingSpacecraft: false,
  stationCatalog: null,
  savingStation: false,
  tab: "orbit",
  settings: null,
  sensorProfiles: {},
  sensorChannelProfiles: {},
  sensorRates: {},
  selected: null,
  job: null,
  history: [],
  deleting: null,
  timer: 0,
  external: null,
  uploading: false,
  uploadVersion: 0,
  posting: false,
  tabJobs: 0,
  historyLimit: 200,
  historyTotal: 0,
  previewType: "field_uT",
  clockMode: "utc",
  sampleIndex: 0,
};
const labelFor = (value) => labels[value] || value;
const fmt = (value) => Number(value).toLocaleString("ko-KR");
function durationText(seconds) {
  if (!Number.isFinite(seconds)) return "—";
  if (seconds >= 86400 && seconds % 86400 === 0) return fmt(seconds / 86400) + "일";
  if (seconds >= 3600 && seconds % 3600 === 0) return fmt(seconds / 3600) + "시간";
  if (seconds >= 60 && seconds % 60 === 0) return fmt(seconds / 60) + "분";
  return fmt(seconds) + "초";
}
function displayTag(tag) {
  return tag === "BEE1012" ? "BEE-1012" : tag;
}
function field(id, title, value, type = "text", attrs = "") {
  return `<label class="field"><span>${esc(
    title
  )}</span><input id="${id}" type="${type}" value="${esc(value)}" ${attrs}></label>`;
}
function number(id, title, value, min = "", step = "any") {
  return field(
    id,
    title,
    value,
    "number",
    `step="${step}" ${min !== "" ? `min="${min}"` : ""} required`
  );
}
function opt(value, text, selected) {
  return `<option value="${esc(value)}" ${
    String(value) === String(selected) ? "selected" : ""
  }>${esc(text)}</option>`;
}
function select(id, title, items, value) {
  return `<label class="field"><span>${esc(title)}</span><select id="${id}">${items
    .map((item) => (Array.isArray(item) ? opt(...item, value) : opt(item, labelFor(item), value)))
    .join("")}</select></label>`;
}
function check(id, title, checked) {
  return `<label><input type="checkbox" id="${id}" ${checked ? "checked" : ""}>${esc(
    title
  )}</label>`;
}
function section(title, icon, body, action = "") {
  const heading = `<h3 class="block-title">${ico(icon)}${title}</h3>`;
  const header = action ? `<div class="section-heading">${heading}${action}</div>` : heading;
  return `<section class="form-section">${header}${body}</section>`;
}
function fold(title, body, open = false) {
  return `<details class="fold" ${open ? "open" : ""}><summary>${title}</summary>${body}</details>`;
}
function hint(body) {
  return `<p class="hint">${body}</p>`;
}
function grid(body, columns = 2) {
  return `<div class="field-grid ${columns === 3 ? "three" : ""}">${body}</div>`;
}
function sub(id, html) {
  return `<div class="subbox" id="${id}" hidden>${html}</div>`;
}
function choices(key, fallback) {
  return state.options.choices?.[key] || fallback;
}
function setError(id, msg) {
  get(id).hidden = !msg;
  get(id).textContent = msg || "";
}
function selectedSource() {
  return document.querySelector('input[name="source"]:checked')?.value || "tle";
}
function usesOrbitIntegrator(source) {
  return source !== "external" && !(source === "tle" && get("tle-selection").value === "nearest_each_sample");
}
function tleHistories() {
  if (state.options.tle_histories) return state.options.tle_histories;
  // Older running servers expose only the original BEE-1012 catalog.
  return [{ id: "BEE1012", label: "BEE-1012", records: state.options.tle_records }];
}
function selectedTleHistory() {
  return tleHistories().find((history) => history.id === get("tle-history").value);
}
function updateTleRecords() {
  const index = get("tle-index"), receipts = get("tle-receipts"), history = selectedTleHistory();
  if (index.dataset.historyId) {
    state.tleDrafts.set(index.dataset.historyId, { index: index.value, receipts: receipts.value });
  }
  const draft = state.tleDrafts.get(history.id);
  index.innerHTML = history.records.map((row) =>
    opt(row.index, `${tleNumber(row.index)} · ${row.epoch_utc}`, draft?.index ?? state.settings.tle.index)
  ).join("");
  index.dataset.historyId = history.id;
  receipts.value = draft?.receipts ?? "";
  if (state.options.tle_sync) renderTleSyncStatus(state.options.tle_sync);
  get("receipt-count").textContent =
    `기록 번호순으로 시간대를 포함한 ISO 8601 시각을 한 줄씩 입력하세요. ${history.label} 이력은 ${fmt(history.records.length)}개입니다.`;
}
function n(id) {
  return get(id).valueAsNumber;
}
function triplet(str, title) {
  const a = str
    .split(/[,\s]+/)
    .filter(Boolean)
    .map(Number);
  if (a.length !== 3 || a.some((x) => !Number.isFinite(x)))
    throw new Error(title + "에 쉼표로 구분한 숫자 세 개를 입력하세요.");
  return a;
}
function textArea(id, title, placeholder, rows) {
  return `<label class="field"><span>${esc(
    title
  )}</span><textarea id="${id}" class="code-field" rows="${rows}" placeholder="${esc(
    placeholder
  )}" spellcheck="false"></textarea></label>`;
}
function sensorControls(settings) {
  const catalog = state.options.choices;
  const rateHint = hint("참값을 생성할 때 자이로의 샘플링 주파수는 자력계 주파수의 정수 배수여야 합니다.");
  if (catalog?.stage3_error || !settings?.sensors || !catalog?.stage3_truth ||
      !Array.isArray(catalog.stage3_sensor_types) || !catalog.stage3_sensor_model) {
    // 센서 모델 설정을 읽지 못해도 참값의 표본율은 조정할 수 있다.
    const cards = [["gyro", "Gyro · 자이로"], ["mag", "Mag · 자력계"]].map(([kind, label]) =>
      `<fieldset class="sensor-channel"><legend>${label}</legend>${sensorRateField(kind)}</fieldset>`).join("");
    const message = catalog?.stage3_error || "센서 모델 설정을 불러오려면 웹 서버를 다시 시작한 뒤 새로고침하세요.";
    return section("센서 설정", "signal", `<div class="sensor-cards">${cards}</div>` + rateHint + hint(esc(message)));
  }
  const rates = catalog.stage3_truth;
  const generationHint = hint(`선택한 센서의 측정값을 로컬에 저장합니다. 필터 분석에는 Gyro와 Mag가 모두 필요합니다. ` +
    `한 센서에 프로파일을 여러 개 추가하면 같은 참값으로 프로파일마다 측정값을 만듭니다. ` +
    `센서 데이터셋을 생성할 때는 Gyro ${esc(rates.gyro_rate_hz)} Hz, Mag ${esc(rates.mag_rate_hz)} Hz가 필요합니다.`);
  const manage = '<button type="button" id="manage-sensors" class="mini-button" aria-haspopup="dialog" aria-controls="sensor-list-dialog">센서 추가·제거</button>';
  return section("센서 설정", "signal",
    '<div class="sensor-cards" id="stage3-profiles"></div><p id="stage3-no-sensors" class="hint" hidden>선택한 센서가 없어 참값까지만 생성합니다.</p>' +
    generationHint + rateHint + sensorModelEditor(catalog.stage3_sensor_model) +
    gracefoProfileTables(catalog.gracefo_sensor_profiles), manage) +
    section("센서 데이터셋 설정", "layers",
      grid(number("stage3-window", "창 길이 (s)", settings.window_s, 1, 1) +
        number("stage3-seed", "난수 시드", settings.seed, 0, 1) +
        number("stage3-scale", "백색 잡음 배율", settings.noise_scale, 0), 3));
}
function orbitPresetButtons(fields) {
  // A button only fills the visible fields; the run records the field values like any typed input.
  const presets = state.options?.orbit_element_presets || [];
  return presets.map((p) => `<div class="orbit-preset">
      <button type="button" class="mini-button" data-orbit-preset="${esc(p.id)}">${esc(p.label)} 값 채우기</button>
      <p class="hint">${esc(Object.entries(p.values).map(([key, value]) => `${fields.find(([name]) => name === key)[1]} ${fmt(value)}`).join(", "))}.
        ${esc(p.note)} <a href="${esc(p.source_url)}" target="_blank" rel="noopener noreferrer">출처</a></p>
    </div>`).join("");
}
function applyOrbitPreset(id) {
  const preset = (state.options?.orbit_element_presets || []).find((p) => p.id === id);
  if (!preset) return;
  for (const [key, value] of Object.entries(preset.values)) {
    const input = get("el-" + key);
    input.value = value;
    input.dispatchEvent(new Event("input", { bubbles: true }));
  }
}
function renderForms() {
  const d = state.settings,
    a = d.attitude,
    v = d.actuator,
    s = state.spacecraftCatalog.spacecraft.find((p) => p.model_tag === state.spacecraftCatalog.default_model_tag),
    o = d.orbit,
    env = d.dynamics,
    truth = d.truth,
    stationName = state.stationCatalog.default_station_id,
    station = state.stationCatalog.ground_stations.find((item) => item.station_id === stationName);
  const durationOptions = [
    [600, "10분 · 빠른 실행"],
    [3600, "1시간"],
    [86400, "1일"],
    [d.duration_s, durationText(d.duration_s) + " · BEE 기본"],
    ["custom", "직접 입력"],
  ];
  const sourceOptions = choices("orbit_source", ["tle", "elements", "cartesian", "external"]);
  const sourceCards = sourceOptions
    .map(
      (source) =>
        `<label class="radio-card"><input type="radio" name="source" value="${esc(source)}" ${
          source === d.orbit_source ? "checked" : ""
        }>${ico(
          {
            tle: "list",
            elements: "orbit",
            cartesian: "axis",
            external: "upload",
          }[source]
        )}<span>${esc(labelFor(source))}</span></label>`
    )
    .join("");
  const histories = tleHistories();
  const elements = [
    ["altitude_m", "궤도 고도 (m)"],
    ["eccentricity", "이심률"],
    ["inclination_deg", "경사각 (°)"],
    ["raan_deg", "승교점 적경 (°)"],
    ["arg_periapsis_deg", "근지점 인수 (°)"],
    ["true_anomaly_deg", "진근점 이각 (°)"],
  ];
  const atmo = env.atmospheric_drag || {};
  document.getElementById("panel-orbit").innerHTML =
    section(
      "실행 조건",
      "calendar",
      grid(
        field(
          "epoch",
          "시작 시각 (UTC)",
          new Date(d.epoch_utc_iso).toISOString().slice(0, 19),
          "datetime-local",
          'step="1" required'
        ) + select("duration-preset", "시뮬레이션 기간", durationOptions, 600)
      ) +
        sub("custom-duration", number("duration", "직접 설정 (초)", 600, 1, 1)) +
        sub(
          "external-duration",
          '<p class="hint" id="external-seconds">CSV를 선택하면 데이터 기간을 적용합니다.</p>'
        )
    ) +
    section(
      "초기 궤도",
      "orbit",
      `<div role="group" aria-label="궤도 입력 방식" class="choice-grid">${sourceCards}</div>` +
        sub(
          "source-tle",
          grid(
            select(
              "tle-selection",
              "TLE 선택 방식",
              choices("tle_selection", ["on_tle_arrival", "nearest_each_sample", "first", "index", "latest_before_start", "manual"]),
              d.tle.selection
            ) +
              '<div id="record-info">' + select("tle-history", "TLE 이력 목록",
                histories.map((h) => [h.id, `${h.label} · ${fmt(h.records.length)}개 기록`]),
                d.tle.history_id ?? histories[0].id) + '</div>'
          ) +
            sub(
              "record-select",
              select("tle-index", "TLE 기준 시각 (UTC)", [], d.tle.index)
            ) +
            sub("record-manual", textArea("tle-lines", "TLE 1행 및 2행", "1 …\n2 …", 3)) +
            sub("record-arrivals", fold("수신 로그 직접 입력 (선택)",
              textArea("tle-receipts", "기록 번호순 수신 시각 (UTC)", "2026-10-09T02:03:38Z", 5) +
              '<p id="receipt-count" class="hint"></p>'
            )) +
            '<p id="tle-hint" class="hint"></p><button id="tle-use-start" type="button" class="mini-button" hidden></button>' +
            '<tle-server-settings></tle-server-settings><p id="tle-sync-status" class="hint" hidden></p>'
        ) +
        sub(
          "source-elements",
          grid(elements.map(([key, title]) => number("el-" + key, title, o[key])).join(""), 3) +
            orbitPresetButtons(elements)
        ) +
        sub(
          "source-cartesian",
          grid(
            field(
              "cart-position",
              "J2000 위치 X, Y, Z (m)",
              d.cartesian?.r_I_m?.join(", ") || "",
              "text",
              'placeholder="예: 6948137, 0, 0" required'
            ) +
              field(
                "cart-velocity",
                "J2000 속도 X, Y, Z (m/s)",
                d.cartesian?.v_I_m_s?.join(", ") || "",
                "text",
                'placeholder="예: 0, 7500, 0" required'
              )
          )
        ) +
        sub(
          "source-external",
          '<label class="field"><span>J2000 궤도 이력 (UTF-8 CSV)</span><input id="external-file" type="file" accept=".csv,text/csv"></label>' +
            hint(
              "0초부터 1초 간격으로 기록하세요. 첫 행의 열 이름은 <code>t_s,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s</code>입니다."
            ) +
            '<p class="hint" id="file-status" aria-live="polite"></p>'
        )
    ) +
    section(
      "환경 모델",
      "sliders",
      grid(
        select(
          "gravity",
          "지구 중력",
          choices("earth_gravity", ["j2", "point_mass"]),
          env.earth_gravity
        ) +
          select(
            "magnetic",
            "자기장 모델",
            choices("magnetic_model", ["wmm2025", "centered_dipole"]),
            d.magnetic_field.model
          )
      ) +
        sub(
          "dipole-coefficients",
          field(
            "dipole",
            "쌍극자 계수 g₁₀, g₁₁, h₁₁ (nT)",
            d.magnetic_field.coefficients_nt?.join(", ") || "",
            "text",
            'placeholder="비워두면 모델 기본 계수 적용"'
          )
        ) +
        `<div class="inner-grid" id="gravity-extra"><span class="field-caption">추가 천체 중력</span><div class="check-row">${choices(
          "third_bodies",
          ["moon", "sun"]
        )
          .map((name) => check("gravity-" + name, labelFor(name), env.third_bodies.includes(name)))
          .join("")}</div></div>`
    ) +
    fold(
      "본체 지향축",
      grid(
        [
          ["sun_axis_B", "태양 지향축"],
          ["roll_axis_B", "태양 지향 롤축"],
          ["earth_axis_B", "지구 지향축"],
          ["earth_roll_axis_B", "지구 지향 롤축"],
        ]
          .map(([key, title]) => field("axis-" + key, title + " (본체 XYZ)", a[key].join(", ")))
          .join("")
      )
    ) +
    fold(
      "추가 환경 설정",
      grid(
        number("integration", "내부 적분 간격 (s)", d.sampling.integration_step_s, 0.000001) +
          field(
            "ephemeris",
            "추가 기록 천체",
            d.ephemeris.record_positions.join(", "),
            "text",
            'placeholder="예: moon · 쉼표로 구분"'
          )
      ) +
        `<div class="inner-grid check-row" id="force-checks">${check(
          "drag",
          "대기 항력",
          !!env.atmospheric_drag
        )}${check("srp", "태양 복사압", env.solar_radiation_pressure)}</div>` +
        sub(
          "drag-params",
          grid(
            number("drag-alt", "기준 고도 (m)", atmo.reference_altitude_m ?? 570000, 0) +
              number(
                "drag-density",
                "기준 밀도 (kg/m³)",
                atmo.reference_density_kg_m3 ?? 1e-13,
                0
              ) +
              number("drag-height", "척도 높이 (m)", atmo.scale_height_m ?? 60000, 0.000001)
          )
        ) +
        sub("force-surfaces", '<button type="button" class="mini-button" id="open-spacecraft-surfaces">위성 물성에서 표면 제원 보기</button>')
    );
  get("panel-spacecraft").innerHTML = spacecraftFields(s);
  get("panel-station").innerHTML = stationFields(station);
  get("panel-attitude").innerHTML =
    section(
      "자세 유도",
      "target",
      grid(
        select(
          "attitude-mode",
          "지향 모드",
          choices("attitude_model", ["sun_pointing", "earth_pointing", "scheduled_pointing", "reaction_wheels"]),
          a.model
        ) + number("knot", "자세 노드 간격 (s)", a.knot_step_s, 0.00001)
      ) +
        sub(
          "timeline",
          grid(
            select(
              "command-mode",
              "입력 방식",
              [
                ["schedule", "시작·종료 시각으로 전환"],
                ["commands", "목표 시각에 명령"],
              ],
              "schedule"
            ) + select("initial-target", "초기 지향 대상", []) +
              select("repeat-mode", "지향 일정 반복", [
                ["once", "한 번 실행"], ["orbit", "궤도 주기마다"], ["period", "직접 지정한 주기마다"],
              ], a.repeat?.mode ?? "once") +
              sub("repeat-period-field", number("repeat-period", "반복 주기 (s)", a.repeat?.period_s ?? 5400, 0.000001))
          ) +
            '<p class="hint" id="repeat-help" hidden></p>' +
            `<div class="row-heading"><h4>지향 일정</h4><button type="button" class="mini-button" id="add-transition">+ 전환 추가</button></div><div id="transition-list"></div>
            <button type="button" class="mini-button" id="roundtrip-example" hidden>왕복 지향 일정 예시 넣기</button>`
        )
    ) +
    section(
      "지상국 고도각 조건",
      "radio",
      '<div class="check-row">' + check("station-visibility-enabled", "위성이 최소 고도각 이상일 때 지상국 지향", !!a.station_visibility) + '</div>' +
      (Object.hasOwn(a, "station_visibility") ? "" : hint("업데이트된 로컬 서버를 시작한 뒤 페이지를 새로고침하면 이 옵션을 사용할 수 있습니다.")) +
      sub("station-visibility-fields",
        grid(select("visibility-station", "조건을 적용할 지상국", []) +
          field("visibility-min", "최소 고도각 (°)", a.station_visibility?.min_elevation_deg ?? 10, "number", 'min="0" max="90" step="any" required')) +
        sub("visibility-slew-field", number("visibility-slew", "진입·복귀 각각의 기동 시간 (초)", a.station_visibility?.slew_s ?? 10, 0)) +
        grid(field("visibility-min-contact", "최소 가시 시간 (초)", a.station_visibility?.min_contact_s ?? "", "number", 'min="0" step="any"')) +
        '<p class="hint" id="visibility-help"></p>'
      )
    ) +
    section(
      "반작용휠 구동기",
      "sliders",
      '<div id="wheel-hint" class="tip">' +
        ico("info") +
        "반작용휠 모드를 선택하면 구동기와 제어기 값을 설정할 수 있습니다.</div>" +
        `<div id="wheel-fields">${wheelPicker(v)}<div class="inner-grid">${grid(
          number("torque", "휠 토크 한도 (N·m)", v.wheel.max_torque_Nm, 0) +
            number("wheel-inertia", "회전자 관성 모멘트 (kg·m²)", v.wheel.spin_inertia_kg_m2, 0) +
            number("speed", "최대 휠 속도 (rad/s)", v.wheel.max_speed_rad_s, 0) +
            number("initial-speed", "초기 휠 속도 (rad/s)", v.wheel.initial_speed_rad_s) +
            number("gain-k", "자세 제어 이득 K", v.gains.K, 0) +
            number("gain-p", "각속도 제어 이득 P", v.gains.P, 0) +
            number("control", "제어 주기 (s)", v.control_step_s, 0.00001)
        )}</div><div class="inner-grid">${textArea(
          "wheel-list",
          "개별 휠 회전축 및 제원 (JSON 배열)",
          "",
          4
        )}${hint("배열의 각 항목에 본체 기준 회전축(axis_B)을 지정하세요. 개별 휠에 입력한 제원은 위의 공통값보다 우선합니다.")}</div></div>`
    ) +
    '<button type="button" id="open-ground-station" class="mini-button">지상국 설정 열기</button>';
  get("station-visibility-enabled").disabled = !Object.hasOwn(a, "station_visibility");
  get("wheel-list").value = JSON.stringify(v.wheels, null, 2);
  state.sensorRates = Object.fromEntries(Object.entries(truth)
    .filter(([key]) => key.endsWith("_rate_hz"))
    .map(([key, value]) => [key.slice(0, -"_rate_hz".length), String(value)]));
  state.pendingSensorRates = new Set();
  get("panel-truth").innerHTML =
    sensorControls(d.stage3) +
    (d.stage3 && !state.options.choices.stage3_error ? Disturbances.html() : "") +
    section("참값 생성", "signal", grid(number("chunk", "참값 청크 길이 (s)", truth.chunk_duration_s, 1, 1))) +
    section(
      "실행 결과",
      "layers",
      grid(
        field(
          "job-name",
          "실행 이름 (선택)",
          "",
          "text",
          'placeholder="예: BEE-1012 지상국 지향" maxlength="80"'
        )
      ) + hint("실행 기록에서 환경, 자세, 참값 NPZ와 설정을 ZIP으로 내려받을 수 있습니다.")
    ) +
    fold(
      "고급 설정 재정의 (JSON)",
      textArea(
        "overrides",
        "기존 설정에 병합할 JSON 객체",
        '{"ephemeris": {"targets": ["moon"]}}',
        5
      ) + hint("추가 지상국이나 모델별 계수를 입력할 수 있습니다. 같은 항목은 이 값이 우선합니다.")
    );
  if (get("stage3-profiles")) {
    const includeInZip = d.stage3.include_in_zip ?? d.stage3.enabled;
    get("panel-truth").insertAdjacentHTML("beforeend", section("결과 ZIP", "layers",
      `<div class="check-row">${check("stage3-enabled", "결과 ZIP에 센서 데이터셋 포함", includeInZip)}</div>`));
  }
  state.transitions = [];
  state.commandRows = [];
  resetSensorModel();
  Disturbances.mount(d.stage3?.disturbances);
  state.siteName = stationName;
  state.uploadVersion++;
  state.external = null;
  state.uploading = false;
  state.overridesEdited = false;
  state.tleDrafts = new Map();
  updateTleRecords();
  renderTransitions(a.initial_target ?? "sun", a.station_visibility?.station_id ?? stationName);
  sync();
  paintIcons(get("editor"));
}
function simDuration() {
  if (selectedSource() === "external") return state.external?.duration_s ?? NaN;
  return get("duration-preset").value === "custom"
    ? n("duration")
    : Number(get("duration-preset").value);
}
function pointingScheduleDuration() {
  const batch = window.DatasetBatches.active();
  const duration = batch ? get("batch-duration").valueAsNumber : simDuration() || 600;
  if (!(duration > 0)) {
    revealField(get(batch ? "batch-duration" : "duration"));
    return 0;
  }
  if (get("repeat-mode").value !== "period") return duration;
  const period = n("repeat-period");
  if (!(period > 0)) {
    revealField(get("repeat-period"));
    return 0;
  }
  return Math.min(duration, period);
}

function scenarioEpochField() {
  return window.DatasetBatches.active() && selectedSource() !== "external" ? get("batch-start") : get("epoch");
}
function targets() {
  const edited = get("site-id").value.trim();
  const id = validStationId(edited) ? edited : state.siteName;
  const list = new Map([["sun", "태양"], ["earth", "지구 중심"]]);
  for (const name of Object.keys(state.settings.attitude.ground_stations)) list.set(name, name);
  for (const profile of state.stationCatalog.ground_stations) list.set(profile.station_id, stationTitle(profile));
  list.set(id, stationTitle({ station_id: id, display_name: get("site-name").value.trim() }));
  try {
    const extra = JSON.parse(get("overrides").value || "{}").attitude?.ground_stations || {};
    for (const key of Object.keys(extra))
      if (!list.has(key)) list.set(key, key);
  } catch {
    /* The editor reports incomplete JSON on submit. */
  }
  return [...list];
}
function commandMode() {
  return (
    get("attitude-mode").value === "reaction_wheels" && get("command-mode").value === "commands"
  );
}
function rows() {
  return commandMode() ? state.commandRows : state.transitions;
}
function renderTransitions(selected = get("initial-target").value, visibilityStation = get("visibility-station").value) {
  const initial = get("initial-target"),
    options = targets();
  const stations = options.filter(([key]) => key !== "sun" && key !== "earth");
  const stationId = stations.some(([key]) => key === visibilityStation) ? visibilityStation : state.siteName;
  get("visibility-station").innerHTML = stations.map(([key, title]) => opt(key, title, stationId)).join("");
  initial.innerHTML = options
    .map(([key, title]) => opt(key, title, selected))
    .join("");
  const commands = commandMode(),
    list = rows();
  show("roundtrip-example", !list.length && get("repeat-mode").value !== "once");
  if (!list.length) {
    get("transition-list").innerHTML =
      '<div class="targets-empty">' +
      (commands
        ? "첫 명령까지 초기 지향 대상을 추적합니다."
        : "전환을 추가할 때까지 초기 지향 대상을 유지합니다.") +
      "</div>";
    return;
  }
  get("transition-list").innerHTML = list
    .map((row, i) => {
      if (!options.some(([key]) => key === row.target)) row.target = state.siteName;
      return `<div class="transition-row ${commands ? "command" : ""}" data-row="${i}">
      ${number(
        "row-start-" + i,
        commands ? "명령 (s)" : "시작 (s)",
        commands ? row.time_s : row.start_s,
        0
      )}
      ${commands ? "" : number("row-end-" + i, "종료 (s)", row.end_s, 0)}
      ${select("row-target-" + i, "지향 대상", options, row.target)}
      <button type="button" class="icon-button" data-remove="${i}" aria-label="${
        i + 1
      }번째 전환 삭제">${ico("trash")}</button></div>`;
    })
    .join("");
  paintIcons(get("transition-list"));
}
function updateRow(input) {
  const parent = input.closest("[data-row]");
  if (!parent) return;
  const row = rows()[Number(parent.dataset.row)];
  if (input.id.startsWith("row-start"))
    row[commandMode() ? "time_s" : "start_s"] = input.valueAsNumber;
  else if (input.id.startsWith("row-end")) row.end_s = input.valueAsNumber;
  else if (input.id.startsWith("row-target")) row.target = input.value;
}
function show(id, visible) {
  get(id).hidden = !visible;
}
function sync() {
  const source = selectedSource(),
    mode = get("attitude-mode").value,
    tleMode = get("tle-selection").value,
    history = selectedTleHistory(),
    usesHistory = source === "tle" && tleMode !== "manual",
    integrate = usesOrbitIntegrator(source);
  const batch = window.DatasetBatches.active();
  get("epoch").closest(".form-section").hidden = batch && source !== "external";
  get("duration-preset").closest("label").hidden = batch;
  get("job-name").closest(".form-section").hidden = batch;
  for (const id of ["stage3-window", "stage3-seed"]) {
    const input = get(id);
    if (input) input.closest("label").hidden = batch;
  }
  for (const type of ["tle", "elements", "cartesian", "external"])
    show("source-" + type, source === type);
  show("record-select", tleMode === "index");
  show("record-manual", tleMode === "manual");
  show("record-arrivals", tleMode === "on_tle_arrival");
  show("record-info", tleMode !== "manual");
  const receiptLog = get("tle-receipts").value.trim();
  const tleHints = {
    on_tle_arrival: (receiptLog
      ? "직접 입력한 수신 시각을 사용합니다."
      : history.first_available_utc === null
        ? "이 목록에는 수신·공개 시각 자료가 없습니다. 수신 로그를 직접 입력하거나 다른 선택 방식을 사용하세요."
        : "이력의 자료 수집 시각을 사용하고, 수집 시각이 없는 기록은 제공처 공개 시각을 사용합니다.") +
      " 새 TLE가 사용 가능해질 때 위치·속도를 갱신하고, 그 사이에는 선택한 중력·외력으로 전파합니다.",
    nearest_each_sample: "매초 UTC 시각과 기준 시각이 가장 가까운 TLE로 SGP4 위치·속도를 계산합니다. 두 기록이 똑같이 가까우면 더 이른 기준 시각을 사용합니다.",
  };
  get("tle-hint").textContent = tleHints[tleMode] ||
    "선택한 TLE로 시작 시각의 위치·속도를 계산하고, 이후 궤도는 설정한 동역학으로 전파합니다.";
  if (usesHistory && !history.records.length) get("tle-hint").textContent =
    `${history.label}의 등록된 TLE 기록이 없습니다. 다른 이력이나 TLE 두 줄 입력을 선택하세요.`;
  const firstUsable = tleMode === "on_tle_arrival" && !receiptLog ? Date.parse(history.first_available_utc) :
    tleMode === "latest_before_start" ? history.records.reduce((first, row) => Math.min(first, Date.parse(row.epoch_utc)), Infinity) : NaN;
  const useStart = get("tle-use-start");
  useStart.hidden = !(usesHistory && Number.isFinite(firstUsable) && Date.parse(scenarioEpochField().value + "Z") < firstUsable);
  if (!useStart.hidden) {
    useStart.dataset.utc = new Date(Math.ceil(firstUsable / 1000) * 1000).toISOString().slice(0, 19);
    useStart.textContent = `첫 기록을 쓸 수 있는 시각으로 시작 · ${useStart.dataset.utc.replace("T", " ")} UTC`;
  }
  get("duration-preset").disabled = source === "external";
  show("custom-duration", source !== "external" && get("duration-preset").value === "custom");
  show("external-duration", source === "external");
  get("external-seconds").textContent = state.external
    ? `CSV 기간 ${fmt(state.external.duration_s)}초 · ${fmt(state.external.samples)}개 표본`
    : "CSV를 선택하면 데이터 기간을 적용합니다.";
  get("gravity").disabled = !integrate;
  get("integration").disabled = !integrate;
  get("gravity").closest("label").hidden = !integrate;
  get("integration").closest("label").hidden = !integrate;
  show("force-checks", integrate);
  show("gravity-extra", integrate);
  show("drag-params", integrate && get("drag").checked);
  show("force-surfaces", integrate && (get("drag").checked || get("srp").checked));
  show("dipole-coefficients", get("magnetic").value === "centered_dipole");
  show("timeline", !singleTargetMode(mode));
  get("command-mode").disabled = mode !== "reaction_wheels";
  if (mode !== "reaction_wheels") get("command-mode").value = "schedule";
  const repeatMode = get("repeat-mode").value;
  show("repeat-period-field", repeatMode === "period");
  show("roundtrip-example", !rows().length && repeatMode !== "once");
  show("repeat-help", repeatMode !== "once");
  if (repeatMode !== "once") {
    const reference = repeatMode === "orbit"
      ? "각 실행의 초기 궤도에서 계산한 공전 주기를 사용합니다. "
      : "입력한 주기를 사용합니다. ";
    get("repeat-help").textContent = reference + (commandMode()
      ? "명령 시각은 주기 시작 기준입니다. 매 주기 처음에는 0초 명령 또는 초기 지향 대상을 추적합니다."
      : "한 주기 안의 전환을 입력하고 마지막 전환에서 초기 지향 대상으로 돌아오세요.");
  }
  show("wheel-hint", mode !== "reaction_wheels");
  show("wheel-fields", mode === "reaction_wheels");
  const visibility = get("station-visibility-enabled").checked;
  show("station-visibility-fields", visibility);
  show("visibility-slew-field", !commandMode());
  const slewValue = Number(get("visibility-slew").value);
  get("visibility-min-contact").placeholder = commandMode()
    ? "비우면 0초"
    : `비우면 기동 시간의 두 배${slewValue > 0 ? ` (${fmt(2 * slewValue)}초)` : ""}`;
  get("visibility-help").textContent = (commandMode()
    ? "선택한 지상국에서 본 위성의 고도각이 기준 이상이면 지상국 추적 명령을 보냅니다. 기준 아래로 내려가면 그 시각의 기존 목표를 추적하며, 실제 자세는 휠의 토크와 속도 한계에 따라 변합니다."
    : "선택한 지상국에서 본 위성의 고도각이 기준 이상인 구간 안에서 지상국으로 전환한 뒤 원래 지향으로 복귀합니다. 최소 가시 시간이 기동 시간의 두 배보다 짧으면 짧은 통과에서 두 기동 시간이 줄어듭니다." +
      (mode === "reaction_wheels" ? " 실제 자세는 휠의 토크와 속도 한계에 따라 변합니다." : "")) +
    " 최소 가시 시간보다 짧은 구간은 건너뛰고 기존 목표를 유지합니다.";
  const sensorNames = [...document.querySelectorAll("#stage3-profiles legend")].map(legend => legend.textContent);
  for (const step of document.querySelectorAll(".pipeline-stage3")) step.hidden = sensorNames.length === 0;
  const duration = simDuration(),
    model = displayTag(get("model").value.trim() || "—");
  const orbitNote = get("spacecraft-orbit-note");
  orbitNote.hidden = !usesHistory || model === "—" || [history.id, history.label].some((name) => name.toLowerCase() === model.toLowerCase());
  if (!orbitNote.hidden) orbitNote.textContent =
    `현재 위성 물성은 ${model}, 궤도 입력은 ${history.label} TLE 이력입니다. 궤도·환경 탭에서 이력을 변경할 수 있습니다.`;
  get("hero-model").textContent = model;
  get("summary-model").textContent = model;
  const summary = [
    ["시뮬레이션 기간", durationText(duration)],
    ["궤도 입력", usesHistory ? history.label + " · " + labelFor(tleMode) : labelFor(source === "tle" ? tleMode : source)],
    ["자기장 모델", labelFor(get("magnetic").value)],
    ["자세 모델", labelFor(mode)],
    ["참값 표본율 (Gyro / Mag)", `${sensorRate("gyro") || "—"} / ${sensorRate("mag") || "—"} Hz`],
  ];
  if (get("stage3-enabled")) {
    summary.push(["로컬 센서 데이터", sensorNames.length
      ? `${sensorNames.join(", ")} · ${get("stage3-window").value || "—"}초 창` : "생성 안 함"]);
    summary.push(["결과 ZIP에 센서 데이터", get("stage3-enabled").checked ? "포함" : "제외"]);
  }
  if (get("overrides").value.trim()) summary.push(["고급 설정", "재정의 적용"]);
  if (visibility) {
    const contact = get("visibility-min-contact").value.trim();
    summary.push(["지상국 지향 조건", `${get("visibility-station").selectedOptions[0]?.text ?? "—"} · ${get("visibility-min").value || "—"}° 이상` +
      (contact ? ` · ${contact}초 이상 구간` : "")]);
  }
  get("summary-list").innerHTML = `<dl>${summary
    .map(
      ([key, value]) => `<div class="summary-line"><dt>${esc(key)}</dt><dd>${esc(value)}</dd></div>`
    )
    .join("")}</dl>`;
  get("run").disabled =
    state.posting || state.savingSpacecraft || state.savingStation || (source === "external" && (state.uploading || !state.external));
  get("reset").disabled = state.savingSpacecraft || state.savingStation;
  window.DatasetBatches.scenarioChanged();
}
function selectTab(tab, focus = false) {
  state.tab = tab;
  for (const button of document.querySelectorAll("[data-tab]")) {
    const active = tab === button.dataset.tab;
    button.setAttribute("aria-selected", String(active));
    button.tabIndex = active ? 0 : -1;
    get("panel-" + button.dataset.tab).hidden = !active;
    if (focus && active) button.focus();
  }
}
function revealField(field) {
  const panel = field.closest(".panel");
  if (panel) selectTab(panel.id.slice("panel-".length));
  for (let parent = field.closest("details"); parent; parent = parent.parentElement.closest("details")) {
    parent.open = true;
  }
  field.focus();
}
function parseField(id, parse, title) {
  const field = get(id);
  try {
    return parse(field.value, title);
  } catch (error) {
    revealField(field);
    throw error;
  }
}
function validateFields() {
  const form = get("editor");
  for (const el of form.querySelectorAll("input,select,textarea")) {
    if (el.closest("#ground-station-fields") && singleTargetMode(get("attitude-mode").value) &&
        !get("station-visibility-enabled").checked) continue;
    let skip = el.disabled;
    for (let parent = el; parent !== form; parent = parent.parentElement)
      if (parent.hidden && !parent.classList.contains("panel")) skip = true;
    if (!skip && !el.checkValidity()) {
      revealField(el);
      el.reportValidity();
      throw new Error("강조된 입력값을 확인하세요.");
    }
  }
}
function parseObject(value, title) {
  let parsed;
  try {
    parsed = JSON.parse(value);
  } catch {
    throw new Error(title + "의 JSON 형식을 확인하세요.");
  }
  return parsed;
}
function plain(obj) {
  return obj !== null && typeof obj === "object" && !Array.isArray(obj);
}
function mergeSettings(base, override) {
  if (!plain(override)) throw new Error("고급 설정에는 JSON 객체를 입력하세요.");
  for (const [key, value] of Object.entries(override)) {
    if (["__proto__", "constructor", "prototype"].includes(key))
      throw new Error("이 설정 키를 사용할 수 없습니다.");
    if (plain(value)) base[key] = mergeSettings(plain(base[key]) ? base[key] : {}, value);
    else base[key] = value;
  }
  return base;
}
function validateStage3(cfg) {
  if (Object.hasOwn(cfg, "stage3") && !get("stage3-enabled"))
    throw new Error(state.options.choices?.stage3_error || "센서 데이터셋 설정을 사용하려면 웹 서버를 다시 시작한 뒤 새로고침하세요.");
  if (!cfg.stage3) return;
  const output = cfg.stage3;
  function invalid(fieldId, message) {
    revealField(get(get("overrides").value.trim() ? "overrides" : fieldId));
    throw new Error(message);
  }
  if (output.include_in_zip && !output.enabled)
    invalid("manage-sensors", "센서 데이터셋을 ZIP에 포함하려면 생성할 센서를 하나 이상 선택하세요.");
  if (Object.hasOwn(output, "sensors")) {
    const types = state.options.choices.stage3_sensor_types;
    if (!plain(output.sensors) || (output.enabled && !Object.keys(output.sensors).length))
      invalid("manage-sensors", "센서 추가·제거에서 생성할 센서를 하나 이상 선택하세요.");
    for (const [kind, entry] of Object.entries(output.sensors)) {
      const type = types.find(item => item.id === kind);
      if (!type) invalid("manage-sensors", "센서 데이터셋 출력에 사용할 센서 종류를 확인하세요.");
      const choices = Array.isArray(entry) ? entry : [entry];
      if (!choices.length) invalid("manage-sensors", type.label + "에 사용할 프로파일을 하나 이상 선택하세요.");
      for (const selection of choices) {
        if (!type.profiles.includes(selection?.profile) || typeof selection.use_temperature !== "boolean" ||
            (selection.use_temperature && !type.supports_temperature))
          invalid("manage-sensors", type.label + " 프로파일과 온도 설정을 확인하세요.");
      }
      if (new Set(choices.map(choice => choice.profile)).size !== choices.length)
        invalid("manage-sensors", type.label + "에 같은 프로파일을 두 번 선택할 수 없습니다.");
    }
  } else if (!Array.isArray(output.profiles) || (output.enabled && !output.profiles.length)) {
    invalid("manage-sensors", "센서 데이터셋에 사용할 센서 프로파일을 하나 이상 선택하세요.");
  }
  if (!Number.isSafeInteger(output.window_s) || output.window_s < 1 || (output.enabled && output.window_s > cfg.duration_s))
    invalid("stage3-window", "센서 데이터셋 창 길이는 1초 이상이며 전체 실행 기간 이하여야 합니다.");
  if (!Number.isSafeInteger(output.seed) || output.seed < 0)
    invalid("stage3-seed", "난수 시드는 정확하게 표현할 수 있는 0 이상의 정수여야 합니다.");
  if (!Number.isFinite(output.noise_scale) || output.noise_scale < 0)
    invalid("stage3-scale", "백색 잡음 배율에는 0 이상의 수를 입력하세요.");
  if (!output.enabled) return;
  for (const [key, required] of Object.entries(state.options.choices.stage3_truth)) {
    if (cfg.truth?.[key] === required) continue;
    const kind = key.slice(0, -"_rate_hz".length);
    const label = state.options.choices.stage3_sensor_types.find(type => type.id === kind)?.label ?? kind;
    invalid(get(kind) ? kind : "manage-sensors",
      `센서 데이터셋을 생성하려면 ${label}의 샘플링 주파수가 ${required} Hz여야 합니다. ` +
      (get(kind) ? "센서 카드에서 주파수를 수정하세요." : "센서 추가·제거에서 해당 카드를 다시 추가한 뒤 주파수를 수정하세요."));
  }
}
function payload(batchTiming) {
  validateFields();
  const source = selectedSource(),
    mode = get("attitude-mode").value;
  const d = state.settings,
    epoch = batchTiming && source !== "external" ? batchTiming.start_utc : get("epoch").value + "Z";
  const cfg = {
    epoch_utc_iso: new Date(epoch).toISOString().replace(".000Z", "Z"),
    duration_s: simDuration(),
    orbit_source: source,
    spacecraft: readSpacecraftFields(),
    magnetic_field: {
      model: get("magnetic").value,
    },
    ephemeris: {
      record_positions: get("ephemeris")
        .value.split(",")
        .map((x) => x.trim().toLowerCase())
        .filter(Boolean),
    },
    attitude: {
      model: mode,
      knot_step_s: n("knot"),
    },
    truth: {
      ...readSensorRates(),
      chunk_duration_s: n("chunk"),
    },
  };
  if (get("stage3-enabled")) {
    const sensors = selectedSensorChannels();
    cfg.stage3 = {
      enabled: Object.keys(sensors).length > 0,
      include_in_zip: get("stage3-enabled").checked,
      window_s: n("stage3-window"),
      seed: n("stage3-seed"),
      noise_scale: n("stage3-scale"),
      sensors,
    };
  }
  if (get("job-name").value.trim()) cfg.name = get("job-name").value.trim();
  if (get("spacecraft-select").value) cfg.spacecraft_profile = get("spacecraft-select").value;
  if (source === "tle") {
    const selection = get("tle-selection").value;
    cfg.tle = {
      selection,
    };
    const history = selectedTleHistory();
    if (selection !== "manual") {
      if (!history.records.length) throw new Error(`${history.label}의 등록된 TLE 기록이 없습니다.`);
      if (state.options.tle_histories) cfg.tle.history_id = history.id;
    }
    if (selection === "index") cfg.tle.index = Number(get("tle-index").value);
    if (selection === "on_tle_arrival") {
      const log = get("tle-receipts").value.trim();
      if (log) {
        const times = log.split(/\r?\n/).map((line) => line.trim());
        if (times.length !== history.records.length || times.some((time) => !time))
          throw new Error(`${history.label} 수신 시각을 기록 번호순으로 ${history.records.length}줄 입력하세요.`);
        cfg.tle.received_at_utc = times;
      }
    }
    if (selection === "manual") {
      const lines = get("tle-lines")
        .value.trimEnd()
        .split(/\r?\n/)
        .map((s) => s.trim());
      if (lines.length !== 2) throw new Error("TLE 1행과 2행을 줄바꿈으로 구분해 입력하세요.");
      cfg.tle.lines = lines;
    }
  } else if (source === "elements")
    cfg.orbit = Object.fromEntries(Object.keys(d.orbit).map((k) => [k, n("el-" + k)]));
  else if (source === "cartesian")
    cfg.cartesian = {
      r_I_m: triplet(get("cart-position").value, "위치 벡터"),
      v_I_m_s: triplet(get("cart-velocity").value, "속도 벡터"),
    };
  else if (source === "external") {
    if (!state.external) throw new Error("외부 궤도 CSV를 선택하세요.");
    cfg.upload_id = state.external.id;
  }
  if (usesOrbitIntegrator(source)) {
    cfg.sampling = {
      integration_step_s: n("integration"),
    };
    cfg.dynamics = {
      earth_gravity: get("gravity").value,
      third_bodies: choices("third_bodies", ["moon", "sun"]).filter(
        (k) => get("gravity-" + k).checked
      ),
    };
    if (get("drag").checked) {
      cfg.dynamics.atmospheric_drag = {
        reference_altitude_m: n("drag-alt"),
        reference_density_kg_m3: n("drag-density"),
        scale_height_m: n("drag-height"),
      };
    }
    if (get("srp").checked) {
      cfg.dynamics.solar_radiation_pressure = true;
    }
  }
  for (const key of ["sun_axis_B", "roll_axis_B"])
    cfg.attitude[key] = triplet(get("axis-" + key).value, "본체 지향축");
  if (!singleTargetMode(mode) || get("station-visibility-enabled").checked) {
    const site = readStation();
    cfg.attitude.ground_stations = { [site.station_id]: stationGeometry(site) };
    if (get("ground-station-select").value) cfg.ground_station_profile = get("ground-station-select").value;
  }
  if (get("station-visibility-enabled").checked) {
    const rule = {station_id: get("visibility-station").value, min_elevation_deg: n("visibility-min")};
    if (!commandMode()) {
      rule.slew_s = n("visibility-slew");
      if (!(rule.slew_s > 0)) {
        revealField(get("visibility-slew"));
        throw new Error("지상국 진입·복귀 기동 시간은 0초보다 커야 합니다.");
      }
    }
    if (get("visibility-min-contact").value.trim() !== "") {
      rule.min_contact_s = n("visibility-min-contact");
      if (!(rule.min_contact_s >= 0)) {
        revealField(get("visibility-min-contact"));
        throw new Error("최소 가시 시간은 0초 이상이어야 합니다.");
      }
    }
    cfg.attitude.station_visibility = rule;
  }
  if (mode !== "sun_pointing") {
    for (const key of ["earth_axis_B", "earth_roll_axis_B"])
      cfg.attitude[key] = triplet(get("axis-" + key).value, "본체 지향축");
  }
  if (!singleTargetMode(mode)) {
    const initial = get("initial-target").value;
    if (commandMode()) {
      cfg.attitude.initial_target = initial;
      cfg.attitude.commands = state.commandRows;
    } else {
      cfg.attitude.schedule_s = {
        initial_target: initial,
        transitions: state.transitions,
      };
    }
    const repeatMode = get("repeat-mode").value;
    if (repeatMode !== "once") {
      cfg.attitude.repeat = repeatMode === "period"
        ? {mode: repeatMode, period_s: n("repeat-period")} : {mode: repeatMode};
    }
  }
  if (mode === "reaction_wheels") {
    cfg.actuator = {
      control_step_s: n("control"),
      gains: {
        K: n("gain-k"),
        P: n("gain-p"),
      },
      wheel: {
        ...Object.fromEntries(Object.entries(wheelSpecFields).map(([key, id]) => [key, n(id)])),
        initial_speed_rad_s: n("initial-speed"),
      },
      wheels: parseObject(get("wheel-list").value, "휠 회전축"),
    };
    if (get("wheel-product")) cfg.actuator.wheel_product_id = get("wheel-product").value || null;
  }
  if (get("magnetic").value === "centered_dipole" && get("dipole").value.trim()) {
    cfg.magnetic_field.coefficients_nt = triplet(get("dipole").value, "쌍극자 계수");
  }
  const custom = get("overrides").value.trim();
  if (custom) {
    const overrides = parseObject(custom, "고급 설정");
    // 이전 형식의 고급 설정은 장치 목록 전체의 자이로와 자력계를 생성한다.
    if (cfg.stage3 && overrides.stage3?.profiles && !Object.hasOwn(overrides.stage3, "sensors"))
      delete cfg.stage3.sensors;
    // 이전 요청의 enabled는 로컬 생성과 ZIP 포함을 함께 제어했다.
    if (cfg.stage3 && plain(overrides.stage3) && Object.hasOwn(overrides.stage3, "enabled") &&
        !Object.hasOwn(overrides.stage3, "include_in_zip"))
      cfg.stage3.include_in_zip = overrides.stage3.enabled;
    mergeSettings(cfg, overrides);
  }
  includeTargetStations(cfg.attitude);
  if (batchTiming) {
    // 외부 CSV의 원본 시각과 기간은 배치 시작 시각·기간 검증에 사용한다.
    if (cfg.orbit_source !== "external") {
      cfg.duration_s = batchTiming.duration_s;
      cfg.epoch_utc_iso = batchTiming.start_utc;
    }
    if (cfg.stage3) {
      cfg.stage3.window_s = batchTiming.window_s;
      cfg.stage3.seed = batchTiming.sensor_seed;
    }
  }
  validateSpacecraftInertia(cfg);
  validateForceSurfaces(cfg);
  validateStage3(cfg);
  Disturbances.attach(cfg);
  if (cfg.stage3 && get("sensor-model-editor")) {
    const names = cfg.stage3.sensors ? channelProfileNames(cfg.stage3.sensors) : cfg.stage3.profiles;
    cfg.stage3.profiles = names;
    const model = readSensorModel(state.options.choices.stage3_sensor_model, names);
    for (const [kind, selection] of sensorChannelChoices(cfg.stage3.sensors ?? {})) {
      const channel = model.profiles[selection.profile][kind];
      if (channel && Object.hasOwn(channel, "use_temperature")) channel.use_temperature = selection.use_temperature;
    }
    cfg.stage3.sensor_model = Object.hasOwn(cfg.stage3, "sensor_model")
      ? mergeSettings(model, cfg.stage3.sensor_model) : model;
    const magNames = cfg.stage3.sensors
      ? sensorChannelChoices(cfg.stage3.sensors).filter(([kind]) => kind === "mag").map(([, choice]) => choice.profile)
      : names;
    if (magNames.some(name => hasTorquerCoefficients(cfg.stage3.sensor_model.profiles[name])))
      cfg.stage3.torquer_term = "none";
  }
  return cfg;
}
async function api(url, opts) {
  let response;
  try {
    response = await fetch(url, {
      cache: "no-store",
      ...opts,
    });
  } catch {
    throw new Error("로컬 서버에 연결할 수 없습니다. 서버가 실행 중인지 확인하세요.");
  }
  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error("서버 응답을 읽을 수 없습니다 (HTTP " + response.status + ").");
  }
  if (!response.ok) {
    const error = new Error(
      typeof data.error === "string"
        ? data.error
        : data.message || "요청에 실패했습니다 (HTTP " + response.status + ")."
    );
    error.status = response.status;
    throw error;
  }
  return data;
}
async function uploadFile() {
  const version = ++state.uploadVersion,
    file = get("external-file").files[0];
  state.external = null;
  state.uploading = !!file;
  sync();
  if (!file) {
    get("file-status").textContent = "";
    return;
  }
  get("file-status").textContent = "CSV 읽는 중…";
  try {
    const data = await api("/api/uploads", {
      method: "POST",
      headers: {
        "Content-Type": "text/csv; charset=utf-8",
      },
      body: file,
    });
    if (version !== state.uploadVersion) return;
    state.external = data;
    get("file-status").textContent = `${file.name} · ${fmt(data.samples)}개 표본 확인됨`;
  } catch (error) {
    if (version === state.uploadVersion) get("file-status").textContent = error.message;
  } finally {
    if (version === state.uploadVersion) {
      state.uploading = false;
      sync();
    }
  }
}
async function submitJob() {
  if (state.posting) return;
  setError("submit-error", "");
  try {
    const request = payload();
    if (request.stage3?.disturbances) {
      state.posting = true;
      sync();
      if (!await Disturbances.confirmRequest({config:request})) return;
    }
    const remote = window.ClusterPlacement?.intercept(get("run"), request);
    if (remote) return await remote;
    state.posting = true;
    sync();
    get("run").querySelector("span").textContent = "작업 등록 중…";
    const job = await api("/api/jobs", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(request),
    });
    state.sampleIndex = 0;
    state.job = job;
    state.selected = job.id;
    location.hash = "history/" + encodeURIComponent(job.id);
  } catch (err) {
    Disturbances.notice(err.message);
    setError("submit-error", err.message);
  } finally {
    state.posting = false;
    sync();
    get("run").querySelector("span").textContent = "데이터 생성";
  }
}
function jobTitle(job) {
  return job.name || `${displayTag(job.model_tag || "BEE1012")} · ${durationText(job.duration_s)}`;
}
function timestamp(value) {
  const date = new Date(value);
  return Number.isFinite(date.getTime())
    ? date.toLocaleString("ko-KR", {
        year: "numeric",
        month: "2-digit",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
        hour12: false,
      })
    : value || "—";
}
function badge(status) {
  return `<span class="badge ${esc(status)}">${esc(labelFor(status))}</span>`;
}
function historyNotice(message, isError = false) {
  const notice = get("history-notice");
  notice.textContent = message;
  notice.classList.toggle("error", isError);
}
function confirmDelete(job) {
  const dialog = get("delete-dialog");
  get("delete-target").textContent = jobTitle(job) + " · " + timestamp(job.created_at) + " 등록";
  dialog.returnValue = "";
  dialog.onclose = () => {
    if (dialog.returnValue === "delete") deleteJob(job);
    else if (!get("history").hidden && state.job?.id === job.id) get("delete-job")?.focus();
  };
  dialog.showModal();
}
async function deleteJob(job) {
  if (state.deleting) return;
  state.deleting = job.id;
  const trigger = get("delete-job");
  if (trigger) trigger.disabled = true;
  try {
    const response = await api("/api/jobs/" + encodeURIComponent(job.id), { method: "DELETE" });
    historyNotice(response.message || ("“" + jobTitle(job) + "” 실행 기록을 삭제했습니다."));
  } catch (err) {
    historyNotice(err.status === 404 ? "이미 삭제된 실행 기록입니다." : err.message, err.status !== 404);
  } finally {
    state.deleting = null;
    const restoreFocus = !get("history").hidden && state.job?.id === job.id
      && (document.activeElement === document.body || document.activeElement === trigger);
    await refreshHistory();
    const current = get("delete-job");
    if (current) current.disabled = !!state.deleting;
    if (restoreFocus && !get("history").hidden && document.activeElement === document.body) {
      (get("job-list").querySelector(".active") || get("refresh")).focus();
    }
  }
}
const historyBatches = BatchRecords.list({history: true, onRefresh: refreshHistory, onDelete: refreshHistory});
let locatedHistoryMember = null;
let locatedHistoryBatch = null;

function historyList() {
  const list = get("job-list");
  if (!state.history.length) {
    list.innerHTML = '<p class="empty">아직 생성한 작업이 없습니다.</p>';
    return;
  }
  const markup = state.history
    .map(
      (job) => job.kind === "batch" ? historyBatches.row(job) :
        `<button class="job-item ${
          state.selected === job.id ? "active" : ""
        }" type="button" data-job="${esc(job.id)}"><strong>${esc(
          jobTitle(job)
        )}</strong><span class="job-meta"><span>작업 등록 ${esc(timestamp(job.created_at))}</span>${badge(
          job.status
        )}</span></button>`
    )
    .join("") + (locatedHistoryBatch && !state.history.some(row => row.id === locatedHistoryBatch.id)
      ? historyBatches.row(locatedHistoryBatch) : "") + (state.historyTotal > state.history.length
      ? `<button class="button secondary" type="button" data-more-jobs>이전 기록 더 보기 (${fmt(state.history.length)} / ${fmt(state.historyTotal)})</button>`
      : "");
  historyBatches.render(list, markup);
}
function sizeText(bytes) {
  if (!Number.isFinite(bytes)) return "";
  if (bytes >= 1073741824) return (bytes / 1073741824).toFixed(1) + " GB";
  return bytes >= 1048576
    ? (bytes / 1048576).toFixed(1) + " MB"
    : Math.max(1, Math.round(bytes / 1024)) + " KB";
}
function renderMissionPeriod(job) {
  const period = get("mission-period");
  if (!period) return;
  const zone = state.clockMode === "kst" ? "kst" : "utc";
  const epochMs = Date.parse(job.epoch_utc_iso);
  const start = formatMissionTime(epochMs, 0, zone);
  const end = formatMissionTime(epochMs, job.duration_s, zone);
  if (!start || !end) {
    period.textContent = "시나리오 기준 시각을 확인할 수 없어 경과 시간만 표시합니다.";
    return;
  }
  period.innerHTML = [
    ["시나리오 시작", start],
    ["시나리오 종료", end],
  ]
    .map(([title, value]) =>
      `<div><dt>${title} (${zone.toUpperCase()})</dt><dd>${esc(value)}</dd></div>`
    )
    .join("");
}

const historyCharts = {
  field_uT: { label: "자기장 크기 (µT)", unit: "µT" },
  radius_km: { label: "지구 중심 거리 (km)", unit: "km" },
  latitude_deg: { label: "지심 위도 (°)", unit: "°" },
  longitude_deg: { label: "지심 경도 (°)", unit: "°" },
  attitude: { label: "자세 전체 (RPY + 쿼터니언)", panels: ["rpy", "quaternion"] },
  rpy: {
    label: "자세 · Roll / Pitch / Yaw (°)",
    unit: "°",
    convention: "본체 → J2000 · Z(Yaw)–Y(Pitch)–X(Roll) 회전 순서",
    series: [
      { key: "roll_deg", label: "Roll", color: "--plot-blue" },
      { key: "pitch_deg", label: "Pitch", color: "--plot-orange" },
      { key: "yaw_deg", label: "Yaw", color: "--plot-green" },
    ],
  },
  quaternion: {
    label: "자세 · 쿼터니언 (w, x, y, z)",
    unit: "",
    convention: "본체 → J2000 · w는 스칼라 성분, x·y·z는 벡터 성분",
    series: [
      { key: "q_w", label: "w", color: "--plot-blue" },
      { key: "q_x", label: "x", color: "--plot-orange" },
      { key: "q_y", label: "y", color: "--plot-green" },
      { key: "q_z", label: "z", color: "--plot-violet" },
    ],
  },
};

function chartPreview(job, key) {
  if (!job?.summary) return null;
  const chart = historyCharts[key];
  return chart.series || chart.panels ? getAttitudePreview(job) : job.summary.preview;
}

function tracePanel(id) {
  return `<section class="trace-panel" hidden>
    <h3 class="trace-title" hidden></h3>
    <canvas id="${id}" role="img" aria-describedby="trace-range"></canvas>
    <dl class="trace-legend" aria-label="선택한 표본의 자세 성분" hidden></dl>
    <p class="trace-convention hint" hidden></p>
  </section>`;
}

function tleNumber(index) {
  return `#${String(index).padStart(2, "0")}`;
}

function tleTime(epoch) {
  return epoch.replace("T", " ").replace(/Z$/, "");
}

function addTleProvenance(card, tle) {
  if (!tle) return;
  const historyName = tle.history_label || displayTag(tle.history_id);
  const title = historyName ? `적용 TLE · ${historyName}` : "적용 TLE";
  if (tle.segments) {
    const arrival = tle.selection === "on_tle_arrival";
    const sources = {
      received_at_utc: "수신 로그",
      published_utc: "제공처 공개",
      fetched_utc: "자료 수집",
    };
    const rows = tle.segments.map((segment) => `<tr>
      <td>${esc(tleNumber(segment.index))}</td>
      <td>${esc(tleTime(segment.epoch_utc))}</td>
      ${arrival ? `<td>${esc(tleTime(segment.received_at_utc))}
        <small>${esc(sources[segment.availability_source] || segment.availability_source)}</small>
        </td><td>${esc(segment.reset_s)}</td>` : ""}
      <td>${segment.start_s <= segment.end_s ? `${fmt(segment.start_s)} ~ ${fmt(segment.end_s)}` : "표본 없음"}</td>
    </tr>`).join("");
    card.insertAdjacentHTML("beforeend", `<details class="tle-provenance">
      <summary>${esc(title)} · ${esc(labelFor(tle.selection))} · ${fmt(tle.record_count)}개 기록</summary>
      <div class="tle-segments"><table>
        <caption>각 기록이 적용된 1초 표본 구간 (양 끝 포함)</caption>
        <thead><tr><th scope="col">기록</th><th scope="col">TLE 기준 시각 (UTC)</th>
          ${arrival ? '<th scope="col">사용 가능 시각 (UTC)</th><th scope="col">상태 갱신 (경과 초)</th>' : ""}
          <th scope="col">적용 구간 (경과 초)</th></tr></thead>
        <tbody>${rows}</tbody>
      </table></div></details>`);
    return;
  }
  const label = Number.isInteger(tle.index) ? `기록 ${tleNumber(tle.index)}` : labelFor(tle.selection);
  const provenance = document.createElement("p");
  provenance.className = "history-msg";
  provenance.textContent = `${title} · ${label} · 기준 시각 ${tleTime(tle.epoch_utc)} UTC`;
  card.append(provenance);
}

function result(job) {
  const card = get("result-card");
  if (!job) {
    card.innerHTML =
      '<h2>실행 결과</h2><p class="empty">작업을 선택하면 단계별 진행 상황과 결과를 확인할 수 있습니다.</p>';
    return;
  }
  const summary = job.summary,
    done = job.status === "done",
    failed = job.status === "failed",
    progress = Math.min(100, Math.max(0, Number(job.progress) || 0));
  const previousSettings = card.querySelector(".run-settings");
  const focusedSetting = previousSettings?.contains(document.activeElement) ? document.activeElement : null;
  card.innerHTML = `<div class="result-actions"><span class="small-label">SIMULATION RUN</span>${
    job.batch_name != null ? `<p class="history-msg">${esc(job.batch_name)} 일괄 생성의 실행입니다. 묶음 단위로 지울 수 있습니다.
      <a href="${BatchRecords.managementLink(job.batch_id)}">데이터셋 관리에서 보기</a></p>` :
    done || failed ? `<button id="delete-job" class="delete-trigger" type="button"${state.deleting ? " disabled" : ""}>기록 삭제</button>` : ""
  }</div><div class="result-title"><h2>${esc(
    jobTitle(job)
  )}</h2>${badge(job.status)}</div><p class="history-msg">작업 등록 ${esc(timestamp(job.created_at))} · ${esc(
    labelFor(job.orbit_source) || "궤도"
  )} · ${esc(labelFor(job.attitude_model) || "자세")}</p><dl class="mission-period" id="mission-period"></dl>`;
  get("delete-job")?.addEventListener("click", () => confirmDelete(job));
  renderMissionPeriod(job);
  addTleProvenance(card, job.tle_record);
  const settings = previousSettings?.dataset.job === job.id ? previousSettings : runSettingsDisclosure(job.id);
  card.append(settings);
  if (Array.isArray(summary?.station_visibility?.intervals_s)) {
    card.append(stationVisibilityDisclosure(summary.station_visibility, job.epoch_utc_iso));
  }
  if (focusedSetting && settings.contains(focusedSetting)) focusedSetting.focus({ preventScroll: true });
  if (failed) {
    const el = document.createElement("div");
    el.className = "alert";
    el.setAttribute("role", "alert");
    el.textContent = job.error || "실행 중 오류가 발생했습니다.";
    card.append(el);
    return;
  }
  if (!done) {
    card.insertAdjacentHTML(
      "beforeend",
      `<div role="status"><p class="history-msg">${esc(
        stageNames[job.stage] || job.stage || "작업 대기"
      )} · ${progress}%</p><div class="progress" role="progressbar" aria-label="작업 진행률" aria-valuenow="${progress}" aria-valuemin="0" aria-valuemax="100"><div></div></div></div>`
    );
    card.querySelector(".progress div").style.width = progress + "%";
    return;
  }
  if (!summary) return;
  const metrics = [
    ["실행 기간", durationText(summary.duration_s)],
    ["환경 표본", fmt(summary.environment_samples)],
    ["자세 표본", fmt(summary.attitude_samples)],
    ["자이로 구간", fmt(summary.gyro_samples)],
    ["자력계 표본", fmt(summary.mag_samples)],
    ["참값 청크", fmt(summary.truth_chunks)],
  ];
  if (summary.stage3) metrics.push(
    ["센서 데이터셋 창 길이", durationText(summary.stage3.window_s)],
    ["저장된 센서 창", fmt(summary.stage3.saved_windows)],
    ["센서 프로파일", fmt(summary.stage3.profiles.length) + "개"]
  );
  card.insertAdjacentHTML(
    "beforeend",
    `<div class="result-metrics">${metrics
      .map(([k, v]) => `<div class="metric"><small>${k}</small><b>${esc(v)}</b></div>`)
      .join("")}</div>`
  );
  Disturbances.result(card, job);
  if (summary.stage3?.saved_windows > 0) {
    const analyze = document.createElement("a");
    analyze.href = "#filter/" + encodeURIComponent(job.id);
    analyze.className = "button secondary";
    analyze.textContent = "이 데이터로 필터 분석";
    card.append(analyze);
  }
  const charts = Object.entries(historyCharts).filter(([key, chart]) => {
    const preview = chartPreview(job, key);
    const count = preview?.t_s?.length;
    if (!count) return false;
    return (chart.panels || [key]).every((panelKey) => {
      const series = historyCharts[panelKey].series;
      return series
        ? series.every((component) => preview[component.key]?.length === count)
        : preview[panelKey]?.length === count;
    });
  });
  if (charts.length) {
    if (!charts.some(([key]) => key === state.previewType)) state.previewType = charts[0][0];
    const hasEpoch = Number.isFinite(Date.parse(job.epoch_utc_iso));
    const clocks = hasEpoch
      ? [["utc", "UTC"], ["kst", "한국 표준시 (KST)"], ["elapsed", "경과 시간 (초)"]]
      : [["elapsed", "경과 시간 (초)"]];
    card.insertAdjacentHTML(
      "beforeend",
      `<div class="chart-box"><div class="chart-tools">
         ${select("trace", "환경·자세 시계열", charts.map(([key, chart]) => [key, chart.label]), state.previewType)}
         ${select("trace-clock", "시간축", clocks, hasEpoch ? state.clockMode : "elapsed")}
       </div>
       <details id="attitude-window" class="attitude-window" hidden></details>
       <div id="trace-components">${tracePanel("trace-canvas")}${tracePanel("trace-canvas-secondary")}</div>
       <div class="trace-inspector">
         <label for="trace-sample">표본 탐색</label>
         <input id="trace-sample" type="range" min="0" step="1">
         <output id="sample-reading" for="trace-sample"></output>
       </div>
       <p class="hint" id="trace-range"></p>
       ${charts.some(([, chart]) => chart.series) ? "" : hint("이 실행에는 표시할 자세 표본이 없습니다.")}
       </div>`
    );
    get("trace").addEventListener("change", () => {
      const previous = chartPreview(job, state.previewType);
      const time = previous.t_s[state.sampleIndex];
      state.previewType = get("trace").value;
      const next = chartPreview(job, state.previewType);
      if (next !== previous) {
        // Orbit and attitude previews can use different sample clocks.
        state.sampleIndex = next.t_s.reduce((nearest, t, index, times) =>
          Math.abs(t - time) < Math.abs(times[nearest] - time) ? index : nearest, 0);
      }
      renderChart();
    });
    get("trace-clock").addEventListener("change", (event) => {
      state.clockMode = event.target.value;
      renderMissionPeriod(job);
      renderChart();
    });
    get("trace-sample").addEventListener("input", (event) => {
      state.sampleIndex = event.target.valueAsNumber;
      renderChart();
    });
    mountAttitudeWindow(get("attitude-window"), job, () => {
      state.sampleIndex = 0;
      renderChart();
    });
    renderChart();
  }
  if (job.download_url) {
    const download = document.createElement("a");
    download.href = "/api/jobs/" + encodeURIComponent(job.id) + "/download";
    download.className = "run archive";
    download.innerHTML =
      ico("download") +
      "결과 ZIP 다운로드" +
      (summary.archive_bytes ? " · " + esc(sizeText(summary.archive_bytes)) : "");
    card.append(download);
  }
  paintIcons(card);
}
function renderChart() {
  const chart = historyCharts[state.previewType];
  const preview = chartPreview(state.job, state.previewType);
  const container = get("trace-components");
  if (!container || !preview) return;
  const keys = chart.panels || [state.previewType];
  const isAttitude = !!(chart.panels || chart.series);
  get("attitude-window").hidden = !isAttitude;
  const epochMs = Date.parse(state.job.epoch_utc_iso);
  const mode = get("trace-clock").value;
  const slider = get("trace-sample");
  slider.max = preview.t_s.length - 1;
  slider.value = state.sampleIndex;
  const sampleIndex = slider.valueAsNumber;
  const components = [];
  container.querySelectorAll(".trace-panel").forEach((panel, index) => {
    const key = keys[index];
    panel.hidden = !key;
    const legend = panel.querySelector(".trace-legend");
    if (!key) {
      legend.replaceChildren();
      return;
    }
    const current = historyCharts[key];
    const title = panel.querySelector(".trace-title");
    title.hidden = keys.length === 1;
    title.textContent = current.label;
    const canvas = panel.querySelector("canvas");
    canvas.setAttribute("aria-label", current.label + " 시계열 그래프");
    drawTrace(canvas, preview, current.series || key, { mode, epochMs, sampleIndex });
    const convention = panel.querySelector(".trace-convention");
    legend.hidden = convention.hidden = !current.series;
    if (!current.series) {
      legend.replaceChildren();
      return;
    }
    convention.textContent = current.convention;
    legend.innerHTML = current.series.map(({ key, label, color }) => {
      const value = preview[key][sampleIndex].toFixed(current.unit ? 3 : 5) + current.unit;
      components.push(`${label} ${value}`);
      return `<div style="--series-color:var(${color})"><dt>${label}</dt><dd>${value}</dd></div>`;
    }).join("");
  });
  const t = preview.t_s[sampleIndex];
  const zone = mode === "kst" ? "kst" : "utc";
  const sampleTime = formatMissionTime(epochMs, t, zone);
  const reading = [sampleTime && `${sampleTime} ${zone.toUpperCase()}`, `경과 ${fmt(t)}초`]
    .filter(Boolean).join(" · ");
  const count = `표시 표본 ${fmt(preview.t_s.length)}개`;
  if (isAttitude) {
    get("sample-reading").textContent = reading;
    slider.setAttribute("aria-valuetext", [reading, ...components].join(" · "));
    get("trace-range").textContent = count;
  } else {
    const values = preview[state.previewType];
    const orbitSecond = Math.round(t);
    const segment = state.job.tle_record?.segments?.find(
      ({ start_s, end_s }) => start_s <= orbitSecond && orbitSecond <= end_s
    );
    const fullReading = `${reading} · ${values[sampleIndex].toFixed(3)} ${chart.unit}` +
      (segment ? ` · TLE ${tleNumber(segment.index)}` : "");
    get("sample-reading").textContent = fullReading;
    slider.setAttribute("aria-valuetext", fullReading);
    get("trace-range").textContent = `${count} · 최솟값 ${Math.min(...values).toFixed(3)} ${chart.unit} · 최댓값 ${Math.max(...values).toFixed(3)} ${chart.unit}`;
  }
}
function connection(ok) {
  const el = get("connection");
  el.className = "connection " + (ok ? "on" : "off");
  el.querySelector("span").textContent = ok ? "서버 연결됨" : "연결 끊김";
  el.title = el.textContent;
}
async function refreshHistory() {
  const ticket = ++state.tabJobs;
  window.clearTimeout(state.timer);
  if (get("history").hidden) return;
  try {
    const data = await api("/api/history?limit=" + state.historyLimit);
    if (ticket !== state.tabJobs) return;
    connection(true);
    state.history = data.entries;
    state.historyTotal = data.total;
    const requested = location.hash.startsWith("#history/") ? location.hash.slice("#history/".length) : "";
    const first = state.history[0];
    const fallback = first?.kind === "job" ? first.id : null;
    let selected = requested || fallback;
    let nextJob = null;
    if (selected) {
      try {
        nextJob = await api("/api/jobs/" + encodeURIComponent(selected));
      } catch (error) {
        if (![400, 404, 409].includes(error.status) || !requested) throw error;
        if (ticket !== state.tabJobs) return;
        selected = fallback;
        window.history.replaceState(null, "", selected ? "#history/" + encodeURIComponent(selected) : "#history");
        if (selected) nextJob = await api("/api/jobs/" + encodeURIComponent(selected));
      }
    }
    if (ticket !== state.tabJobs) return;
    if (nextJob?.batch_name != null && locatedHistoryMember !== nextJob.id) {
      const detail = await api(`/api/batches/${encodeURIComponent(nextJob.batch_id)}?member=${encodeURIComponent(selected)}`);
      if (ticket !== state.tabJobs) return;
      historyBatches.locate(detail, selected);
      locatedHistoryMember = selected;
      locatedHistoryBatch = detail;
    } else if (nextJob?.batch_name == null) {
      locatedHistoryMember = null;
      locatedHistoryBatch = null;
    }
    state.selected = selected;
    historyList();
    if (state.job?.id !== nextJob?.id) state.sampleIndex = 0;
    const sameFinishedJob =
      state.job?.id === nextJob?.id && state.job?.status === "done" && !!get("trace-canvas");
    state.job = nextJob;
    if (!sameFinishedJob) result(state.job);
    if (
      state.history.some(j => ["running", "queued"].includes(j.status) || j.counts?.running || j.counts?.queued) ||
      ["running", "queued"].includes(state.job?.status)
    )
      state.timer = window.setTimeout(refreshHistory, 1200);
  } catch (err) {
    if (ticket === state.tabJobs) {
      connection(false);
      get("result-card").textContent = err.message;
      state.timer = window.setTimeout(refreshHistory, 4000);
    }
  }
}
function route() {
  const batchDialog = get("batch-delete-dialog");
  if (batchDialog.open) batchDialog.close();
  const dialog = get("delete-dialog");
  if (dialog.open) dialog.close("cancel");
  const sensorDialog = get("sensor-profile-dialog");
  if (sensorDialog.open) sensorDialog.close();
  const sensorList = get("sensor-list-dialog");
  if (sensorList.open) sensorList.close();
  const oldHash = location.hash;
  if (oldHash === "#collections/manual" || oldHash === "#collections/manual/") {
    window.history.replaceState(window.history.state, "", "#collections");
  }
  const [page, mode, id] = location.hash.split("/");
  const history = page === "#history";
  const filter = page === "#filter";
  const trainingGroups = page === "#filters";
  const experiments = page === "#experiments";
  const collections = page === "#collections";
  const cluster = page === "#cluster";
  const workspace = !history && !filter && !trainingGroups && !collections && !experiments && !cluster;
  const batch = page === "#workspace" && mode === "batch";
  const flight = page === "#workspace" && mode === "flight";
  const single = workspace && !batch && !flight;
  get("workspace").hidden = !workspace;
  get("single-generation").hidden = !single;
  get("workspace").querySelector(".hero").hidden = flight;
  get("flight-generation").hidden = !flight;
  if (single) window.ClusterPlacement?.mount(get("run"), "generate");
  get("batch-generation").hidden = !batch;
  get("history").hidden = !history;
  get("dataset-collections").hidden = !collections;
  get("filter-workbench").hidden = !filter;
  get("filter-training-groups").hidden = !trainingGroups;
  get("filter-experiments").hidden = !experiments;
  get("cluster-nodes").hidden = !cluster;
  for (const [linkId, active] of [["studio-link", workspace], ["history-link", history], ["collections-link", collections],
    ["cluster-link", cluster], ["filter-link", filter || trainingGroups || experiments], ["single-mode-link", single], ["batch-mode-link", batch], ["flight-mode-link", flight]]) {
    const link = get(linkId);
    link.classList.toggle("active", active);
    if (active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  clearTimeout(state.timer);
  if (!batch) window.DatasetBatches.leave();
  if (!flight) window.GracefoFlight.leave();
  if (!history) locatedHistoryMember = null;
  if (!experiments) window.FilterExperiments.leave();
  if (!trainingGroups) window.FilterTrainingGroups.leave();
  if (!cluster || ["catalog", "transfers", "jobs"].includes(mode)) window.ClusterNodes.leave();
  if (!cluster || mode !== "catalog") window.ClusterCatalog.leave();
  if (!cluster || mode !== "transfers") window.ClusterTransfers.leave();
  if (!cluster || mode !== "jobs") window.ClusterJobs.leave();
  ++state.tabJobs;
  if (history) {
    if (location.hash.startsWith("#history/") && location.hash !== "#history/" + state.job?.id) {
      state.job = null;
      result(null);
    } else if (state.job) result(state.job);
    refreshHistory();
  } else if (cluster && mode === "jobs") {
    window.ClusterJobs.open(id);
  } else if (cluster && mode === "transfers") {
    window.ClusterTransfers.open();
  } else if (cluster && mode === "catalog") {
    window.ClusterCatalog.open();
  } else if (cluster) {
    window.ClusterNodes.open(mode, id);
  } else if (collections) {
    if (mode === "replay") window.DatasetCollections.openReplay(id);
    else window.DatasetCollections.open(mode === "version" ? id : undefined, mode === "batch" ? id || "" : undefined);
  } else if (experiments) {
    window.FilterExperiments.open(mode, id);
  } else if (trainingGroups) {
    window.FilterTrainingGroups.open(mode, id);
  } else if (filter) {
    if (mode === "collection") window.FilterWorkbench.open(undefined, id);
    else window.FilterWorkbench.open(mode);
  } else {
    historyNotice("");
    if (batch) window.DatasetBatches.open(get("batch-generation"), id);
    else if (flight) window.GracefoFlight.open(id);
    else if (page === "#workspace" && ["truth", "orbit", "attitude"].includes(mode)) selectTab(mode);
    requestAnimationFrame(artForSettings);
  }
  window.scrollTo(0, 0);
}
function artForSettings() {
  let dims;
  try {
    dims = triplet(get("box")?.value || "", "");
    if (dims.some((d) => d <= 0)) dims = undefined;
  } catch {
    dims = undefined;
  }
  missionArt(dims);
}
function installListeners() {
  const editor = get("editor");
  installSensorProfileDialog();
  installSensorListDialog();
  editor.addEventListener("submit", (e) => e.preventDefault());
  editor.addEventListener("click", (e) => {
    const button = e.target.closest("button");
    if (!button) return;
    if (button.id === "tle-use-start") {
      const field = scenarioEpochField();
      field.value = button.dataset.utc;
      field.dispatchEvent(new Event("input", { bubbles: true }));
      field.focus();
    }
    if (button.hasAttribute("data-edit-sensor")) openSensorProfile(button);
    if (button.hasAttribute("data-add-profile") || button.hasAttribute("data-remove-profile")) {
      if (button.hasAttribute("data-add-profile")) addSensorProfile(button);
      else removeSensorProfile(button);
      setError("submit-error", "");
      sync();
    }
    if (button.id === "manage-sensors") openSensorList(button);
    if (button.hasAttribute("data-remove-sensor")) {
      const selected = Object.keys(selectedSensorChannels()).filter(kind => kind !== button.dataset.removeSensor);
      renderSensorChannels(selected);
      get("manage-sensors").focus();
      setError("submit-error", "");
      sync();
    }
    if (button.id === "sensor-model-reset") {
      resetSensorModel();
      setError("submit-error", "");
      sync();
    }
    if (button.dataset.tab) selectTab(button.dataset.tab);
    if (button.dataset.orbitPreset) applyOrbitPreset(button.dataset.orbitPreset);
    if (button.id === "save-spacecraft") saveSpacecraft();
    if (button.id === "save-ground-station") saveStation();
    if (button.id === "open-ground-station") showStationEditor();
    if (button.id === "open-spacecraft-surfaces") {
      const surfaceField = get(get("drag").checked ? "drag-area" : "srp-area");
      revealField(surfaceField);
    }
    if (button.id === "roundtrip-example" && !rows().length) {
      const initial = get("initial-target").value;
      const target = initial === "sun" ? "earth" : "sun";
      const span = Math.min(600, pointingScheduleDuration());
      if (!span) return;
      const commands = commandMode();
      const transition = (start, end, to) => commands
        ? {time_s: span * start, target: to}
        : {start_s: span * start, end_s: span * end, target: to};
      rows().push(transition(0.1, 0.2, target), transition(0.6, 0.7, initial));
      renderTransitions();
      window.DatasetBatches.scenarioChanged();
    }
    if (button.id === "add-transition") {
      const end = pointingScheduleDuration();
      if (!end) return;
      const list = rows(),
        last = list.at(-1),
        commands = commandMode();
      const start = last ? (commands ? last.time_s : last.end_s) : 0,
        remaining = Math.max(0, end - start);
      const t = Math.min(end, start + Math.min(10, Math.floor(remaining / 3)));
      list.push(
        commands
          ? {
              time_s: t,
              target: "earth",
            }
          : {
              start_s: t,
              end_s: Math.min(end, t + Math.min(20, Math.max(1, Math.floor(remaining / 2)))),
              target: "earth",
            }
      );
      renderTransitions();
      window.DatasetBatches.scenarioChanged();
    }
    if (button.dataset.remove !== undefined) {
      rows().splice(Number(button.dataset.remove), 1);
      renderTransitions();
      window.DatasetBatches.scenarioChanged();
    }
  });
  editor.addEventListener("input", (e) => {
    if (!state.settings) return;
    setError("submit-error", "");
    if (e.target.closest("#ground-station-fields")) {
      setError("ground-station-error", "");
      get("ground-station-status").textContent = "";
    }
    if (e.target.closest("#spacecraft-fields") || ["drag", "srp"].includes(e.target.id)) {
      setError("spacecraft-error", "");
      get("spacecraft-status").textContent = "";
    }
    if (e.target.hasAttribute("data-sensor-rate")) {
      state.pendingSensorRates.delete(e.target.id);
      state.sensorRates[e.target.id] = e.target.value;
    }
    updateRow(e.target);
    if (e.target.id === "box") artForSettings();
    sync();
  });
  editor.addEventListener("change", (e) => {
    if (!state.settings) return;
    if (e.target.matches("[data-channel-profile]")) {
      const channel = e.target.closest("[data-sensor-channel]");
      rememberSensorRows(channel);
      const kind = channel.dataset.sensorChannel;
      if (isGracefoProfile(e.target.value)) {
        state.pendingSensorRates.add(kind);
        get(kind).value = "";
      } else if (!state.sensorChannelProfiles[kind].some(isGracefoProfile) && state.pendingSensorRates.delete(kind)) {
        get(kind).value = state.sensorRates[kind];
      }
      syncSensorRateHints(channel);
      syncTemperatureControls();
    }
    if (e.target.matches("[data-channel-temperature]")) {
      const name = e.target.closest("[data-sensor-row]").querySelector("[data-channel-profile]").value;
      const kind = e.target.closest("[data-sensor-channel]").dataset.sensorChannel;
      state.sensorProfiles[name][kind].use_temperature = e.target.checked;
    }
    if (e.target.id === "tle-history") updateTleRecords();
    if (e.target.id === "spacecraft-select") chooseSpacecraft();
    if (e.target.id === "ground-station-select") chooseStation();
    if (e.target.id === "wheel-product") changeWheelProduct();
    if (e.target.id === "site-id") renameStationTarget(e.target.value.trim());
    if ((e.target.id === "drag" || e.target.id === "srp") && e.target.checked) {
      const drag = e.target.id === "drag";
      const area = get(e.target.id + "-area"), coefficient = get(drag ? "drag-cd" : "srp-cr");
      const profile = state.spacecraftCatalog.spacecraft.find((item) => item.model_tag === get("spacecraft-select").value);
      const unknownSurface = profile && (profile.uniform_box_m == null || profile.source_url) &&
        !(drag ? profile.drag_surface : profile.srp_surface);
      if (!area.value && !coefficient.value && unknownSurface) {
        get("spacecraft-status").textContent =
          (drag ? "항력" : "태양복사압") + " 면적과 계수가 미확인 상태입니다. 위성 물성에서 직접 입력하세요.";
        get("spacecraft-surfaces").open = true;
      } else if (!area.value && !coefficient.value) {
        area.value = 0.04;
        coefficient.value = drag ? 2.2 : 1.3;
        get("spacecraft-status").textContent =
          (drag ? "항력" : "복사압") + " 표면에 예시 면적과 계수를 채웠습니다. 위성 제원에 맞게 확인하세요.";
        get("spacecraft-surfaces").open = true;
      }
    }
    if (["site-name", "attitude-mode", "command-mode", "overrides"].includes(e.target.id)) {
      sync();
      renderTransitions();
    }
    if (e.target.id === "external-file") uploadFile();
    setError("submit-error", "");
    sync();
  });
  editor.querySelector(".tabs").addEventListener("keydown", (e) => {
    if (!["ArrowRight", "ArrowLeft", "Home", "End"].includes(e.key)) return;
    e.preventDefault();
    const tabs = Array.from(e.currentTarget.querySelectorAll('[role="tab"]'));
    let index = tabs.indexOf(e.target);
    if (e.key === "Home") index = 0;
    else if (e.key === "End") index = tabs.length - 1;
    else index = (index + (e.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
    selectTab(tabs[index].dataset.tab, true);
  });
  get("run").addEventListener("click", submitJob);
  get("reset").addEventListener("click", () => {
    renderForms();
    get("duration-preset").value = String(state.settings.duration_s);
    sync();
    artForSettings();
    setError("submit-error", "");
  });
  get("refresh").addEventListener("click", refreshHistory);
  get("job-list").addEventListener("click", (e) => {
    if (e.target.closest("[data-more-jobs]")) {
      state.historyLimit += 200;
      refreshHistory();
      return;
    }
    const btn = e.target.closest("[data-job]");
    if (btn) location.hash = "history/" + encodeURIComponent(btn.dataset.job);
  });
  window.addEventListener("hashchange", route);
  const redraw = () => {
    if (!get("workspace").hidden) artForSettings();
    if (!get("history").hidden) renderChart();
  };
  window.addEventListener("themechange", redraw);
  const observer = new ResizeObserver(redraw);
  observer.observe(document.querySelector(".hero"));
  observer.observe(get("result-card"));
}
// 실행기가 연 #login/<일회용 코드>는 주소창에서 바로 지우고 운영자 세션으로 바꾼 뒤 시작 화면에 머문다.
async function launcherLogin() {
  const match = /^#login\/([A-Za-z0-9_-]{43})$/.exec(location.hash);
  if (!match) return;
  window.history.replaceState(window.history.state, "", location.pathname + location.search);
  try {
    // 이미 로그인되어 있으면 쿠키를 바꾸지 않는다. 열려 있는 다른 탭의 CSRF 토큰이 그대로 유효하다.
    const status = await fetch("/api/cluster/status", { credentials: "same-origin", cache: "no-store", redirect: "error" });
    if (status.ok && (await status.json()).session === true) return;
    await fetch("/api/cluster/session", {
      method: "POST", credentials: "same-origin", cache: "no-store", redirect: "error",
      headers: { "Content-Type": "application/json" }, body: JSON.stringify({ code: match[1] }),
    });
  } catch {
    // 로그인하지 못해도 앱은 그대로 쓴다. 노드 네트워크 화면에서 다시 로그인할 수 있다.
  }
}
async function init() {
  const login = launcherLogin();
  paintIcons();
  installListeners();
  route();
  await login;
  try {
    [state.options, state.spacecraftCatalog, state.stationCatalog] = await Promise.all([
      api("/api/options"), api("/api/spacecraft"), api("/api/ground-stations"),
    ]);
    state.settings = state.options.defaults;
    renderForms();
    if (state.options.tle_sync) watchTleSync(state.options.tle_sync);
    selectTab(state.tab);
    connection(true);
    artForSettings();
    if (!get("history").hidden && state.job) result(state.job);
  } catch (err) {
    connection(false);
    setError("boot-error", "기본 설정을 불러올 수 없습니다. " + err.message);
  }
}
init();
