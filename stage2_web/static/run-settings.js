"use strict";

const savedSettingLabels = {
  name: "실행 이름", epoch_utc_iso: "시작 시각 (UTC)", duration_s: "실행 기간 (s)",
  orbit_source: "궤도 입력 방식", model_tag: "위성 모델 태그", mass_kg: "질량 (kg)",
  spacecraft_profile: "선택한 위성",
  uniform_box_m: "본체 크기 XYZ (m)", inertia_kg_m2: "관성 텐서 (kg·m²)",
  drag_surface: "항력 표면", srp_surface: "태양복사압 표면", area_m2: "유효 면적 (m²)",
  cd: "항력 계수", cr: "복사압 계수", altitude_m: "궤도 고도 (m)", eccentricity: "이심률",
  inclination_deg: "경사각 (°)", raan_deg: "승교점 적경 (°)", arg_periapsis_deg: "근지점 인수 (°)",
  true_anomaly_deg: "진근점 이각 (°)", r_I_m: "J2000 위치 (m)", v_I_m_s: "J2000 속도 (m/s)",
  selection: "TLE 선택 방식", history_id: "TLE 이력 ID", history_label: "TLE 이력 목록",
  index: "선택한 기록 번호", epoch_utc: "TLE 기준 시각 (UTC)",
  path: "TLE 이력 파일", satellite_id: "위성 카탈로그 번호", catalog_size: "이력 기록 수",
  segments: "적용 TLE 구간", received_at_utc: "수신 시각 (UTC)", lines: "TLE 원문",
  tle_lines: "TLE 원문", frame_transform: "좌표계 변환", interpolation: "보간 방법", upload_id: "CSV 업로드 ID",
  earth_gravity: "지구 중력", third_bodies: "추가 천체 중력", atmospheric_drag: "대기 항력",
  solar_radiation_pressure: "태양복사압", force_models: "추가 힘 모델",
  reference_altitude_m: "기준 고도 (m)", reference_density_kg_m3: "기준 밀도 (kg/m³)",
  scale_height_m: "척도 높이 (m)", integration_step_s: "내부 적분 간격 (s)",
  environment_step_s: "환경 출력 간격 (s)", model: "모델", coefficients_nt: "쌍극자 계수 (nT)",
  targets: "추가 조회 천체", record_positions: "위치 기록 천체", knot_step_s: "자세 노드 간격 (s)",
  sun_axis_B: "태양 지향축 (본체 XYZ)", roll_axis_B: "롤 기준축 (본체 XYZ)",
  earth_axis_B: "지구 지향축 (본체 XYZ)", earth_roll_axis_B: "지구 지향 롤축 (본체 XYZ)",
  schedule_s: "지향 전환 일정", commands: "지향 명령", initial_target: "초기 지향 대상", target: "지향 대상",
  repeat: "지향 일정 반복", mode: "방식", period_s: "반복 주기 (초)",
  station_visibility: "지상국 고도각 조건", station_id: "지상국 식별자",
  min_elevation_deg: "최소 고도각 (°)", slew_s: "진입·복귀 각각의 기동 시간 (초)", min_contact_s: "최소 가시 시간 (초)",
  start_s: "시작 (s)", end_s: "종료 (s)", time_s: "명령 시각 (s)",
  ground_station_profile: "선택한 지상국 식별자", ground_stations: "실행에 설정된 지상국",
  latitude_deg: "위도 (°)", longitude_deg: "경도 (°)",
  height_m: "WGS84 타원체고 (m)", axis_B: "축 (본체 XYZ)",
  control_step_s: "제어 주기 (s)", gains: "제어 이득", K: "자세 이득 K", P: "각속도 이득 P",
  wheel_product_id: "반작용휠 제품 ID", wheel_product: "선택 당시의 제품 제원",
  manufacturer: "제조사", specifications: "제조사 표기값", source_url: "제조사 제원 출처",
  inertia_source_url: "회전자 관성 출처", notes: "제원 설명", max_speed_rpm: "최대 휠 속도 (rpm)",
  torque_at_rated_momentum_mNm: "정격 각운동량에서의 토크 (mN·m)", max_torque_mNm: "최대 토크 (mN·m)",
  momentum_mNms: "각운동량 (mN·m·s)", momentum_at_rpm: "각운동량 기준 속도 (rpm)",
  wheel: "공통 휠 제원", wheels: "개별 휠", spin_inertia_kg_m2: "회전자 관성 모멘트 (kg·m²)",
  max_torque_Nm: "최대 토크 (N·m)", max_speed_rad_s: "최대 각속도 (rad/s)",
  initial_speed_rad_s: "초기 각속도 (rad/s)", gyro_rate_hz: "자이로 표본율 (Hz)",
  mag_rate_hz: "자력계 표본율 (Hz)", chunk_duration_s: "청크 길이 (s)",
  window_s: "창 길이 (s)", seed: "난수 시드",
  noise_scale: "백색 잡음 배율", profiles: "센서 프로파일", sensors: "센서별 설정",
  gyro: "Gyro · 자이로", mag: "Mag · 자력계", profile: "프로파일", use_temperature: "온도 효과 적용",
};

function stationVisibilityDisclosure(rule, epochUtc) {
  const intervals = rule.intervals_s;
  const skipped = rule.skipped_intervals_s?.length ?? 0;
  const title = `지상국 고도각 · ${rule.station_id} · ${fmt(rule.min_elevation_deg)}° 이상` +
    (skipped ? ` · ${fmt(rule.min_contact_s)}초 미만 ${fmt(skipped)}개 건너뜀` : "");
  if (!intervals.length) {
    const note = document.createElement("p");
    note.className = "history-msg";
    note.textContent = title + " · 해당 구간 없음 (0개)";
    return note;
  }
  const details = document.createElement("details");
  details.className = "tle-provenance";
  const pageSize = 25;
  const pageCount = Math.ceil(intervals.length / pageSize);
  const epochMs = Date.parse(epochUtc);
  function timeCell(seconds) {
    const utc = formatMissionTime(epochMs, seconds);
    return `<td>${fmt(seconds)}초${utc ? `<small>${esc(utc)} UTC</small>` : ""}</td>`;
  }
  details.innerHTML = `<summary>${esc(title)} · ${fmt(intervals.length)}개 구간</summary>
    <div class="tle-segments"><table><caption>최소 고도각 조건을 만족한 구간 (실행 시작 기준)</caption>
    <thead><tr><th scope="col">구간</th><th scope="col">시작</th><th scope="col">종료</th></tr></thead>
    <tbody></tbody></table></div>${pageCount > 1 ? '<div class="dc-actions"><button type="button" class="mini-button" data-step="-1">이전</button><span role="status"></span><button type="button" class="mini-button" data-step="1">다음</button></div>' : ""}`;
  let page = 0;
  function renderPage() {
    const first = page * pageSize;
    details.querySelector("tbody").innerHTML = intervals.slice(first, first + pageSize).map(([start, end], i) =>
      `<tr><td>${fmt(first + i + 1)}</td>${timeCell(start)}${timeCell(end)}</tr>`).join("");
    if (pageCount > 1) {
      details.querySelector('[data-step="-1"]').disabled = page === 0;
      details.querySelector('[data-step="1"]').disabled = page + 1 === pageCount;
      details.querySelector('[role="status"]').textContent = `${fmt(page + 1)} / ${fmt(pageCount)}`;
    }
  }
  details.addEventListener("toggle", () => {
    if (details.open && !details.querySelector("tbody").children.length) renderPage();
  });
  for (const button of details.querySelectorAll("[data-step]")) {
    button.addEventListener("click", () => { page += Number(button.dataset.step); renderPage(); });
  }
  return details;
}

const savedChoiceKeys = new Set(["orbit_source", "selection", "earth_gravity", "model", "target", "initial_target",
  "third_bodies", "targets", "record_positions"]);

function savedValue(key, value) {
  if (value === null) {
    if (key === "wheel_product_id") return "직접 설정";
    if (key === "inertia_kg_m2") return "균일 상자로 계산";
    if (key === "atmospheric_drag") return "사용 안 함";
    return "미설정";
  }
  if (typeof value === "boolean") return value ? "사용" : "사용 안 함";
  if (Array.isArray(value)) {
    if (!value.length) return "없음";
    if (key === "segments" || key === "received_at_utc") return value.length + "건";
    if (key === "lines" || key === "tle_lines") return '<code class="tle-lines">' + esc(value.join("\n")) + "</code>";
    if (value.every((item) => item === null || typeof item !== "object")) {
      return value.map((item) => savedValue(key, item)).join(", ");
    }
    if (value.every((item) => Array.isArray(item) && item.every(Number.isFinite))) {
      return esc(value.map((row) => "[" + row.join(", ") + "]").join(" · "));
    }
  }
  if (typeof value === "object") {
    const entries = Object.entries(value);
    if (!entries.length) return "없음";
    const items = entries.map(([name, item]) => {
      const title = Array.isArray(value) ? String(Number(name) + 1) :
        (key !== "ground_stations" && Object.hasOwn(savedSettingLabels, name) ? savedSettingLabels[name] : name);
      return savedRow(title, savedValue(name, item));
    }).join("");
    return '<details class="setting-nested"><summary>상세 ' + entries.length + '개</summary><dl>' + items + '</dl></details>';
  }
  if (key === "orbit_source" && value === "external_states") return "외부 궤적";
  if (key === "mode" && ["once", "orbit", "period"].includes(value))
    return {once: "한 번 실행", orbit: "궤도 주기마다", period: "직접 지정한 주기마다"}[value];
  if (key === "source_url" || key === "inertia_source_url") return wheelSourceLink(value, "자료 열기") || esc(value);
  if (savedChoiceKeys.has(key) && Object.hasOwn(labels, value)) return esc(labels[value]);
  return value === "" ? "빈 문자열" : esc(value);
}

function savedRow(title, html) {
  return "<div><dt>" + esc(title) + "</dt><dd>" + html + "</dd></div>";
}

function settingsGroup(title, fields, note = "") {
  const rows = Object.entries(fields).filter(([, value]) => value !== undefined);
  if (!rows.length && !note) return "";
  const body = rows.map(([key, value]) =>
    savedRow(Object.hasOwn(savedSettingLabels, key) ? savedSettingLabels[key] : key, savedValue(key, value))
  ).join("");
  return '<section><h3>' + esc(title) + "</h3>" + (note ? hint(esc(note)) : "") + "<dl>" + body + "</dl></section>";
}

function settingsJson(parent, title, value) {
  const details = document.createElement("details");
  details.className = "settings-json";
  details.innerHTML = "<summary>" + esc(title) + "</summary><pre></pre>";
  const pre = details.querySelector("pre");
  details.addEventListener("toggle", () => {
    if (details.open && !pre.hasChildNodes()) pre.textContent = JSON.stringify(value, null, 2);
  });
  parent.append(details);
}

function showSavedSettings(body, snapshot) {
  const cfg = snapshot.configuration ?? snapshot.request;
  const { name, epoch_utc_iso, duration_s, orbit_source, spacecraft, spacecraft_profile, orbit, cartesian, tle, tle_lines, upload_id,
    dynamics, sampling, magnetic_field, ephemeris, attitude, ground_station_profile, actuator, environment_step_s, truth, stage3, ...extra } = cfg;
  const savedTruth = truth && ("gyro_rate_hz" in truth || "mag_rate_hz" in truth)
    ? truth : {gyro_rate_hz: 10, mag_rate_hz: 1, ...truth};
  const external = ["external", "external_states"].includes(orbit_source);
  const selectedTag = spacecraft_profile ?? snapshot.request?.spacecraft_profile;
  const vehicle = { ...spacecraft };
  if (vehicle.uniform_box_m === null) {
    vehicle.uniform_box_m = "미상";
    if (vehicle.inertia_kg_m2 === null) vehicle.inertia_kg_m2 = "미상";
  }
  if (selectedTag && selectedTag !== vehicle.model_tag) vehicle.spacecraft_profile = selectedTag;
  const pointing = { ...attitude };
  const stationId = ground_station_profile ?? snapshot.request?.ground_station_profile;
  if (stationId && (pointing.ground_stations || !snapshot.configuration)) pointing.ground_station_profile = stationId;
  let dynamicsNote = "";
  if (external || tle?.selection === "nearest_each_sample") {
    dynamicsNote = (external ? "외부 궤적" : "시각별 SGP4") + "으로 위치·속도를 구해, 아래 궤도 적분 설정은 적용되지 않습니다.";
  }
  const initial = { ...orbit, ...cartesian, ...tle, tle_lines, upload_id: upload_id ?? (external ? snapshot.request?.upload_id : undefined) };
  // Plan details and their full TLE lines remain accessible in the saved JSON.
  delete initial.start_utc_iso;
  delete initial.duration_s;
  delete initial.plan_version;
  let provenance = "";
  if (!snapshot.configuration) provenance = "저장된 생성 설정이 없어 당시 입력한 요청을 표시합니다.";
  else if (snapshot.configuration_source?.endsWith("environment/run.json")) provenance = "환경 실행 파일에 보관된 설정입니다.";
  body.innerHTML = (provenance ? hint(esc(provenance)) : "") + '<div class="settings-groups">' + [
    settingsGroup("시나리오", { name, epoch_utc_iso, duration_s, orbit_source }),
    settingsGroup("위성 물성", vehicle),
    settingsGroup("초기 궤도", initial),
    settingsGroup("궤도 동역학", { ...dynamics, ...sampling }, dynamicsNote),
    settingsGroup("자기장", magnetic_field ?? {}),
    settingsGroup("천체력", ephemeris ?? {}),
    settingsGroup("자세·지향", pointing),
    settingsGroup("자세 구동기", actuator ?? {}),
    settingsGroup("참값·출력", { environment_step_s, ...savedTruth }),
    stage3 ? settingsGroup("센서 설정", {
      "로컬 센서 데이터 생성": stage3.enabled,
      "결과 ZIP에 센서 데이터셋 포함": stage3.include_in_zip ?? stage3.enabled,
      window_s: stage3.window_s, seed: stage3.seed,
      noise_scale: stage3.noise_scale,
      "토커 항": stage3.torquer_term === "none" ? noTorquerTermText : undefined,
      ...(stage3.sensors ? { sensors: stage3.sensors } : { profiles: stage3.profiles }),
    }) : "",
    settingsGroup("추가 설정", extra),
  ].join("") + "</div>";
  if (stage3?.sensor_model)
    settingsJson(body, "센서 모델 계수 (JSON)", stage3.sensor_model);
  if (snapshot.configuration) settingsJson(body, "전체 생성 설정 (JSON)", snapshot.configuration);
  if (snapshot.request) settingsJson(body, "입력 요청 원문 (JSON)", snapshot.request);
}

function runSettingsDisclosure(jobId) {
  const details = document.createElement("details");
  details.className = "run-settings";
  details.dataset.job = jobId;
  details.innerHTML = "<summary>생성 설정</summary><div class='settings-body'></div>";
  const body = details.querySelector(".settings-body");
  let loaded = false;
  let loading = false;
  async function load() {
    if (!details.open || loading || loaded) return;
    loading = true;
    body.innerHTML = '<p class="hint" role="status">저장된 설정을 불러오는 중입니다.</p>';
    try {
      const snapshot = await api("/api/jobs/" + encodeURIComponent(jobId) + "/settings");
      showSavedSettings(body, snapshot);
      loaded = true;
    } catch (error) {
      body.innerHTML = '<p class="hint" role="status"></p>';
      body.firstChild.textContent = error.message;
      if (error.status !== 404) {
        const retry = document.createElement("button");
        retry.type = "button";
        retry.className = "mini-button";
        retry.textContent = "다시 시도";
        retry.addEventListener("click", load);
        body.append(retry);
      }
    } finally {
      loading = false;
    }
  }
  details.addEventListener("toggle", load);
  return details;
}
