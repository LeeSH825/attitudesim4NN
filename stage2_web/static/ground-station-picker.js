"use strict";

function stationTitle(site) {
  return site.display_name && site.display_name !== site.station_id
    ? site.display_name + " (" + site.station_id + ")" : site.station_id;
}

function stationOptions(selected) {
  return state.stationCatalog.ground_stations.map((site) =>
    opt(site.station_id, stationTitle(site), selected)
  ).join("") + opt("", "새 지상국 추가…", selected);
}

function stationFields(site) {
  return `<div class="form-section"><fieldset id="ground-station-fields" aria-label="지상국">
    <label class="field"><span>저장된 지상국</span>
      <select id="ground-station-select" aria-describedby="ground-station-help">${stationOptions(site.station_id)}</select>
    </label><p class="hint" id="ground-station-help">좌표와 지향축 변경은 이번 실행에 적용됩니다.</p>` +
    grid(field("site-id", "지상국 식별자", site.station_id, "text", "readonly") +
      field("site-name", "표시 이름", site.display_name, "text", "readonly")) +
    grid(field("site-lat", "위도 (°)", site.latitude_deg, "number", 'step="any" min="-90" max="90"') +
      field("site-lon", "경도 (°, 동경 +)", site.longitude_deg, "number", 'step="any"') +
      field("site-h", "WGS84 타원체고 (m)", site.height_m, "number", 'step="any"'), 3) +
    fold("지상국 지향축 (본체 좌표계)",
      grid(field("site-axis", "안테나 지향축 (본체 XYZ)", site.axis_B.join(", ")) +
        field("site-roll", "안테나 롤 기준축 (본체 XYZ)", site.roll_axis_B.join(", ")))) +
    '<button type="button" id="save-ground-station" class="button secondary" hidden>새 지상국 저장</button>' +
    '<p class="hint" id="ground-station-status" role="status"></p>' +
    '<div id="ground-station-error" class="alert" role="alert" hidden></div></fieldset></div>';
}

function showStationEditor() {
  revealField(get("ground-station-select"));
}

function validStationId(id) {
  return id.length > 0 && !["sun", "earth", "__proto__", "constructor", "prototype"].includes(id.toLowerCase());
}

function renameStationTarget(next) {
  if (validStationId(next) && next !== state.siteName) {
    const previous = state.siteName;
    state.siteName = next;
    const initial = get("initial-target").value;
    const visibility = get("visibility-station").value;
    let changedTarget = initial === previous || (get("station-visibility-enabled").checked && visibility === previous);
    for (const row of [...state.transitions, ...state.commandRows]) {
      if (row.target === previous) {
        row.target = next;
        changedTarget = true;
      }
    }
    renderTransitions(initial === previous ? next : initial, visibility === previous ? next : visibility);
    if (changedTarget) get("ground-station-status").textContent =
      `지향 설정의 대상도 변경했습니다. ${previous} → ${next}`;
  } else {
    renderTransitions();
  }
}

function chooseStation() {
  const id = get("ground-station-select").value;
  const profile = state.stationCatalog.ground_stations.find((item) => item.station_id === id);
  setError("ground-station-error", "");
  get("ground-station-status").textContent = "";
  get("save-ground-station").hidden = !!profile;
  get("site-id").readOnly = get("site-name").readOnly = !!profile;
  if (profile) {
    get("site-id").value = id;
    get("site-name").value = profile.display_name;
    get("site-lat").value = profile.latitude_deg;
    get("site-lon").value = profile.longitude_deg;
    get("site-h").value = profile.height_m;
    get("site-axis").value = profile.axis_B.join(", ");
    get("site-roll").value = profile.roll_axis_B.join(", ");
    get("ground-station-help").textContent = "좌표와 지향축 변경은 이번 실행에 적용됩니다.";
    renameStationTarget(id);
  } else {
    get("site-id").value = "";
    get("site-name").value = "";
    get("ground-station-help").textContent = "현재 좌표와 지향축을 복사했습니다. 새 식별자를 입력하고 지상국을 저장하세요.";
    get("site-id").focus();
  }
}

function readStation() {
  const id = get("site-id").value.trim();
  if (!validStationId(id)) {
    revealField(get("site-id"));
    throw new Error("태양·지구와 구분되는 지상국 식별자를 입력하세요.");
  }
  const latitude = n("site-lat"), longitude = n("site-lon"), height = n("site-h");
  if (![latitude, longitude, height].every(Number.isFinite) || Math.abs(latitude) > 90) {
    const field = ["site-lat", "site-lon", "site-h"].find((key) => !Number.isFinite(n(key))) || "site-lat";
    revealField(get(field));
    throw new Error("위도(−90°~90°), 경도, WGS84 타원체고를 확인하세요.");
  }
  return { station_id: id, display_name: get("site-name").value.trim() || id, latitude_deg: latitude,
    longitude_deg: longitude, height_m: height, axis_B: parseField("site-axis", triplet, "안테나 지향축"),
    roll_axis_B: parseField("site-roll", triplet, "안테나 롤 기준축") };
}

function stationGeometry({ latitude_deg, longitude_deg, height_m, axis_B, roll_axis_B }) {
  return { latitude_deg, longitude_deg, height_m, axis_B, roll_axis_B };
}

function includeTargetStations(attitude) {
  if (!plain(attitude?.ground_stations)) return;
  const schedule = attitude.schedule_s;
  const rows = [...(Array.isArray(schedule?.transitions) ? schedule.transitions : []),
    ...(Array.isArray(attitude.commands) ? attitude.commands : [])];
  const names = new Set([attitude.initial_target, schedule?.initial_target, attitude.station_visibility?.station_id,
    ...rows.map((row) => row?.target)]);
  for (const id of names) {
    if (typeof id !== "string" || id === "sun" || id === "earth") continue;
    const stored = state.stationCatalog.ground_stations.find((item) => item.station_id === id);
    const configured = state.settings.attitude.ground_stations;
    const baseline = stored ? stationGeometry(stored) : Object.hasOwn(configured, id) ? configured[id] : null;
    if (baseline) attitude.ground_stations[id] = { ...baseline, ...attitude.ground_stations[id] };
  }
}

async function saveStation() {
  if (state.savingStation || get("ground-station-select").value) return;
  const fields = get("ground-station-fields");
  setError("ground-station-error", "");
  try {
    const profile = readStation();
    state.savingStation = true;
    fields.disabled = true;
    get("ground-station-status").textContent = "저장 중…";
    sync();
    const saved = await api("/api/ground-stations", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(profile),
    });
    state.stationCatalog.ground_stations.push(saved);
    get("ground-station-select").innerHTML = stationOptions(saved.station_id);
    chooseStation();
    get("ground-station-status").textContent = saved.display_name + " 지상국을 저장했습니다.";
  } catch (error) {
    get("ground-station-status").textContent = "";
    setError("ground-station-error", error.message);
  } finally {
    state.savingStation = false;
    fields.disabled = false;
    if (get("ground-station-select").value) get("ground-station-select").focus();
    sync();
  }
}
