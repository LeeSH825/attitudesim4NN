"use strict";

const spacecraftHelp = "물성 변경은 이번 실행에 적용됩니다. TLE와 초기 궤도는 궤도·환경 탭에서 선택하세요.";

function spacecraftOptions(selected) {
  return state.spacecraftCatalog.spacecraft.map((profile) =>
    opt(profile.model_tag, profile.model_tag, selected)
  ).join("") + opt("", "새 위성 추가…", selected);
}

function spacecraftReference(profile) {
  if (!profile) return "";
  const details = [];
  if (profile.form_factor) details.push("규격 " + esc(profile.form_factor));
  if (profile.uniform_box_m == null || profile.source_url) {
    const unknown = [
      ["uniform_box_m", "본체 XYZ 치수"], ["inertia_kg_m2", "실측 관성 텐서"],
      ["drag_surface", "항력 면적·계수"], ["srp_surface", "태양복사압 면적·계수"],
    ].filter(([key]) => profile[key] == null).map(([, label]) => label);
    if (unknown.length) details.push(unknown.join(", ") + " 미확인");
  }
  if (typeof profile.source_url === "string" && /^https?:\/\//i.test(profile.source_url)) {
    details.push('<a href="' + esc(profile.source_url) + '" target="_blank" rel="noopener noreferrer">제원 출처</a>');
  }
  return details.join(" · ");
}

function spacecraftFields(profile) {
  const optional = 'step="any" min="0"';
  const reference = spacecraftReference(profile);
  return `<div class="form-section"><fieldset id="spacecraft-fields" aria-label="위성 물성">
    <label class="field"><span>저장된 위성</span>
      <select id="spacecraft-select" aria-describedby="spacecraft-help">${spacecraftOptions(profile.model_tag)}</select>
    </label>
    <p class="hint" id="spacecraft-help">${spacecraftHelp}</p>
    <p class="hint" id="spacecraft-reference"${reference ? "" : " hidden"}>${reference}</p>
    <p class="hint" id="spacecraft-orbit-note" hidden></p>` +
    grid(
      field("model", "위성 모델 태그", profile.model_tag, "text", 'maxlength="80" required') +
      number("mass", "질량 (kg)", profile.mass_kg, 0, "any") +
      field("box", "본체 크기 X, Y, Z (m)", profile.uniform_box_m?.join(", ") || "", "text",
        'placeholder="XYZ 치수 미상 · 직접 입력 가능"') +
      field("inertia", "관성 텐서 (kg·m², JSON)", profile.inertia_kg_m2 ? JSON.stringify(profile.inertia_kg_m2) : "",
        "text", 'placeholder="치수가 있으면 균일 상자로 계산"')
    ) +
    '<details class="fold" id="spacecraft-surfaces"><summary>항력·태양복사압 표면 (선택)</summary>' +
    grid(
      field("drag-area", "항력 유효 면적 (m²)", profile.drag_surface?.area_m2, "number", optional) +
      field("drag-cd", "항력 계수", profile.drag_surface?.cd, "number", optional) +
      field("srp-area", "복사압 유효 면적 (m²)", profile.srp_surface?.area_m2, "number", optional) +
      field("srp-cr", "복사압 반사 계수", profile.srp_surface?.cr, "number", optional)
    ) + hint("각 표면의 면적과 계수는 함께 입력합니다. 힘의 적용 여부는 궤도·환경 탭의 추가 환경 설정에서 선택하세요.") +
    '</details><button type="button" id="save-spacecraft" class="button secondary" hidden>새 위성 저장</button>' +
    '<p class="hint" id="spacecraft-status" role="status"></p>' +
    '<div id="spacecraft-error" class="alert" role="alert" hidden></div></fieldset></div>';
}

function loadSpacecraftFields(profile) {
  get("model").value = profile.model_tag;
  get("mass").value = profile.mass_kg;
  get("box").value = profile.uniform_box_m?.join(", ") || "";
  get("inertia").value = profile.inertia_kg_m2 ? JSON.stringify(profile.inertia_kg_m2) : "";
  get("drag-area").value = profile.drag_surface?.area_m2 ?? "";
  get("drag-cd").value = profile.drag_surface?.cd ?? "";
  get("srp-area").value = profile.srp_surface?.area_m2 ?? "";
  get("srp-cr").value = profile.srp_surface?.cr ?? "";
}

function chooseSpacecraft() {
  const tag = get("spacecraft-select").value;
  const profiles = state.spacecraftCatalog.spacecraft;
  const profile = profiles.find((p) => p.model_tag === tag);
  const reference = get("spacecraft-reference");
  reference.innerHTML = spacecraftReference(profile);
  reference.hidden = !reference.textContent;
  setError("spacecraft-error", "");
  get("spacecraft-status").textContent = "";
  get("save-spacecraft").hidden = !!tag;
  if (tag) {
    loadSpacecraftFields(profile);
    get("spacecraft-help").textContent = spacecraftHelp;
    if (usesOrbitIntegrator(selectedSource()) &&
        ((get("drag").checked && !profile.drag_surface) || (get("srp").checked && !profile.srp_surface))) {
      get("spacecraft-surfaces").open = true;
      get("spacecraft-status").textContent =
        "선택한 힘에 필요한 표면 제원이 비어 있습니다. 유효 면적과 계수를 입력하거나 궤도·환경 탭에서 해당 힘을 해제하세요.";
    }
  } else {
    if (profiles.some((p) => p.model_tag === get("model").value.trim())) get("model").value = "";
    get("spacecraft-help").textContent = "현재 물성을 복사했습니다. 새 모델 태그와 물성을 입력한 뒤 새 위성 저장을 누르세요.";
    get("model").focus();
  }
  artForSettings();
  sync();
}

function spacecraftSurface(prefix, coefficient, title) {
  const area = get(prefix + "-area");
  const coeff = get(prefix + "-" + coefficient);
  if (!area.value && !coeff.value && !area.validity.badInput && !coeff.validity.badInput) return null;
  if (!(area.valueAsNumber > 0 && coeff.valueAsNumber >= 0)) {
    revealField(area.valueAsNumber > 0 ? coeff : area);
    throw new Error(title + "에는 0보다 큰 유효 면적과 0 이상의 계수를 함께 입력하세요.");
  }
  return { area_m2: area.valueAsNumber, [coefficient]: coeff.valueAsNumber };
}

function readSpacecraftFields() {
  const tag = get("model").value.trim(), mass = n("mass");
  const box = get("box").value.trim() ? parseField("box", triplet, "본체 크기") : null;
  if (!tag) {
    revealField(get("model"));
    throw new Error("위성 모델 태그를 입력하세요.");
  }
  if (!(mass > 0) || (box && !box.every((length) => length > 0))) {
    revealField(get(mass > 0 ? "box" : "mass"));
    throw new Error("질량과 본체 크기에 양수를 입력하세요.");
  }
  return {
    model_tag: tag, mass_kg: mass, uniform_box_m: box,
    inertia_kg_m2: get("inertia").value.trim() ? parseField("inertia", parseObject, "관성 텐서") : null,
    drag_surface: spacecraftSurface("drag", "cd", "항력 표면"),
    srp_surface: spacecraftSurface("srp", "cr", "복사압 표면"),
  };
}

function validateSpacecraftInertia(cfg) {
  const prescribed = cfg.orbit_source === "external" || cfg.tle?.selection === "nearest_each_sample";
  if (prescribed && cfg.attitude?.model !== "reaction_wheels") return;
  if (cfg.spacecraft?.uniform_box_m || cfg.spacecraft?.inertia_kg_m2) return;
  const message = "선택한 동역학을 계산하려면 본체 XYZ 치수 또는 관성 텐서를 입력하세요.";
  revealField(get("box"));
  setError("spacecraft-error", message);
  throw new Error(message);
}

function validateForceSurfaces(cfg) {
  const dynamics = cfg.dynamics;
  if (!dynamics || cfg.orbit_source === "external" || cfg.tle?.selection === "nearest_each_sample") return;
  const missing = dynamics.atmospheric_drag && !cfg.spacecraft?.drag_surface ? ["항력", "drag-area"]
    : dynamics.solar_radiation_pressure && !cfg.spacecraft?.srp_surface ? ["태양복사압", "srp-area"] : null;
  if (!missing) return;
  revealField(get(missing[1]));
  const message = missing[0] + " 유효 면적과 계수를 입력하거나 궤도·환경 탭에서 해당 힘을 해제하세요.";
  setError("spacecraft-error", message);
  throw new Error(message);
}

async function saveSpacecraft() {
  if (get("spacecraft-select").value || state.savingSpacecraft) return;
  const fields = get("spacecraft-fields");
  setError("spacecraft-error", "");
  get("spacecraft-status").textContent = "";
  try {
    for (const input of fields.querySelectorAll("input")) {
      if (!input.checkValidity()) {
        for (let el = input; el !== fields; el = el.parentElement) if (el.tagName === "DETAILS") el.open = true;
        input.reportValidity();
        return;
      }
    }
    const profile = readSpacecraftFields();
    state.savingSpacecraft = true;
    fields.disabled = true;
    get("spacecraft-status").textContent = "저장 중…";
    sync();
    const saved = await api("/api/spacecraft", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(profile),
    });
    state.spacecraftCatalog.spacecraft.push(saved);
    const picker = get("spacecraft-select");
    picker.innerHTML = spacecraftOptions(saved.model_tag);
    chooseSpacecraft();
    get("spacecraft-status").textContent = saved.model_tag + " 위성을 저장했습니다.";
  } catch (error) {
    get("spacecraft-status").textContent = "";
    setError("spacecraft-error", error.message);
  } finally {
    state.savingSpacecraft = false;
    fields.disabled = false;
    if (get("spacecraft-select").value) get("spacecraft-select").focus();
    sync();
  }
}
