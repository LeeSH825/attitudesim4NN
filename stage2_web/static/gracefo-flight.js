"use strict";

window.GracefoFlight = (() => {
  const root = "/api/gracefo-flight";
  const host = () => document.getElementById("flight-generation");
  const el = key => document.getElementById("flight-" + key);
  const stages = ["verify", "extract", "survey", "field", "coeff", "register"];
  const fieldKeys = {
    verify: ["archives", "sha_list", "python"],
    survey: ["window_seconds", "history_seconds", "quality", "max_gyro_gap_s", "same_time", "placement", "dates", "test_saturation"],
    field: ["field_inputs"],
    register: ["arw"],
  };
  const qualityOptions = [
    ["a_one_camera", "(가) 별 추적기 1개 이상 · IMU 빈틈 ≤ 상한 · 자력계 매초 새 값 · GPS 궤도 완전"],
    ["b_two_cameras", "(나) (가) + 별 추적기 2개 이상"],
    ["c_no_torquer_saturation", "(다) (가) + 토커 전류 포화 후보(|I| ≥ 109.9 mA) 초 제외"],
    ["old_kit_reference", "예전 키트 기준(참고) · (나) + SCA1B 품질 표지 모두 0"],
  ];
  const statusNames = {pending: "대기", queued: "대기열에서 기다리는 중", running: "진행 중", completed: "완료",
    failed: "실패", interrupted: "중단됨", cancelled: "취소됨", stale: "입력이 바뀌었습니다. 다시 실행하세요."};
  const numbers = new Set(["window_seconds", "history_seconds", "max_gyro_gap_s", "arw"]);
  let record = null;
  let ticket = 0;
  let pollTimer;
  let saving = Promise.resolve();
  let sending = false;
  let splitSignature;
  const edits = new Set();
  const draftTimers = new Map();

  function hint(key, value) {
    return value ? `<p class="hint" id="flight-${key}-hint">지난번 값: ${value}</p>` : "";
  }

  function field(key, title, recommendation, attributes = 'type="text"') {
    return `<div class="field"><label for="flight-${key}">${title}</label>
      <input id="flight-${key}" data-key="${key}" ${attributes} autocomplete="off"
      ${recommendation ? `aria-describedby="flight-${key}-hint"` : ""}>${hint(key, recommendation)}</div>`;
  }

  function choices(key, title, options, recommendation) {
    return `<fieldset class="flight-choices" aria-describedby="flight-${key}-hint"><legend>${title}</legend>
      ${options.map(([value, label]) => `<label><input type="radio" data-key="${key}" name="flight-${key}" value="${value}">${label}</label>`).join("")}
      ${hint(key, recommendation)}</fieldset>`;
  }

  function action(stage, label) {
    return `<div class="flight-actions"><button type="button" class="run" id="flight-${stage}" data-stage="${stage}" disabled>${label}</button>
      <span id="flight-status-${stage}" role="status">대기</span>
      <button type="button" class="button secondary" data-cancel="${stage}" hidden>작업 취소</button></div>
      <div id="flight-result-${stage}" class="flight-result"></div>`;
  }

  function mount() {
    host().innerHTML = `<h1>GRACE-FO 비행 데이터 사용</h1>
      <section class="card flight-card"><div class="flight-top">
      <div class="field"><label for="flight-name">준비 이름</label>
      <input id="flight-name" autocomplete="off"></div>
      <button type="button" class="button secondary" id="flight-create" disabled>새 준비 만들기</button>
      <div class="field"><label for="flight-history">지난 준비</label>
      <select id="flight-history"><option value="">준비 선택</option></select></div></div>
      <p id="flight-current" class="hint"></p></section><p id="flight-error" role="alert"></p>
      <section class="card flight-card"><h2>① 원자료</h2>
      ${field("archives", "L1B 압축 파일 폴더", "…\\Thesis\\GRACEFO_L1B_RL04\\archives")}
      ${field("sha_list", "기대 SHA-256 목록 파일 (있으면)", "…\\GRACEFO_L1B_RL04\\archives_expected_sha256.txt")}
      ${field("python", "원자료 처리 Python", "…\\GRACEFO_L1B_RL04\\.venv\\Scripts\\python.exe<br>chaosmagpy 0.16 · astropy 8.0.3 · astropy-iers-data 0.2026.12.7.0.34.41 · pyerfa 2.0.1.5 · scipy 1.18.1 · pandas 3.1.2 · numpy 2.5.5")}
      ${action("verify", "확인")}</section>
      <section class="card flight-card"><h2>② 추출</h2>
      <p>확인을 통과한 날짜의 자세·자이로·자력계·궤도 파일을 준비 폴더에 풉니다.</p>
      <details open><summary>고정 읽기 규칙</summary><ul>
      <li>IMU 마이크로초가 1,000,000이면 다음 초의 0으로 처리합니다(next_second).</li>
      <li>자이로 되감김 폭은 1번 11,514.155876°, 3번 11,501.774678°입니다. TRAIN·VAL 되감김 16건에서 이웃 각속도로 추정, 2026-12-09.</li>
      <li>자이로 시각 결함 비트 6·7과 1 °/s를 넘는 튐을 검사합니다.</li>
      <li>자이로 도착 시각은 L1B available을 사용합니다. 늦은 값은 다음 그룹 맨 앞에서 길이 0 보정 회전으로 반영합니다.</li>
      <li>SCA1B는 부호 연속 SLERP와 구간 평균, GNI 위치·속도는 3차 에르미트 보간, 자기장은 정수 초 격자에서 3차 스플라인을 씁니다.</li>
      </ul></details>${action("extract", "추출")}</section>
      <section class="card flight-card"><h2>③ 구간 조사</h2>
      <div class="field-grid">${field("window_seconds", "창 길이 (s)", "5,400 s", 'type="number" min="1" step="1"')}
      ${field("history_seconds", "창 앞 자이로 이력 (s)", "64 s", 'type="number" min="1" step="1"')}</div>
      ${choices("quality", "품질 기준", qualityOptions, "(가)")}
      ${field("max_gyro_gap_s", "IMU 빈틈 상한 (s)", "0.2 s", 'type="number" min="0" step="any"')}
      ${choices("same_time", "두 위성 같은 시각 창", [["true", "예"], ["false", "아니오"]], "예")}
      ${choices("placement", "창 배치", [["earliest", "가장 이른 시각부터 겹치지 않게"]], "가장 이른 시각부터 겹치지 않게")}</section>
      <section class="card flight-card"><h2>④ 분할</h2><div id="flight-dates"></div>
      ${hint("dates", "TRAIN 01-01–08, VALID 01-10–12, TEST 01-14–17, 01-09·01-13 비움")}
      ${choices("test_saturation", "TEST의 토커 포화 후보 창", [["keep", "남김"], ["drop", "뺌"]], "남김")}
      ${action("survey", "구간 조사 실행")}</section>
      <section class="card flight-card"><h2>⑤ 기준값</h2>
      <dl class="flight-references"><div><dt>기준 자세</dt><dd>SCA1B</dd></div><div><dt>궤도</dt><dd>GNI1B</dd></div>
      <div><dt>기준 자기장</dt><dd>CHAOS-7.18 (핵 n ≤ 20, 정적 n ≤ 110, 외부장 RC)</dd></div></dl>
      ${field("field_inputs", "기준 자기장 입력 폴더", "…\\Thesis\\1hour_GRACE_FO\\GRACEFO_1H_3SEED_20261018\\source\\preparation\\field_inputs")}
      ${action("field", "기준 자기장 파일 확인")}</section>
      <section class="card flight-card"><h2>⑥ 센서 계수와 필터 잡음</h2>
      ${action("coeff", "계수 역산 실행")}
      ${field("arw", "자이로 제조사 ARW (°/√h)", "0.0016 °/√h", 'type="number" min="0" step="any"')}
      <output id="flight-gyro" for="flight-arw"></output></section>
      <section class="card flight-card"><h2>⑦ 데이터셋 만들기와 등록</h2>
      ${action("register", "데이터셋 만들고 등록")}</section>
      <section class="card flight-card"><h2>⑧ 같은 구간 합성</h2><div id="flight-replay"></div></section>`;

    host().addEventListener("input", event => {
      const key = event.target.dataset.key;
      if (key && record) {
        edits.add(key);
        clearTimeout(draftTimers.get(key));
        draftTimers.set(key, setTimeout(() => persist(key), 400));
      }
      sync();
    });
    host().addEventListener("change", event => {
      if (event.target === el("history")) {
        const id = event.target.value;
        location.hash = id ? "#workspace/flight/" + encodeURIComponent(id) : "#workspace/flight";
      } else if (event.target.dataset.key && record) {
        persist(event.target.dataset.key);
      }
    });
    host().addEventListener("click", event => {
      const button = event.target.closest("button");
      if (!button || button.disabled) return;
      if (button === el("create")) create();
      else if (button.dataset.stage) submit(button.dataset.stage);
      else if (button.dataset.cancel) submit("cancel");
    });
  }

  const post = (url, body) => api(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});

  function value(key) {
    if (key === "dates") {
      return Object.fromEntries([...el("dates").querySelectorAll("select")].filter(s => s.value).map(s => [s.dataset.date, s.value]));
    }
    if (numbers.has(key)) return Number.isFinite(el(key).valueAsNumber) ? el(key).valueAsNumber : null;
    if (el(key)) return el(key).value.trim() || null;
    const radio = host().querySelector(`[name="flight-${key}"]:checked`);
    return radio ? (key === "same_time" ? radio.value === "true" : radio.value) : null;
  }

  function restore(inputs) {
    for (const field of host().querySelectorAll("[data-key]")) {
      const key = field.dataset.key;
      if (key === "dates") continue;
      if (field.type === "radio") field.checked = field.value === String(inputs[key]);
      else field.value = inputs[key] ?? "";
    }
  }

  function error(message) {
    el("error").textContent = message;
  }

  function active() {
    return stages.some(stage => ["queued", "running"].includes(record?.stages[stage].status));
  }

  function persist(key) {
    clearTimeout(draftTimers.get(key));
    draftTimers.delete(key);
    const id = record.id;
    const revision = ticket;
    const draft = value(key);
    saving = saving.then(async () => {
      try {
        const saved = await post(`${root}/${id}/inputs`, {[key]: draft});
        if (revision !== ticket) return;
        record = saved;
        if (JSON.stringify(value(key)) === JSON.stringify(draft)) edits.delete(key);
        if (!edits.size) error("");
        render();
      } catch (err) {
        if (revision === ticket) error(err.message);
      }
    });
  }

  async function create() {
    const revision = ticket;
    sending = true;
    error("");
    sync();
    try {
      const next = await post(root, {name: el("name").value.trim()});
      if (revision === ticket) location.hash = "#workspace/flight/" + encodeURIComponent(next.id);
    } catch (err) {
      if (revision === ticket) error(err.message);
    } finally {
      if (revision === ticket) { sending = false; sync(); poll(); }
    }
  }

  async function submit(stage) {
    if (!record || sending) return;
    const revision = ticket;
    const id = record.id;
    sending = true;
    clearTimeout(pollTimer);
    error("");
    sync();
    try {
      await saving;
      if (revision !== ticket) return;
      const body = Object.fromEntries((fieldKeys[stage] || []).map(key => [key, value(key)]));
      const next = await post(`${root}/${id}/${stage}`, body);
      if (revision !== ticket) return;
      record = next;
      for (const key of Object.keys(body)) edits.delete(key);
      render();
    } catch (err) {
      if (revision === ticket) error(err.message);
    } finally {
      if (revision === ticket) { sending = false; sync(); poll(); }
    }
  }

  function leave() {
    for (const key of draftTimers.keys()) persist(key);
    ++ticket;
    clearTimeout(pollTimer);
  }

  async function open(id) {
    leave();
    const revision = ticket;
    if (!el("history")) mount();
    record = null;
    edits.clear();
    sending = false;
    splitSignature = null;
    error("");
    el("name").value = "";
    restore({});
    render();
    try {
      await saving;
      const [history, detail] = await Promise.all([api(root), id ? api(`${root}/${encodeURIComponent(id)}`) : null]);
      if (revision !== ticket) return;
      el("history").replaceChildren(new Option("준비 선택", ""), ...history.preparations.map(p => new Option(p.name, p.id)));
      el("history").value = id || "";
      record = detail;
      restore(detail?.inputs || {});
      render();
      poll();
    } catch (err) {
      if (revision === ticket) error(err.message);
    }
  }

  function poll() {
    clearTimeout(pollTimer);
    if (!active()) return;
    const revision = ticket;
    pollTimer = setTimeout(async () => {
      try {
        const next = await api(`${root}/${record.id}`);
        if (revision !== ticket || sending) return;
        record = next;
        error("");
        render();
      } catch (err) {
        if (revision === ticket) error(err.message);
      }
      if (revision === ticket && !sending) poll();
    }, 1000);
  }
  function table(title, headers, rows) {
    return `<div class="flight-table"><table><caption>${esc(title)}</caption><thead><tr>${headers.map(col => `<th scope="col">${esc(col)}</th>`).join("")}</tr></thead>
      <tbody>${rows.map(([label, ...cells]) => `<tr><th scope="row">${esc(label)}</th>${cells.map(cell => `<td>${cell}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
  }

  function verification(result) {
    const rows = result.dates.map(day => [day.date, esc(fmt(day.size)), `<code class="flight-hash">${esc(day.sha256)}</code>`,
      esc(day.match), day.accepted ? "사용" : "제외"]);
    return table("압축 파일 확인 결과", ["날짜", "크기 (바이트)", "SHA-256", "목록 대조", "추출"], rows)
      + `<p>목록 파일 SHA-256 · <code class="flight-hash">${esc(result.sha_list_sha256 || "목록 없음")}</code></p>`
      + table("원자료 처리 Python", ["패키지", "확인한 버전"], Object.entries(result.versions).map(([key, v]) => [key, esc(v ?? "설치되지 않음")]))
      + (result.version_warning ? `<p>${esc(result.version_warning)}</p>` : "");
  }

  const causes = {sca_missing: "별 추적기 자료 없음", sca_imu_only: "IMU만 사용", sca_invalid_id: "별 추적기 식별 오류",
    sca_imu_interpolation: "별 추적기 IMU 보간", sca_fewer_two: "별 추적기 2개 미만", sca_nonzero_flag: "별 추적기 품질 표지",
    gyro_gap: "자이로 빈틈", gyro_time_flag: "자이로 시각 결함", gyro_spike: "자이로 튐", gyro_unhandled_wrap: "자이로 되감김 보정 불가",
    mag_no_new: "자력계 새 값 없음", mag_multiple_new: "자력계 새 값 중복", mag_bad_flag: "자력계 품질 표지",
    gni_missing: "GPS 궤도 빈틈", torq_sat: "토커 포화 후보", gyro_bad: "자이로 원인 합계", mag_bad: "자력계 원인 합계"};
  const splitLabel = split => split === "VAL" ? "VALID" : split;

  function survey(result) {
    const rows = result.rows.map(row => {
      const counts = row.split === "TEST" ? ["—", "—"] : [fmt(row.used_seconds), fmt(row.unused_true_seconds)];
      return [`${splitLabel(row.split)} · ${row.satellite}`, fmt(row.candidate_count), fmt(row.same_time_count),
        fmt(row.window_count), ...counts];
    });
    const losses = [];
    for (const row of result.rows.filter(r => r.split !== "TEST")) {
      for (const group of [row.causes, row.groups]) {
        for (const [cause, count] of Object.entries(group || {})) {
          losses.push([`${splitLabel(row.split)} · ${row.satellite}`, esc(causes[cause] || cause), fmt(count.failed_seconds), fmt(count.only_cause_seconds)]);
        }
      }
    }
    const warnings = (result.warnings || []).map(w => w.kind === "wrap_width_mismatch"
      ? `자이로 ${w.gyro}번의 되감김 폭이 다릅니다. 설정 ${w.configured_deg}°, 조사 평균 ${w.measured_mean_deg}°`
      : (typeof w === "string" ? w : w.kind));
    return table("분할·위성별 구간 조사", ["분할 · 위성", "후보 창 수", "같은 시각 후보 창 수", "선택한 창 수", "위성별 조사에서 쓰인 초", "위성별 조사에서 쓰이지 않은 좋은 초"], rows)
      + `<details><summary>원인별 버려진 초</summary>${table("원인이 겹치는 초는 각 원인에 포함됩니다.", ["분할 · 위성", "원인", "버려진 초", "이 원인만인 초"], losses)}</details>`
      + (warnings.length ? `<h3>조사 경고</h3><ul>${warnings.map(w => `<li>${esc(w)}</li>`).join("")}</ul>` : "");
  }

  function coefficients(result) {
    function numberCell(value) {
      if (value == null) return "—";
      const rows = Array.isArray(value?.[0]) ? value : [value];
      return rows.map(row => `<span class="flight-numeric">${esc(Array.isArray(row) ? row.join("  ·  ") : row)}</span>`).join("");
    }
    return Object.entries(result.table).map(([sat, fit]) => {
      const profile = fit.profile;
      const items = [
        ["자력계 오프셋 (nT)", fit.offset_nT, profile.offset_nT],
        ["자력계 행렬 (3×3)", fit.matrix, profile.matrix],
        ["토커 계수 (3×6, nT/mA)", fit.torquer_nT_per_mA, profile.torquer_nT_per_mA],
        ["자이로 ARW (°/√h) · 8 Hz 표본 표준편차로 추정", fit.gyro_arw, profile.gyro_arw],
        ["자력계 σ (µT) · TRAIN 보정 후 잔차 세 축 RMS", fit.mag_sigma_uT, null],
        ["프로파일 자력계 잡음 (µT)", null, profile.mag_noise_uT],
      ];
      return table(sat + " 센서 계수와 필터 잡음", ["항목", "TRAIN 역산", "기존 합성 프로파일"],
        items.map(([name, value, reference]) => [name, numberCell(value), numberCell(reference)]));
    }).join("");
  }

  function dateFields(dates) {
    const signature = JSON.stringify(dates);
    if (signature === splitSignature) return;
    splitSignature = signature;
    if (!dates.length) {
      el("dates").textContent = "원자료 확인을 마치면 통과한 날짜가 표시됩니다.";
      return;
    }
    el("dates").innerHTML = table("날짜마다 하나의 분할을 선택하세요.", ["날짜", "분할"], dates.map(day => [day,
      `<select aria-label="${esc(day)} 분할" data-date="${esc(day)}" data-key="dates">
      <option value="">분할 선택</option><option>TRAIN</option><option>VALID</option><option>TEST</option><option value="omit">비움</option></select>`]));
    for (const select of el("dates").querySelectorAll("select")) select.value = record?.inputs.dates?.[select.dataset.date] || "";
  }

  function render() {
    const done = key => record?.stages[key]?.status === "completed" ? record.stages[key].result : null;
    const verified = done("verify");
    dateFields((verified?.dates || []).filter(d => d.accepted).map(d => d.date));
    el("current").textContent = record ? `현재 준비 · ${record.name}` : "준비 이름을 적어 새로 만들거나 지난 준비를 선택하세요.";
    const renderers = {
      verify: verification,
      extract: r => Array.isArray(r.dates) ? `<p>${esc(r.dates.length)}개 날짜 추출 완료</p>` : "",
      survey, field: r => table("기준 자기장 입력 파일", ["파일", "SHA-256"],
        Object.entries(r.hashes).map(([name, sha]) => [name, `<code class="flight-hash">${esc(sha)}</code>`])),
      coeff: coefficients,
      register: r => Object.entries(r.jobs).map(([sat, id]) => `<a href="#history/${encodeURIComponent(id)}">${esc(sat)} 실행 기록</a>`).join(" · "),
    };
    for (const stage of stages) {
      const state = record?.stages[stage];
      const failedHashes = stage === "field" && state?.status === "failed" && state.result?.hashes;
      const result = failedHashes ? state.result : done(stage);
      el("result-" + stage).innerHTML = result ? renderers[stage](result) : "";
    }
    const jobs = done("register")?.jobs;
    el("replay").innerHTML = jobs ? Object.entries(jobs).map(([sat, id]) =>
      `<a class="button secondary" href="#collections/replay/${encodeURIComponent(id)}">${esc(sat)} 같은 구간 합성 만들기</a>`).join("")
      : "등록을 마치면 위성별로 합성을 만들 수 있습니다.";
    sync();
  }

  function sync() {
    const busy = sending || active();
    el("create").disabled = !el("name").value.trim() || sending;
    for (const input of host().querySelectorAll("[data-key]")) input.disabled = !record || busy;
    const needsSave = stage => (fieldKeys[stage] || []).some(k => edits.has(k));
    const changed = {
      verify: needsSave("verify"), extract: needsSave("verify"),
      survey: needsSave("verify") || needsSave("survey"),
    };
    changed.field = changed.survey || needsSave("field");
    changed.coeff = changed.survey || changed.field;
    changed.register = changed.coeff || needsSave("register");
    const done = stage => record?.stages[stage]?.status === "completed" && !changed[stage];
    const splits = [...el("dates").querySelectorAll("select")];
    const surveyReady = fieldKeys.survey.every(k => {
      if (numbers.has(k)) return el(k).validity.valid && value(k) > 0;
      if (k === "dates") return splits.length > 0 && splits.every(s => s.value);
      return value(k) !== null;
    });
    const allowed = {
      verify: value("archives") && value("python"),
      extract: done("verify") && splits.length,
      survey: done("extract") && surveyReady,
      field: value("field_inputs"),
      coeff: done("survey") && done("field") && value("same_time") === true,
      register: done("coeff") && value("arw") > 0,
    };
    for (const stage of stages) {
      const state = record?.stages[stage];
      const status = changed[stage] && ["completed", "failed"].includes(state?.status) ? "stale" : (state?.status || "pending");
      el(stage).disabled = !record || busy || !allowed[stage];
      const button = el(stage);
      button.dataset.label ||= button.textContent;
      button.textContent = ["failed", "interrupted", "cancelled"].includes(status)
        ? button.dataset.label + " 다시 시도" : button.dataset.label;
      host().querySelector(`[data-cancel="${stage}"]`).hidden = !["queued", "running"].includes(status);
      let label = statusNames[status] || status;
      if (status === "running") label += ` ${state.progress ?? 0}%`;
      if (state?.message && !["pending", "completed", "stale"].includes(status)) label += " · " + state.message;
      if (stage === "coeff" && value("same_time") === false) label += " · 계수 역산에는 같은 시각의 두 위성 TRAIN 창이 필요합니다.";
      el("status-" + stage).textContent = label;
      const failedHashes = stage === "field" && status === "failed" && state.result?.hashes;
      el("result-" + stage).hidden = status !== "completed" && !failedHashes;
    }
    el("replay").hidden = changed.register;
    const arw = value("arw");
    const deg = arw / 60 * Math.sqrt(8);
    el("gyro").textContent = arw > 0 ? `제조사 ARW 입력 · 8 Hz 표본당 σ ${deg} °/s · ${deg * (Math.PI / 180)} rad/s` : "";
  }

  return {open, leave};
})();
