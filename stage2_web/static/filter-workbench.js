"use strict";

window.FilterWorkbench = (() => {
  let mounted = false;
  let request = 0;
  let requestedDataset = "";
  let datasets = [];
  let collection = null;
  const comparisons = new Map();
  let stopBatch = false;
  let busy = false;
  let detail = null;
  let legacyNoise = null;
  let selectedNoiseDataset = null;
  let settings = null;
  let charts = {};
  let chartTimes = null;
  let windowOverlays = null;
  let internals, chartLayout, lastWindowRun;
  let rawInitial = "direct";
  let stage9Initial = "raw60";
  let stage9Runs = [];
  let completedRunId = "";
  let defaultsInitialized = false;
  let settingsTimer;
  let defaultAttitude;
  let attitudeEdited = false;
  let splitModels = [];
  const el = (name) => document.getElementById("fw-" + name);
  const components = ["w", "x", "y", "z"];
  const starts = window.Stage9Training;
  const modes = { direct: "직접 시작 (0초)", raw60: "첫 60초로 초기화 (raw60)", calibrated60: "보정값 60초 초기화", trusted60: "믿을 초 60개 시작", ...starts.recordedLabels };
  const calibrationRequired = "보정값 60초 초기화에는 자이로 또는 자력계 보정 NN이 필요합니다.";
  const stage9Run = () => stage9Runs.find((run) => run.id === el("stage9-run").value);
  const isSplit = () => stage9Run() ? stage9Run().kind === "split" : el("baseline").value === "split_kalmannet";
  const baselineText = () => stage9Run() ? (isSplit() ? "Split-KalmanNet" : "MEKF") : selectedText("baseline");
  const inputProfile = (key) => el(key + "-profile").value;
  const usesFiLM = () => el("film").value === "on";
  const sensors = [
    { key: "gyro", label: "자이로", unit: "rad/s", sigma: "gyro_sigma_rad_s" },
    { key: "mag", label: "자력계", unit: "µT", sigma: "mag_sigma_uT" },
  ];
  const tabs = [
    { key: "data", label: "데이터·환경", icon: "orbit" },
    { key: "sensors", label: "센서 입력·보정", icon: "signal" },
    { key: "filter", label: "필터", icon: "sliders" },
    { key: "training", label: "모델 학습", icon: "layers" },
  ];
  const number = (value) => {
    if (!Number.isFinite(value)) return "—";
    if (value === 0) return "0";
    if (Math.abs(value) < 0.001) return value.toExponential(3);
    return value.toLocaleString("ko-KR", { maximumSignificantDigits: 5 });
  };
  const vector = (values) => "[" + values.map(number).join(", ") + "]";

  function mount() {
    const host = get("filter-workbench");
    host.innerHTML = `
      <div class="history-header">
        <div><h1 id="filter-title">필터 분석</h1>
          <p class="fw-lede">센서 데이터로 자세를 추정하고, 같은 시각의 시뮬레이션 참값과 비교합니다.</p></div>
        <button type="button" class="button secondary" id="fw-refresh">${ico("reset")}목록 새로고침</button>
      </div>
      <nav class="generation-modes" aria-label="필터 분석 방식">
        <a href="#filter" aria-current="page">단일 필터</a>
        <a id="fw-groups-link" href="#filters">여러 필터</a>
        <a id="fw-experiments-link" href="#experiments">실험 비교</a>
      </nav>
      <div class="fw-columns" id="fw-columns">
        <section class="card editor fw-editor" aria-label="분석 설정">
          <div class="tabs fw-tabs" id="fw-tabs" role="tablist" aria-label="필터 분석 설정">
            ${tabs.map(({key, label, icon}, i) => `<button type="button" role="tab" data-fw-tab="${key}"
              id="fw-tab-${key}" aria-controls="fw-panel-${key}" aria-selected="${i === 0}" tabindex="${i === 0 ? 0 : -1}">
              ${ico(icon)}${label}</button>`).join("")}
          </div>
          <section class="fw-panel" id="fw-panel-data" role="tabpanel" aria-labelledby="fw-tab-data">
            <div class="field-grid">
              <label class="field wide"><span>데이터셋 묶음</span><select id="fw-collection"></select></label>
              <label class="field wide" id="fw-split-field" hidden><span>평가할 분할</span><select id="fw-split"></select></label>
              <label class="field wide" id="fw-scenario-field"><span>생성 환경</span><select id="fw-scenario"></select></label>
              <label class="field wide"><span>데이터셋</span><select id="fw-dataset"></select></label>
              <label class="field wide"><span>시간창</span><select id="fw-window"></select></label>
            </div>
            <dl class="fw-settings-list fw-environment" id="fw-environment"></dl><div id="fw-gracefo"></div>
            <p class="hint fw-source-hint">궤도나 자기장 모델을 바꾸려면 <a href="#workspace/orbit">데이터 생성 → 궤도·환경</a>에서 설정하고 센서 데이터셋을 새로 생성하세요.</p>
          </section>
          <section class="fw-panel" id="fw-panel-sensors" role="tabpanel" aria-labelledby="fw-tab-sensors" hidden>
            <p class="hint" id="fw-stage9-sensors" hidden></p>
            ${sensors.map(({key, label}) => `<fieldset class="fw-model-group"><legend>${label}</legend>
              <div class="field-grid">
                <label class="field wide"><span>평가 입력 프로파일</span><select id="fw-${key}-profile"></select></label>
                <label class="field" id="fw-${key}-model-field"><span>보정 모델 · ${key === "gyro" ? "CNN" : "아핀 + MLP"}</span><select id="fw-${key}-model"></select></label>
                <label class="field" id="fw-${key}-weights-field"><span>학습 가중치</span><select id="fw-${key}-weights"></select></label>
              </div>
            </fieldset>`).join("")}
            <p class="hint" id="fw-manual-sensor-note">보정 모델에는 선택한 센서 프로파일의 학습 가중치를 사용합니다.</p>
          </section>
          <section class="fw-panel" id="fw-panel-filter" role="tabpanel" aria-labelledby="fw-tab-filter" hidden>
            <div class="field-grid">
              <label class="field wide"><span>필터 구성</span><select id="fw-stage9-run" aria-describedby="fw-stage9-description">
                <option value="">직접 구성</option></select></label>
              <p class="hint wide" id="fw-stage9-description" hidden></p>
              <details class="wide" id="fw-stage9-warnings" hidden>
                <summary>불러오지 못한 학습 모델</summary><ul id="fw-stage9-errors"></ul>
              </details>
              <label class="field" id="fw-baseline-field"><span>기준 필터 (Baseline)</span><select id="fw-baseline"></select></label>
              <label class="field"><span>초기화</span><select id="fw-initial" aria-describedby="fw-initial-note fw-start-warning">
                ${Object.entries(modes).map(([id, label]) => opt(id, label, "direct")).join("")}
              </select></label>
            </div>
            <p class="alert" id="fw-start-warning" role="status" hidden></p>
            <fieldset class="fw-model-group fw-filter-group" id="fw-attitude">
              <legend>0초의 초기 자세</legend>
              <div class="fw-attitude-inputs">${components.map((key) => `<label class="field"><span>${key}</span>
                <input type="number" step="any" required id="fw-q-${key}" aria-describedby="fw-initial-note"></label>`).join("")}</div>
              <button type="button" class="button secondary fw-reset-attitude" id="fw-q-reset">기본 자세 복원</button>
            </fieldset>
            <div id="fw-recorded-state">${starts.initialStateFields()}</div>
            <p class="hint" id="fw-initial-note"></p>
            <fieldset class="fw-model-group fw-filter-group" id="fw-feature-transfer" hidden><legend>보정 특징 전달</legend>
              <div class="field-grid">
                <label class="field wide"><span>전달 방식</span><select id="fw-film" aria-describedby="fw-feature-note"></select></label>
              </div>
              <p class="hint" id="fw-feature-note" aria-live="polite"></p>
            </fieldset>
            <fieldset class="fw-model-group fw-filter-group" id="fw-gain" hidden><legend>Split 이득망</legend>
              <div class="field-grid">
                <label class="field wide"><span>이득망 초기화</span><select id="fw-gain-mode"></select></label>
              </div>
              <div class="field-grid" id="fw-gain-checkpoint">
                <label class="field wide"><span>이득망 체크포인트</span><select id="fw-gain-model"></select></label>
                <label class="field"><span>학습 프로파일</span><input type="text" id="fw-gain-profile" list="fw-gain-profiles" autocomplete="off"></label>
                <datalist id="fw-gain-profiles"></datalist>
                <label class="field"><span>학습 창 길이</span><select id="fw-gain-weights"></select></label>
              </div>
              <div class="field-grid" id="fw-gain-manual" hidden>
                <label class="field"><span>자기장 척도 (µT)</span><input type="number" id="fw-mag-scale" step="any" min="0" required aria-describedby="fw-mag-scale-note"></label>
                <label class="field"><span>초기 이득 계수 α</span><input type="number" id="fw-gain-scale" step="any" required></label>
                <p class="hint wide" id="fw-mag-scale-note">자기장 척도에는 학습 데이터의 기준 자기장 크기 중앙값을 입력합니다.</p>
              </div>
              <p class="hint" id="fw-gain-note"></p>
            </fieldset>
            <fieldset class="fw-model-group fw-filter-group" id="fw-noise" aria-describedby="fw-noise-note"><legend>필터가 가정하는 잡음</legend>
              <div class="field-grid">${sensors.map(({key, label, unit}) => `<label class="field"><span>${label} 표준편차 σ (${unit})</span>
                <input type="number" id="fw-${key}-sigma" min="0" step="any" required></label>`).join("")}</div>
              <div id="fw-noise-reference"></div><p class="hint" id="fw-noise-note">기본값은 모든 데이터셋에 공통인 비교용 가정입니다. 센서 프로파일을 바꿔도 이 값은 유지됩니다.</p>
            </fieldset>
          </section>
          <section class="fw-panel" id="fw-panel-training" role="tabpanel" aria-labelledby="fw-tab-training" hidden>
            <div id="fw-training"></div>
            <button type="button" class="button secondary" id="fw-apply-trained" hidden>완료한 가중치로 필터 설정</button>
          </section>
        </section>
        <section class="card fw-card" id="fw-run-card" aria-labelledby="fw-settings-title">
          <h2 class="block-title" id="fw-settings-title">${ico("sliders")}실행 설정</h2>
          <div id="fw-settings"></div>
          <button type="button" class="run" id="fw-run" disabled>${ico("play")}필터 실행</button>
          <button type="button" class="button secondary" id="fw-batch" hidden>분할 전체 평가</button>
          <button type="button" class="button secondary" id="fw-stop" hidden>현재 창 완료 후 중단</button>
          <p id="fw-status" role="status" class="history-notice"></p>
        </section>
      </div>
      <section id="fw-comparisons" class="card fw-card" aria-labelledby="fw-comparisons-title" hidden>
        <h2 id="fw-comparisons-title">분할 평가 비교</h2>
        <p class="hint" id="fw-comparison-scope"></p>
        <div class="fw-comparison-table"><table><thead><tr><th scope="col">필터 설정</th>
          <th scope="col">시간창</th><th scope="col">추적 표본</th><th scope="col">자세 오차 RMS (°)</th>
          <th scope="col">최대 오차 (°)</th></tr></thead><tbody id="fw-comparison-rows"></tbody></table></div>
      </section>
      <section id="fw-results" class="card fw-card" aria-labelledby="fw-results-title" hidden>
        <h2 id="fw-results-title">분석 결과</h2>
        <p class="hint" id="fw-selection"></p>
        <details class="run-settings"><summary>실행에 사용한 설정</summary>
          <dl class="fw-settings-list" id="fw-applied-settings"></dl></details>
        <dl class="fw-metrics" id="fw-metrics"></dl>
        <p class="hint" id="fw-stat-period"></p>
        <section class="fw-calibration" id="fw-calibration" aria-labelledby="fw-calibration-title" hidden>
          <h3 id="fw-calibration-title">센서 보정 전후 오차</h3>
          <p class="hint" id="fw-rms-period"></p>
          <table aria-labelledby="fw-calibration-title">
            <thead><tr><th scope="col">센서 · 단위</th><th scope="col">보정 전 RMS</th><th scope="col">보정 후 RMS</th></tr></thead>
            <tbody id="fw-sensor-errors"></tbody>
          </table>
        </section>
        <div class="chart-box">
          <div class="fw-chart-tools">
            <label class="field"><span>시계열</span><select id="fw-chart"></select></label>
            <label class="field" id="fw-component-field" hidden><span>쿼터니언 성분</span>
              <select id="fw-component">${["w", "x", "y", "z"].map((k, i) => opt(i, k, 0)).join("")}</select></label>
            <label class="field" id="fw-angle-field" hidden><span>자세 성분</span>
              <select id="fw-angle">${["Roll", "Pitch", "Yaw"].map((k, i) => opt(i, k, 0)).join("")}</select></label>
            <label class="field" id="fw-axis-field" hidden><span>센서 축</span>
              <select id="fw-axis">${["X", "Y", "Z"].map((k, i) => opt(i, k, 0)).join("")}</select></label>
            <label id="fw-truth-field" hidden><input type="checkbox" id="fw-truth" checked> 참값 겹쳐 보기</label>
          </div>
          <p class="hint" id="fw-chart-note"></p>
          <canvas id="fw-canvas" role="img" aria-label="필터 시계열"></canvas>
          <div class="fw-slider"><label for="fw-sample">표본 시각</label>
            <input id="fw-sample" type="range" min="0" value="0" step="1">
            <output id="fw-time" for="fw-sample"></output></div>
          <dl class="trace-legend" id="fw-values"></dl>
          <div id="fw-internals"></div>
        </div>
        <details class="run-settings"><summary>최종 필터 상태</summary>
          <dl class="fw-settings-list" id="fw-final"></dl></details>
      </section>`;
    el("refresh").addEventListener("click", () => open());
    window.Stage9Training.mount(el("training"), {
      getSource: () => ({ dataset: el("dataset").value, collection_id: el("collection").value || null }),
      onComplete: async (id) => {
        const { options } = await api("/api/filter/datasets");
        setStage9Runs(options);
        completedRunId = id;
        el("apply-trained").hidden = !stage9Runs.some((run) => run.id === id);
        controls();
      },
    });
    el("apply-trained").addEventListener("click", () => {
      el("stage9-run").value = completedRunId;
      selectTab("filter");
      changeStage9Run();
      el("stage9-run").focus();
    });
    el("stage9-run").addEventListener("change", changeStage9Run);
    el("tabs").addEventListener("click", (event) => {
      const button = event.target.closest("[data-fw-tab]");
      if (button) selectTab(button.dataset.fwTab);
    });
    el("tabs").addEventListener("keydown", (event) => {
      const i = tabs.findIndex(({ key }) => el("tab-" + key) === event.target);
      const next = { Home: 0, End: tabs.length - 1, ArrowRight: (i + 1) % tabs.length,
        ArrowLeft: (i + tabs.length - 1) % tabs.length }[event.key];
      if (i < 0 || next === undefined) return;
      event.preventDefault();
      selectTab(tabs[next].key);
      el("tab-" + tabs[next].key).focus();
    });
    el("scenario").addEventListener("change", () => filterDatasets(el("dataset").value));
    el("collection").addEventListener("change", () => {
      const id = el("collection").value;
      window.history.replaceState(null, "", id ? "#filter/collection/" + encodeURIComponent(id) : "#filter");
      loadCollection(id);
    });
    el("split").addEventListener("change", () => { resetDataset(); renderComparisons(); filterDatasets(); });
    el("dataset").addEventListener("change", loadDataset);
    for (const { key } of sensors) {
      el(key + "-profile").addEventListener("change", loadSettings);
      el(key + "-model").addEventListener("change", loadSettings);
      el(key + "-weights").addEventListener("change", loadSettings);
      el(key + "-sigma").addEventListener("input", editSettings);
    }
    for (const key of components) el("q-" + key).addEventListener("input", () => {
      attitudeEdited = true;
      editSettings();
    });
    el("q-reset").addEventListener("click", () => {
      attitudeEdited = false;
      components.forEach((key, i) => { el("q-" + key).value = defaultAttitude[i]; });
      loadSettings();
    });
    el("film").addEventListener("change", () => {
      setGainModels();
      loadSettings();
    });
    for (const name of ["gain-mode", "gain-model", "gain-weights"]) el(name).addEventListener("change", loadSettings);
    for (const name of ["gain-profile", "mag-scale", "gain-scale"]) el(name).addEventListener("input", editSettings);
    el("initial").addEventListener("change", () => {
      if (el("stage9-run").value) stage9Initial = el("initial").value;
      else rawInitial = el("initial").value;
      loadSettings();
    });
    el("baseline").addEventListener("change", loadSettings);
    el("recorded-state").addEventListener("input", editSettings);
    el("window").addEventListener("change", loadSettings);
    el("run").addEventListener("click", runFilter);
    el("batch").addEventListener("click", runBatch);
    el("stop").addEventListener("click", () => { stopBatch = true; el("stop").disabled = true; });
    el("chart").addEventListener("change", selectChart);
    el("component").addEventListener("change", () => { setQuaternionComponent(); drawChart(); });
    el("angle").addEventListener("change", selectChart);
    el("axis").addEventListener("change", () => { setSensorAxis(); drawChart(); });
    el("truth").addEventListener("change", drawChart);
    el("sample").addEventListener("input", drawChart);
    el("canvas").addEventListener("click", event => {
      if (!chartLayout) return;
      const {left,right,minT,maxT} = chartLayout;
      const offset = event.clientX - el("canvas").getBoundingClientRect().left - el("canvas").clientLeft;
      selectSample(minT + Math.min(1, Math.max(0,(offset-left)/(right-left))) * (maxT-minT));
    });
    new ResizeObserver(drawChart).observe(el("canvas"));
    window.addEventListener("themechange", drawChart);
    paintIcons(host);
    mounted = true;
  }

  function selectTab(active) {
    el("run-card").hidden = active === "training";
    el("columns").classList.toggle("fw-training-view", active === "training");
    for (const { key } of tabs) {
      const selected = key === active;
      el("tab-" + key).setAttribute("aria-selected", String(selected));
      el("tab-" + key).tabIndex = selected ? 0 : -1;
      el("panel-" + key).hidden = !selected;
    }
  }

  function status(message, error = false) {
    el("status").textContent = message;
    el("status").classList.toggle("error", error);
  }

  function controls() {
    const run = stage9Run();
    const preset = Boolean(el("stage9-run").value);
    el("collection").disabled = Boolean(busy);
    el("split").disabled = Boolean(busy) || !collection;
    el("scenario").disabled = busy || !datasets.length;
    el("dataset").disabled = busy || !el("dataset").options.length;
    el("window").disabled = busy || !detail?.windows.length;
    const filterDisabled = busy || !detail || Boolean(detail.mekf_input_reason);
    const inputDisabled = !detail || Boolean(detail.mekf_input_reason) || (busy && busy !== "settings");
    const split = isSplit();
    const direct = el("initial").value === "direct";
    const checkpoint = el("gain-mode").value === "checkpoint";
    el("stage9-run").disabled = Boolean(busy);
    el("apply-trained").disabled = Boolean(busy);
    el("baseline-field").hidden = preset;
    el("baseline").disabled = filterDisabled || preset;
    el("initial").disabled = filterDisabled;
    el("manual-sensor-note").hidden = preset;
    el("stage9-sensors").hidden = el("stage9-description").hidden = !preset;
    const trainingStart = run?.options?.start ?? "raw60";
    const initial = el("initial").value;
    for (const mode of Object.keys(starts.recordedLabels)) {
      el("initial").querySelector(`[value="${mode}"]`).disabled = !detail?.recorded_starts?.includes(mode);
    }
    const stateFields = el("recorded-state").firstElementChild;
    starts.updateInitialFields(stateFields, [initial], detail, split);
    if (inputDisabled) stateFields.disabled = true;
    const startWarning = el("start-warning");
    startWarning.textContent = window.Stage9Training.startWarning(run, initial);
    startWarning.hidden = !startWarning.textContent;
    if (preset) {
      const summary = run ? ["학습 프로파일 " + run.profile, "학습 초기화 · " + window.Stage9Training.startLabel(trainingStart),
        "체크포인트 " + run.checkpoint_sha256.slice(0, 12)].join(" · ")
        : "선택한 학습 실행을 찾을 수 없습니다. 사용할 필터 구성을 다시 선택하세요.";
      el("stage9-description").textContent = summary;
      el("stage9-sensors").textContent = run ? "학습 프로파일 " + run.profile + " · " +
        (run.sensor_nn ? "아래 평가 입력에 이 실행의 센서 보정을 적용합니다." : "아래 평가 입력의 원시 측정값을 사용합니다.") : summary;
    }
    el("attitude").hidden = !direct;
    el("attitude").disabled = !direct || inputDisabled;
    el("q-reset").disabled = !attitudeEdited || inputDisabled;
    el("gain").hidden = !split || preset;
    el("gain-mode").disabled = filterDisabled || !split;
    el("gain-checkpoint").hidden = !checkpoint;
    for (const name of ["gain-model", "gain-weights"]) el(name).disabled = !split || !checkpoint || filterDisabled;
    el("gain-profile").disabled = !split || !checkpoint || inputDisabled;
    el("gain-profile").placeholder = el("gyro-profile").value || "자이로 입력 프로파일 사용";
    el("gain-manual").hidden = checkpoint;
    el("feature-transfer").hidden = !split || preset;
    el("film").disabled = !split || filterDisabled;
    el("gain-note").textContent = checkpoint
      ? "선택한 전달 방식과 호환되는 체크포인트에서 두 GRU의 초기 기억과 자기장 척도를 불러옵니다."
      : "새 이득망의 두 GRU는 시드 11로 생성한 초기 기억을 사용합니다.";
    if (usesFiLM()) {
      const missing = sensors.filter(({ key }) => el(key + "-model").value === "none");
      el("feature-note").textContent = "자이로와 자력계 보정 모델의 은닉 특징을 Split 이득망에 전달합니다." +
        (checkpoint ? "" : " 학습 전에는 FiLM의 배율이 1이고 이동량이 0입니다.") +
        (missing.length ? ` 센서 입력·보정 탭에서 ${missing.map(({ label }) => label).join("와 ")} 보정 모델을 선택하세요.` : "");
    } else {
      el("feature-note").textContent = "측정값에는 센서 입력·보정 탭에서 고른 보정 설정을 그대로 적용합니다." +
        (checkpoint && el("gain-model").value === "PROPOSED" ? " PROPOSED의 학습된 이득 가중치는 유지하고 FiLM 조절을 건너뜁니다." : "");
    }
    for (const name of ["mag-scale", "gain-scale"]) el(name).disabled = !split || checkpoint || inputDisabled;
    el("noise").hidden = el("noise").disabled = split || preset;
    for (const { key } of sensors) {
      el(key + "-profile").disabled = filterDisabled;
      el(key + "-model-field").hidden = el(key + "-weights-field").hidden = preset;
      el(key + "-model").disabled = filterDisabled || preset;
      el(key + "-weights").disabled = filterDisabled || preset || el(key + "-model").value === "none";
      el(key + "-sigma").disabled = split || inputDisabled;
    }
    el("run").disabled = busy || !settings?.available || el("window").value === "";
    el("batch").hidden = !collection;
    el("batch").disabled = el("run").disabled;
    el("stop").hidden = busy !== "batch";
    el("refresh").disabled = busy;
    const duration = detail?.window_s;
    const initialNotes = {
      direct: "본체→관성 자세를 단위 쿼터니언으로 정규화해 적용합니다. 기본 자세에서는 두 좌표축이 일치합니다.",
      raw60: "처음 60초의 원시 자이로와 자기장으로 자세를 구한 뒤 추적을 시작합니다.",
      calibrated60: "선택한 보정 NN을 처음 60초의 센서 측정값에 적용해 자세를 구한 뒤 추적을 시작합니다.",
      trusted60: "학습한 배율로 믿을 수 있는 자력계 초를 골라 자세를 구합니다. 창마다 시작 시각이 다릅니다.",
      nominal: "창 시작 시각의 공칭 자세를 사용하고 첫 자력계 관측에서 갱신합니다.",
      reference_first: "창 시작 시각의 SCA1B 기준 자세를 사용하고 첫 자력계 관측에서 갱신합니다.",
    };
    el("initial-note").textContent = [!detail || detail.mekf_input_reason ? "" : initialNotes[initial] +
      (hasCalibration(run) ? "" : " " + calibrationRequired) +
      (duration < 60 ? " 이 시간창은 60초 초기화에 필요한 시간보다 짧습니다." : ""), starts.missingStartNote(detail)].filter(Boolean).join(" ");
  }

  function begin(message, phase = true) {
    clearTimeout(settingsTimer);
    busy = phase;
    controls();
    status(message);
    return ++request;
  }

  function finish(message = "", error = false) {
    busy = false;
    controls();
    status(message, error);
  }

  function clearResult() {
    internals?.clear(); internals = null; chartLayout = null;
    charts = {};
    chartTimes = null;
    el("results").hidden = true;
  }

  function resetDataset() {
    detail = settings = null;
    el("window").replaceChildren();
    for (const { key } of sensors) el(key + "-profile").replaceChildren();
    el("environment").replaceChildren();
    el("gracefo").replaceChildren();
    el("noise-reference").replaceChildren();
    el("settings").innerHTML = '<p class="hint">데이터셋을 선택하면 적용할 설정이 표시됩니다.</p>';
    clearResult();
    renderComparisons();
  }

  async function open(jobId, collectionId) {
    if (!mounted) mount();
    if (busy && !collectionId && (!jobId || jobId === requestedDataset)) return;
    const prior = el("dataset").value;
    const versionId = jobId ? "" : collectionId ?? el("collection").value;
    requestedDataset = jobId || prior;
    const ticket = begin("데이터셋 목록을 읽고 있습니다.");
    try {
      const [{ datasets: catalog, options }, { collections }] = await Promise.all([
        api("/api/filter/datasets"), api("/api/collections"),
      ]);
      if (ticket !== request) return;
      datasets = catalog;
      setStage9Runs(options);
      const menu = el("collection");
      menu.replaceChildren(new Option("개별 데이터셋", ""),
        ...collections.map((item) => new Option(collectionLabel(item), item.id)));
      if (versionId && !collections.some((item) => item.id === versionId)) {
        menu.add(new Option("요청한 묶음 버전", versionId));
      }
      menu.value = versionId;
      if (!defaultsInitialized) {
        defaultAttitude = options.initial_q_wxyz;
        components.forEach((key, i) => { el("q-" + key).value = defaultAttitude[i]; });
        el("gain-scale").value = options.initial_gain_scale;
        for (const {key, sigma} of sensors) {
          const saved = Number(sessionStorage.getItem("fw." + sigma));
          el(key + "-sigma").value = Number.isFinite(saved) && saved > 0 ? saved : options.filter_noise_defaults[sigma];
        }
        defaultsInitialized = true;
      }
      for (const { key } of sensors) {
        setOptions(key + "-model", options.models);
        setOptions(key + "-weights", options.weights_sets);
      }
      setOptions("baseline", options.baselines);
      setOptions("gain-mode", options.split_gain_modes);
      setOptions("gain-weights", options.weights_sets);
      setOptions("film", options.film_modes);
      splitModels = options.split_models;
      setGainModels();
      const selectedScenario = el("scenario").value;
      const scenarios = new Map();
      for (const { scenario } of datasets) {
        if (scenario) scenarios.set(scenario.id, scenario.label);
      }
      el("scenario").replaceChildren(new Option("전체 환경", ""));
      for (const [id, label] of scenarios) el("scenario").add(new Option(label, id));
      const job = jobId && datasets.find((d) => d.id === jobId);
      if (selectedScenario && job) el("scenario").value = job.scenario?.id || "";
      else if (scenarios.has(selectedScenario)) el("scenario").value = selectedScenario;
      if (!versionId && !collection && el("split-field").hidden) {
        await filterDatasets(jobId || prior, Boolean(jobId && !job));
      } else await loadCollection(versionId, jobId || prior, Boolean(jobId && !job));
    } catch (error) {
      if (ticket === request) finish(error.message, true);
    }
  }

  function collectionLabel(item) {
    return item.name + " · v" + item.version;
  }

  function splitMembers() {
    return collection?.members.filter((m) => m.split === el("split").value) || [];
  }

  function scopeParams() {
    return collection ? { collection_id: collection.id, split: el("split").value } : {};
  }

  async function loadCollection(id, wanted, missingJob = false) {
    el("groups-link").href = id ? "#filters/collection/" + encodeURIComponent(id) : "#filters";
    const priorSplit = collection?.id === id ? el("split").value : "";
    const ticket = begin("데이터 선택 범위를 읽고 있습니다.");
    collection = null;
    resetDataset();
    el("dataset").replaceChildren();
    el("split").replaceChildren();
    el("split-field").hidden = !id;
    el("scenario-field").hidden = Boolean(id);
    renderComparisons();
    try {
      if (id) {
        const snapshot = await api("/api/collections/" + encodeURIComponent(id));
        if (ticket !== request) return;
        collection = snapshot;
        el("experiments-link").href = "#experiments/collection/" + encodeURIComponent(id);
        const splits = ["TRAIN", "VALID", "TEST"];
        for (const split of splits) {
          const members = snapshot.members.filter((m) => m.split === split);
          const windows = members.reduce((sum, m) => sum + m.windows.length, 0);
          el("split").add(new Option(`${split} · 데이터셋 ${members.length}개 · 창 ${windows}개`, split));
        }
        el("split").value = priorSplit ||
          ["TEST", "VALID", "TRAIN"].find((s) => snapshot.members.some((m) => m.split === s && m.windows.length)) ||
          "TEST";
        renderComparisons();
      }
      if (!id) el("experiments-link").href = "#experiments";
      await filterDatasets(wanted, missingJob);
    } catch (error) {
      if (ticket === request) finish(error.message, true);
    }
  }

  async function filterDatasets(wanted, missingJob = false) {
    const scenario = el("scenario").value;
    const matches = collection ? splitMembers() : datasets.filter((d) => !scenario || d.scenario?.id === scenario);
    const menu = el("dataset");
    menu.replaceChildren();
    if (collection) {
      for (const m of matches) menu.add(new Option(m.label, m.id));
    } else {
      for (const [source, label] of [["workbench", "실행 기록의 센서 데이터"], ["project", "프로젝트 센서 데이터"], ["sample", "예제 데이터"]]) {
        const group = document.createElement("optgroup");
        group.label = label;
        matches.filter((d) => d.source === source).forEach((d) => group.append(new Option(d.label, d.id)));
        if (group.children.length) menu.append(group);
      }
    }
    if (missingJob) {
      if (matches.length) menu.insertBefore(new Option("데이터셋을 선택하세요", ""), menu.firstChild);
      menu.value = "";
    } else if (matches.some((d) => d.id === wanted)) menu.value = wanted;
    if (!collection) el("groups-link").href = menu.value ? "#filters/dataset/" + encodeURIComponent(menu.value) : "#filters";
    if (!menu.value) {
      resetDataset();
      finish(collection ? "이 분할에 배정된 데이터셋이 없습니다." : missingJob ? "이 실행에서 사용할 수 있는 센서 데이터셋을 찾을 수 없습니다."
        : "데이터 생성에서 센서 측정값을 포함해 실행하세요.");
    } else if (menu.value === detail?.id && settings) {
      await loadSettings();
    } else await loadDataset();
  }

  function setOptions(name, choices) {
    const select = el(name);
    const previous = select.value;
    select.replaceChildren(...choices.map(({id, label, available}) => {
      const option = new Option(label, id);
      option.disabled = !available;
      return option;
    }));
    if (choices.some((item) => item.available && item.id === previous)) select.value = previous;
  }

  function trainingMode(run) {
    if (run.kind === "sensor") return "센서 사전학습";
    if (run.joint) return "센서·이득 연계 학습";
    return run.sensor_nn ? "센서 고정 · 이득 학습" : "원시 센서 · 이득 학습";
  }

  function setStage9Runs(options) {
    stage9Runs = options.stage9_runs || [];
    const warnings = options.stage9_runs ? (options.stage9_warnings || [])
      : ["현재 서버에 모델 학습 기능이 로드되지 않았습니다. 실행 중인 작업이 끝난 후 서버를 다시 시작하세요."];
    el("stage9-warnings").hidden = !warnings.length;
    el("stage9-errors").replaceChildren(...warnings.map((message) => {
      const item = document.createElement("li");
      item.textContent = message;
      return item;
    }));
    const select = el("stage9-run");
    const previous = select.value;
    const group = document.createElement("optgroup");
    group.label = "학습된 모델";
    for (const run of stage9Runs) {
      const option = new Option(window.Stage9Training.methodLabel(run), run.id);
      option.title = "학습 프로파일 " + run.profile + " · " + run.checkpoint_sha256.slice(0, 12);
      group.append(option);
    }
    select.replaceChildren(new Option("직접 구성", ""));
    if (group.children.length) select.append(group);
    if (previous && !stage9Runs.some((run) => run.id === previous)) {
      select.add(new Option("사용할 수 없는 모델", previous));
    }
    select.value = previous;
  }

  function changeStage9Run() {
    stage9Initial = stage9Run()?.options?.start ?? "raw60";
    el("initial").value = stage9Run() ? stage9Initial : rawInitial;
    if (detail?.windows.length) loadSettings();
    else controls();
  }

  function hasCalibration(run) {
    return run ? run.sensor_nn : sensors.some(({key}) => {
      const model = el(key + "-model").value;
      return model && model !== "none";
    });
  }

  function setGainModels() {
    const choices = usesFiLM() ? splitModels.filter((model) => model.film) : splitModels;
    setOptions("gain-model", choices);
  }

  async function loadDataset() {
    resetDataset();
    const id = el("dataset").value;
    if (!collection) el("groups-link").href = id ? "#filters/dataset/" + encodeURIComponent(id) : "#filters";
    requestedDataset = id;
    if (!id) { finish(); return; }
    const ticket = begin("시간창과 센서 프로파일을 읽고 있습니다.");
    try {
      const scopeQuery = collection ? "?" + new URLSearchParams(scopeParams()) : "";
      const data = await api("/api/filter/datasets/" + encodeURIComponent(id) + scopeQuery);
      if (ticket !== request) return;
      detail = data;
      el("gracefo").innerHTML = GracefoData.markup(data.gracefo);
      el("noise-reference").innerHTML = data.gracefo ? GracefoData.noiseHint(data.gracefo.satellite) +
        "<p>실행별 σ를 비워 두면 묶음에 기록한 필터 잡음을 사용합니다.</p>" : "";
      el("noise-note").hidden = Boolean(data.gracefo);
      if (data.gracefo && selectedNoiseDataset !== id) {
        if (!legacyNoise) legacyNoise = sensors.map(({key}) => el(key + "-sigma").value);
        for (const {key} of sensors) el(key + "-sigma").value = "";
      } else if (!data.gracefo && legacyNoise) {
        sensors.forEach(({key}, i) => { el(key + "-sigma").value = legacyNoise[i]; });
        legacyNoise = null;
      }
      selectedNoiseDataset = id;
      for (const {key} of sensors) el(key + "-sigma").required = !data.gracefo;
      const windows = document.createDocumentFragment();
      for (const w of data.windows) windows.append(new Option(w.label, w.id));
      el("window").replaceChildren(windows);
      for (const { key } of sensors) {
        const names = data.sensor_profiles ? data.sensor_profiles[key] || [] : data.profiles;
        el(key + "-profile").replaceChildren(...names.map((p) => new Option(p, p)));
        el(key + "-weights").value = data.window_s === 3600 ? "3600s" : "600s";
      }
      el("gain-profiles").replaceChildren(...data.profiles.map((p) => new Option(p, p)));
      el("gain-weights").value = data.window_s === 3600 ? "3600s" : "600s";
      const env = data.environment;
      const orbit = env.orbit_source === "external_states" ? "외부 궤적" : labels[env.orbit_source];
      const environment = [["시나리오 기간", number(data.duration_s) + " s"], ["창 길이", number(data.window_s) + " s"],
        ["시나리오 시작 (UTC)", env.epoch_utc], ["위성", env.spacecraft], ["궤도 자료", orbit || env.orbit_source],
        ["지구 자기장 모델", labels[env.magnetic_model] || env.magnetic_model], ["참조 자기장", env.field_reference]];
      el("environment").innerHTML = rows(environment.filter(([, value]) => value != null));
      if (!data.windows.length) {
        el("settings").replaceChildren();
        finish("이 데이터셋에 저장된 시간창이 없습니다.");
        return;
      }
      await loadSettings();
    } catch (error) {
      if (ticket === request) finish(error.message, true);
    }
  }

  function rows(pairs) {
    return pairs.map(([label, value]) =>
      `<div><dt>${esc(label)}</dt><dd>${esc(value)}</dd></div>`).join("");
  }

  function filterSelection() {
    const selection = { ...scopeParams(), dataset: detail.id, window: Number(el("window").value), initial: el("initial").value,
      gyro_profile: inputProfile("gyro"), mag_profile: inputProfile("mag") };
    if (attitudeEdited && selection.initial === "direct") {
      selection.q0 = components.map((key) => el("q-" + key).valueAsNumber);
    }
    if (starts.recordedStart(selection.initial)) selection.initial_state = starts.initialStateValues(el("recorded-state").firstElementChild);
    const run = stage9Run();
    if (run) {
      return { ...selection, stage9_run: run.id, stage9_sha256: run.checkpoint_sha256 };
    }
    selection.baseline = el("baseline").value;
    if (isSplit()) {
      selection.split_gain = el("gain-mode").value;
      selection.film = usesFiLM();
      if (selection.split_gain === "checkpoint") {
        selection.split_model = el("gain-model").value;
        selection.split_weights_set = el("gain-weights").value;
        const profile = el("gain-profile").value.trim();
        if (profile) selection.split_profile = profile;
      } else {
        selection.mag_scale_uT = el("mag-scale").valueAsNumber;
        selection.initial_gain_scale = el("gain-scale").valueAsNumber;
      }
    }
    for (const { key, sigma } of sensors) {
      selection[key + "_model"] = el(key + "-model").value;
      selection[key + "_weights_set"] = el(key + "-weights").value;
      if (!isSplit() && (!detail.gracefo || el(key + "-sigma").value !== "")) selection[sigma] = el(key + "-sigma").valueAsNumber;
    }
    return selection;
  }

  function selectedText(name) {
    return el(name).selectedOptions[0].text;
  }

  function selectionRows(applied = settings) {
    const scenario = datasets.find((d) => d.id === detail.id)?.scenario;
    const pairs = [["생성 환경", scenario?.label || detail.environment.epoch_utc || "기록 없음"],
      ["데이터", selectedText("dataset")], ["시간창", selectedText("window")]];
    if (collection) {
      pairs.unshift(["데이터셋 묶음", collectionLabel(collection)], ["시나리오 단위 분할", el("split").value]);
      const window = detail.windows.find((w) => String(w.id) === el("window").value);
      if (window?.source_split) pairs.push(["원본 창의 분할", window.source_split]);
    }
    return pairs.concat(modelRows(applied));
  }

  function modelRows(s = settings) {
    const pairs = [];
    const run = s.stage9_run;
    if (run) {
      const gyro = run.options?.gyro_nn || "legacy";
      const correction = gyro === "legacy" ? "CNN" : window.Stage9Training.calibration.gyro_nn.choices[gyro] || gyro;
      pairs.push(["학습된 모델", window.Stage9Training.methodLabel(run)], ["학습 방식", trainingMode(run)], ["학습 프로파일", run.profile],
        ["학습 초기화", window.Stage9Training.startLabel(run.options?.start ?? "raw60")],
        ["평가 자이로 프로파일", s.config.gyro.profile], ["평가 자력계 프로파일", s.config.mag.profile],
        ["센서 보정", run.sensor_nn ? `자이로 ${correction} · 자력계 아핀 + MLP` : "원시 측정값"]);
      pairs.push(["학습 단위", starts.scaleLabel(run.options || {}, run.sensor_nn && gyro !== "affine", run.kind === "split")]);
      if (run.window_s != null) pairs.push(["학습 창 길이", number(run.window_s) + " s"]);
      if (run.pretrain_updates != null && run.sensor_nn) pairs.push(["센서 사전학습", number(run.pretrain_updates) + "회"]);
      if (run.selected_step != null) pairs.push(["사전학습 선택 step", number(run.selected_step)]);
      if (run.joint && run.warmup != null) pairs.push(["이득 전용 warmup", number(run.warmup) + "라운드"]);
      if (run.best_round != null) pairs.push(["선택 라운드", number(run.best_round)]);
      pairs.push(["체크포인트 SHA-256", run.checkpoint_sha256]);
    } else {
      for (const { key, label } of sensors) {
        const model = selectedText(key + "-model");
        const weights = el(key + "-model").value === "none" ? "" : " · " + selectedText(key + "-weights");
        pairs.push([label, selectedText(key + "-profile") + " · " + model + weights]);
      }
    }
    pairs.push(["기준 필터", s.config.baseline === "split_kalmannet" ? "Split-KalmanNet" : "MEKF"], ["초기화", modes[s.initial]]);
    const sources = { default: "기본값", user: "직접 입력", raw60: "처음 60초 관측", calibrated60: "처음 60초 보정 관측", trusted60: "믿을 초 60개 시작", ...starts.recordedLabels };
    if (starts.recordedStart(s.initial)) {
      pairs.push(["0초 초기 상태", starts.stateDescription(s.initial_state)]);
      if (s.config.baseline === "split_kalmannet") pairs.push(["초기 공분산·바이어스·랜덤워크", "이 모델에는 쓰이지 않음"]);
      if (s.initial === "reference_first") pairs.push(["참고 행", "기준 자세(SCA1B)의 첫 값 사용"]);
    }
    pairs.push(["자세 q [w, x, y, z]", s.initial_q_wxyz
      ? vector(s.initial_q_wxyz) + " · " + (sources[s.initial_source] || modes[s.initial])
      : sources[s.initial_source] || modes[s.initial]]);
    if (s.config.baseline === "split_kalmannet") {
      const transfer = (run?.options || run)?.injection === "gain_sigmoid"
        ? window.Stage9Training.featureSettings.injection.choices.gain_sigmoid[1] : "FiLM";
      pairs.push(["보정 특징 전달", s.film ? transfer : "꺼짐"], ["Split 이득망", run ? "학습된 가중치" : selectedText("gain-mode")]);
      if (s.split_checkpoint && !run) pairs.push(["이득망 체크포인트", s.split_checkpoint]);
      if (s.mag_scale_uT != null) pairs.push(["자기장 척도", number(s.mag_scale_uT) + " µT"]);
      if (s.initial_gain_scale != null) pairs.push(["초기 이득 계수 α", number(s.initial_gain_scale)]);
    }
    if (s.config.baseline === "mekf" || (run && s.initial !== "direct")) {
      for (const {label, sigma, unit} of sensors) pairs.push([label + " 가정 σ", String(s[sigma]) + " " + unit]);
    }
    return pairs;
  }

  function updateSummary() {
    const s = settings;
    const timing = [["자이로 / 자력계 주파수", number(s.gyro_rate_hz) + " / " + number(s.mag_rate_hz) + " Hz"],
      ["추적 시작 시각", s.initial === "trusted60" && s.trusted_count == null ? "창별 60~300초" : number(s.tracking_start_time_s ?? s.tracking_start_s) + " s"]];
    const mekfSettings = [
      ["자이로 잡음 Q", number(s.Q) + " rad²/s"],
      ["자기장 측정 분산 R", number(s.R) + " µT²"],
      ["바이어스 잡음 Qb", number(s.Qb) + " rad²/s³"],
    ];
    if (!isSplit()) {
      mekfSettings.push(["초기 바이어스 [x, y, z]", vector(s.initial_bias_rad_s) + " rad/s"],
        ["초기 자세 불확실성", s.initial_state ? "축별 σ = " + vector(s.initial_state.attitude_std_deg) + " °" : s.initial_attitude_sigma_rad === null
          ? "60초 관측으로 공분산 계산" : "축별 σ = " + number(s.initial_attitude_sigma_rad) + " rad"],
        ["초기 바이어스 표준편차", number(s.initial_bias_sigma_rad_s) + " rad/s"]);
    }
    el("settings").innerHTML = (s.available ? "" :
      `<p class="history-notice error" role="status">${esc(s.unavailable_reason)}</p>`) +
      `<dl class="fw-settings-list fw-selection-list">${rows(selectionRows())}</dl>
      <details class="run-settings"><summary>표본율과 추적 시작 시각</summary>
        <dl class="fw-settings-list">${rows(timing)}</dl></details>` +
      (isSplit() ? "" : `<details class="run-settings"><summary>MEKF 잡음과 초기 불확실성</summary>
        <dl class="fw-settings-list">${rows(mekfSettings)}</dl></details>`);
  }

  function checkNumbers() {
    let error = "";
    if (starts.recordedStart(el("initial").value)) {
      error = starts.missingStartReason(detail, el("initial").value) ||
        starts.updateInitialFields(el("recorded-state").firstElementChild, [el("initial").value], detail, isSplit());
    }
    function mark(input, message) {
      input.setAttribute("aria-invalid", String(Boolean(message)));
      input.setCustomValidity(message);
      if (!error) error = message;
    }
    if (el("initial").value === "direct") {
      const values = components.map((key) => el("q-" + key).valueAsNumber);
      const zero = values.every((v) => v === 0);
      components.forEach((key, i) => mark(el("q-" + key), !Number.isFinite(values[i]) || zero
        ? "초기 자세에 유한한 네 성분을 입력하세요. 적어도 한 성분이 0이 아니어야 합니다." : ""));
    }
    if (stage9Run()) return error;
    if (!isSplit()) {
      for (const {key} of sensors) {
        const input = el(key + "-sigma");
        mark(input, (detail?.gracefo && input.value === "") || Number.isFinite(input.valueAsNumber) && input.valueAsNumber > 0
          ? "" : "두 센서의 잡음 표준편차에 0보다 큰 수를 입력하세요.");
      }
    } else if (el("gain-mode").value === "initial") {
      const scale = el("mag-scale");
      mark(scale, Number.isFinite(scale.valueAsNumber) && scale.valueAsNumber > 0
        ? "" : "학습 데이터의 자기장 척도(µT)에 0보다 큰 수를 입력하세요.");
      const alpha = el("gain-scale");
      mark(alpha, Number.isFinite(alpha.valueAsNumber) ? "" : "초기 이득 계수 α에 유한한 수를 입력하세요.");
    }
    return error;
  }

  function editSettings() {
    clearTimeout(settingsTimer);
    ++request;
    clearResult();
    settings = null;
    el("settings").replaceChildren();
    const error = checkNumbers();
    if (error) { finish(error, true); return; }
    finish("필터 설정을 반영하고 있습니다.");
    settingsTimer = setTimeout(loadSettings, 350);
  }

  async function loadSettings() {
    clearResult();
    renderComparisons();
    settings = null;
    el("settings").replaceChildren();
    if (detail.mekf_input_reason) {
      finish(detail.mekf_input_reason);
      return;
    }
    const run = stage9Run();
    if (el("stage9-run").value && !run) {
      finish("선택한 학습 모델을 찾을 수 없습니다. 필터 구성을 다시 선택하세요.", true);
      return;
    }
    const raw60Option = el("initial").querySelector('[value="raw60"]');
    const calibratedOption = el("initial").querySelector('[value="calibrated60"]');
    raw60Option.disabled = detail.window_s < 60 && !run;
    calibratedOption.disabled = !hasCalibration(run) || detail.window_s < 60;
    const trustedOption = el("initial").querySelector('[value="trusted60"]');
    trustedOption.disabled = !run?.start_gate_sha256 || detail.window_s < 60;
    trustedOption.hidden = trustedOption.disabled;
    const requested = run ? stage9Initial : rawInitial;
    el("initial").value = !run && raw60Option.disabled && requested === "raw60" ? "direct" : requested;
    if (requested === "calibrated60" && calibratedOption.disabled) {
      finish(!hasCalibration(run) ? calibrationRequired : "보정값 60초 초기화에는 60초 이상의 시간창이 필요합니다.", true);
      return;
    }
    if (run) {
      const missing = sensors.filter(({ key }) => !(detail.sensor_profiles?.[key] || detail.profiles).includes(inputProfile(key)));
      if (missing.length) {
        finish("센서 입력·보정 탭에서 데이터셋에 저장된 " + missing.map((s) => s.label).join("·") +
          " 평가 입력을 선택하세요.", true);
        return;
      }
    }
    const error = checkNumbers();
    if (error) { finish(error, true); return; }
    const ticket = begin("필터 설정을 읽고 있습니다.", "settings");
    const selection = filterSelection();
    const key = selection.initial === "trusted60" ? JSON.stringify([selection.stage9_sha256, selection.gyro_profile, selection.mag_profile]) : "";
    for (const option of el("window").options) {
      if (option.dataset.startKey && option.dataset.startKey !== key) {
        option.text = option.dataset.baseLabel;
        delete option.dataset.startKey;
      }
    }
    const params = new URLSearchParams(selection);
    if (selection.initial_state) params.set("initial_state", JSON.stringify(selection.initial_state));
    try {
      const s = await api("/api/filter/settings?" + params);
      if (ticket !== request) return;
      settings = s;
      if (!run && !isSplit() && !detail.gracefo) for (const {sigma} of sensors) sessionStorage.setItem("fw." + sigma, String(s[sigma]));
      updateSummary();
      finish();
    } catch (error) {
      if (ticket === request) finish(error.message, true);
    }
  }

  async function runFilter() {
    if (el("run").disabled) return;
    clearResult();
    const payload = filterSelection();
    const ticket = begin(baselineText() + " 필터를 실행하고 있습니다.");
    try {
      const data = await api("/api/filter/run", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (ticket !== request) return;
      renderResults(data, payload);
      finish("필터 실행을 완료했습니다.");
      if (!get("filter-workbench").hidden) el("results").scrollIntoView({ block: "start" });
    } catch (error) {
      if (ticket === request) finish(error.message, true);
    }
  }

  function comparisonKey() {
    return JSON.stringify([collection.id, el("split").value, inputProfile("gyro"), inputProfile("mag")]);
  }

  function totals() {
    return { windows: 0, samples: 0, sumSquares: 0, max: null };
  }

  function addWindow(total, metrics) {
    total.windows++;
    if (!metrics.tracking_samples) return;
    total.samples += metrics.tracking_samples;
    total.sumSquares += metrics.tracking_samples * metrics.tracking_rmse_deg ** 2;
    total.max = Math.max(total.max ?? 0, metrics.tracking_max_deg);
  }

  function metricCells(total) {
    const rmse = total.samples ? Math.sqrt(total.sumSquares / total.samples) : null;
    return [total.windows, total.samples, rmse, total.max].map((v) => `<td>${number(v)}</td>`).join("");
  }

  function renderComparisons() {
    const entries = collection && comparisons.get(comparisonKey());
    el("comparisons").hidden = !entries?.size;
    if (!entries?.size) return;
    el("comparison-scope").textContent = collectionLabel(collection) + " · " + el("split").value +
      " · 자이로 " + inputProfile("gyro") + " · 자력계 " + inputProfile("mag") +
      " · 모든 창의 추적 표본을 합산했습니다. 초기화 방식에 따라 추적을 시작하는 시각이 다릅니다. 비교표는 이 페이지를 열어 둔 동안 유지됩니다.";
    el("comparison-rows").innerHTML = Array.from(entries.values(), (r) =>
      `<tr><td><details><summary>${esc(r.label)}</summary><dl class="fw-settings-list">${rows(r.settings)}</dl></details></td>
        ${metricCells(r.total)}</tr><tr><td colspan="5"><details><summary>시나리오별 결과 (${r.scenarios.size}개)</summary>
        <table aria-label="시나리오별 결과"><thead><tr><th scope="col">시나리오 · 데이터셋</th><th scope="col">시간창</th>
        <th scope="col">추적 표본</th><th scope="col">자세 오차 RMS (°)</th><th scope="col">최대 오차 (°)</th></tr></thead>
        <tbody>${Array.from(r.scenarios, ([id, s]) => `<tr><th scope="row" title="${esc(id)}">${esc(s.labels.join(" · "))}</th>
          ${metricCells(s.total)}</tr>`).join("")}</tbody></table></details></td></tr>`
    ).join("");
  }

  async function runBatch() {
    if (el("batch").disabled || !collection) return;
    const payload = filterSelection();
    const members = splitMembers();
    const total = members.reduce((count, member) => count + member.windows.length, 0);
    const key = comparisonKey();
    const configRows = modelRows();
    for (const member of members) {
      for (const { key: sensor, label } of sensors) {
        if (!member.sensor_profiles[sensor]?.includes(payload[sensor + "_profile"])) {
          finish(`${member.label}에 선택한 ${label} 프로파일이 없습니다. 분할 전체에 있는 프로파일을 선택하세요.`, true);
          return;
        }
      }
    }
    stopBatch = false;
    el("stop").disabled = false;
    const ticket = begin("분할 전체 평가를 시작합니다.", "batch");
    const combined = totals();
    const scenarios = new Map();
    let current = "";
    try {
      for (const member of members) {
        const scenario = scenarios.get(member.scenario_id) || { total: totals(), labels: [] };
        scenarios.set(member.scenario_id, scenario);
        scenario.labels.push(member.label);
        for (const w of member.windows) {
          current = `${member.label} · 창 ${w.id}`;
          status(`${combined.windows} / ${total}개 창 완료 · ${current} 평가 중`);
          const { metrics: m } = await api("/api/filter/run", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ ...payload, dataset: member.id, window: w.id, metrics_only: true }),
          });
          if (ticket !== request) return;
          if (!Number.isInteger(m.tracking_samples) || m.tracking_samples < 0 ||
              (m.tracking_samples && (!Number.isFinite(m.tracking_rmse_deg) || !Number.isFinite(m.tracking_max_deg)))) {
            throw new Error("추적 자세 오차 통계를 계산할 수 없습니다.");
          }
          addWindow(combined, m);
          addWindow(scenario.total, m);
          if (stopBatch && combined.windows < total) {
            finish(`${combined.windows} / ${total}개 창에서 평가를 중단했습니다.`);
            return;
          }
        }
      }
      const entries = comparisons.get(key) || new Map();
      // 화면 표시는 반올림하지만 비교 결과는 실제 요청값으로 구분한다.
      const { dataset, window: windowId, ...batchConfig } = payload;
      const signature = JSON.stringify(batchConfig);
      const index = entries.get(signature)?.index ?? entries.size + 1;
      const run = stage9Run();
      const gainLabel = !run && isSplit() ? ` · ${selectedText("film")} · ${payload.split_model || selectedText("gain-mode")}` : "";
      const model = run ? window.Stage9Training.methodLabel(run) : baselineText() + gainLabel;
      entries.set(signature, { index, label: `${index}. ${model} · ${selectedText("initial")}`,
        settings: configRows, total: combined, scenarios });
      comparisons.set(key, entries);
      renderComparisons();
      finish(`${combined.windows}개 창 평가를 완료했습니다.` +
        (combined.samples ? "" : " 초기화 이후 추적 표본이 없어 자세 오차를 계산할 수 없습니다."));
    } catch (error) {
      if (ticket === request) finish(`${current}에서 평가를 중단했습니다 (${combined.windows}/${total}개 완료). ${error.message}`, true);
    }
  }

  function renderResults({ settings: s, metrics: m, series: v, calibration, overlays }, payload) {
    windowOverlays = overlays;
    const trusted = s.initial === "trusted60";
    if (trusted) {
      settings = s;
      updateSummary();
    }
    const windowOption = el("window").selectedOptions[0];
    if (windowOption) {
      windowOption.dataset.baseLabel ??= windowOption.text;
      if (trusted) windowOption.dataset.startKey = JSON.stringify([payload.stage9_sha256, payload.gyro_profile, payload.mag_profile]);
      windowOption.text = windowOption.dataset.baseLabel + (trusted ? ` · 시작 ${s.tracking_start_time_s ?? s.tracking_start_s}초${s.fallback_all ? " · 모든 초로 시작한 창" : ""}` : "");
    }
    const model = s.stage9_run ? window.Stage9Training.methodLabel(s.stage9_run) : baselineText();
    el("selection").textContent = [selectedText("dataset"), selectedText("window"), model].join(" · ");
    const signature = JSON.stringify(payload);
    const windowKey = JSON.stringify([payload.dataset,payload.window]);
    const current = {signature,windowKey, label:model + " · " + selectedText("initial"),
      load:hidden => api("/api/filter/internals",{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({...payload,hidden})})};
    const choices = [current];
    if (lastWindowRun?.windowKey === windowKey && lastWindowRun.signature !== signature) {
      choices.push({...lastWindowRun,label:"직전 실행 · " + lastWindowRun.label});
    }
    lastWindowRun = current;
    internals = FilterInternals.mount(el("internals"), choices, selectSample, drawChart);
    el("applied-settings").innerHTML = rows(selectionRows(s));
    el("metrics").innerHTML = rows([
      ["추적 자세 오차 RMS", number(m.tracking_rmse_deg) + " °"],
      ["추적 최대 자세 오차", number(m.tracking_max_deg) + " °"],
      ["최종 자세 오차", number(m.final_error_deg) + " °"],
      ["추적 자기장 잔차 RMS", number(m.tracking_innovation_rms_uT) + " µT"],
    ]);
    el("stat-period").textContent = m.tracking_samples
      ? `추적 통계는 창 시작 후 ${number(v.tracking_time_s[0])}~${number(v.tracking_time_s.at(-1))}초 사이의 측정 갱신 ${number(m.tracking_samples)}회로 계산했습니다.`
      : "시간창이 초기화 시점에 끝나 추적 통계에 사용할 측정 갱신이 없습니다.";
    const finalState = [["자세 q [w, x, y, z]", vector(m.final_q_wxyz)]];
    if (m.final_bias_rad_s) finalState.push(["바이어스 b [x, y, z]", vector(m.final_bias_rad_s) + " rad/s"]);
    el("final").innerHTML = rows(finalState);

    const attitude = { key: "angle", label: "자세 오차", color: "--plot-green" };
    const split = s.tracking_start_time_s ?? s.tracking_start_s;
    const trackCount = v.tracking_time_s.length;
    const raw = s.initial === "raw60";
    const acquisition = !starts.startsAtZero(s.initial);
    charts = {
      error: { title: "자세 오차 (°)", unit: "°",
        note: "추정 자세와 참값 사이의 최소 회전각입니다." + (acquisition ? ` ${split}초까지는 시작 전 구간입니다.` : ""),
        data: { t_s: v.time_s, angle: v.attitude_error_deg }, lines: [attitude] },
    };
    if (acquisition) {
      const error = charts.error;
      error.lines = [{ key: "initial", label: "초기화", color: "--plot-orange" }];
      error.data.initial = v.attitude_error_deg.map((a, i) => v.time_s[i] <= split ? a : null);
      if (trackCount) {
        error.lines.push({ ...attitude, label: "추적" });
        error.data.angle = v.attitude_error_deg.map((a, i) => v.time_s[i] > split ? a : null);
        charts.tracking = { title: "추적 구간 자세 오차 (°)", unit: "°",
          note: `${split}초 이후의 측정 갱신 시각에 계산한 자세 오차입니다.`, lines: [attitude],
          data: { t_s: v.tracking_time_s, angle: v.attitude_error_deg.slice(-trackCount) } };
      }
    }
    const estimateLine = { key: "estimate", label: "추정 자세", color: "--plot-green" };
    const truthLine = { key: "truth", label: "참값 (Truth)", color: "--plot-orange", truth: true, dashed: true };
    const truthPoseLine = { ...truthLine, key: "reference", label: "참자세 (Truth)" };
    charts.rpy = { title: "자세 Roll·Pitch·Yaw (추정·참값, °)", unit: "°",
      note: "매초 같은 시각에 기록한 추정 자세와 참자세를 ZYX 오일러각으로 환산합니다.",
      data: { t_s: v.time_s }, truth: v.q_true_wxyz.map(attitudeAngles), estimate: v.q_est_wxyz.map(attitudeAngles),
      lines: [estimateLine, truthPoseLine] };
    charts.quaternion = { title: "자세 쿼터니언 (추정·참값)", unit: "",
      note: "무차원 성분입니다. 같은 자세를 나타내는 두 부호 중 참값은 직전 표본에, 추정값은 같은 시각의 참값에 가까운 부호로 표시합니다.",
      data: { t_s: v.time_s }, truth: v.q_true_wxyz, estimate: v.q_est_wxyz,
      lines: [estimateLine, truthPoseLine] };
    if (trusted) {
      for (const chart of [charts.rpy, charts.quaternion, charts.error]) chart.shadeUntil = split;
    }
    if (trackCount) {
      charts.innovation = { title: "자기장 잔차 (µT)", unit: "µT",
        note: "필터에 입력된 자력계 측정값과 갱신 직전 예측 자기장의 차이를 벡터 크기로 표시합니다.",
        data: { t_s: v.tracking_time_s, norm: v.innovation_norm_uT },
        lines: [{ key: "norm", label: "잔차 크기", color: "--plot-green" }] };
    }
    if (v.bias_rad_s?.length) {
      const axes = ["X", "Y", "Z"];
      const colors = ["--plot-green", "--plot-orange", "--plot-blue"];
      const bias = { t_s: v.tracking_time_s };
      axes.forEach((key, i) => { bias[key] = v.bias_rad_s.map((b) => b[i]); });
      charts.bias = { title: "자이로 바이어스 (rad/s)", unit: "rad/s",
        note: "자력계 측정 갱신 직후의 축별 바이어스 추정값입니다.", data: bias,
        lines: axes.map((key, i) => ({ key, label: key, color: colors[i] })) };
    }
    el("calibration").hidden = !calibration;
    if (calibration) {
      el("rms-period").textContent = trackCount
        ? `${number(split)}초 이후의 모든 표본과 세 축에서 참값 대비 RMS 오차를 계산했습니다.`
        : "초기화 이후 센서 보정 오차를 계산할 표본이 없습니다.";
      const rmsRows = [];
      for (const { key, label, unit } of sensors) {
        const samples = calibration[key];
        if (!samples) continue;
        if (s.config[key].model === "none") {
          charts[key] = { title: `${label} 원시 입력 (${unit})`, unit, sensor: samples, data: { t_s: samples.time_s },
            note: "선택한 축의 원시 측정값과 시뮬레이션 참값입니다.",
            lines: [{ key: "raw", label: "원시", color: "--plot-blue" }, truthLine] };
          continue;
        }
        charts[key] = {
          title: `${label} 보정 전후 (${unit})`, unit, sensor: samples, data: { t_s: samples.time_s },
          note: "선택한 축의 원시 측정값, 필터에 입력한 보정값, 시뮬레이션 참값입니다." + (raw ? " 처음 60초는 원시값을 사용합니다." : ""),
          lines: [{ key: "raw", label: "원시", color: "--plot-blue" }, { key: "corrected", label: "보정", color: "--plot-green" },
            truthLine],
        };
        charts[key + "Delta"] = {
          title: `${label} 보정량 (${unit})`, unit, sensor: samples, data: { t_s: samples.time_s }, delta: true,
          note: "적용한 보정량은 보정값 − 원시값이고, 같은 시각에 참값에 도달하는 데 필요한 보정량은 참값 − 원시값입니다." + (raw ? " 처음 60초의 적용 보정량은 0입니다." : ""),
          lines: [{ key: "delta", label: "적용한 보정량", color: "--plot-green" },
            { ...truthLine, key: "ideal", label: "이상적 보정량 (참값 − 원시값)" }],
        };
        rmsRows.push(`<tr><th scope="row">${label} (${unit})</th><td>${number(samples.raw_rmse)}</td><td>${number(samples.corrected_rmse)}</td></tr>`);
      }
      el("sensor-errors").innerHTML = rmsRows.join("");
    }
    el("chart").replaceChildren(...Object.entries(charts).map(([key, c]) => new Option(c.title, key)));
    if (calibration) {
      const first = sensors.find(({ key }) => charts[key] && s.config[key].model !== "none");
      if (first) el("chart").value = first.key;
    }
    el("results").hidden = false;
    selectChart();
  }

  function attitudeAngles([w, x, y, z]) {
    if (w === null) return [null, null, null];
    // Body-to-J2000, intrinsic ZYX. Match attitude_rpy_deg's zero roll at gimbal lock.
    const r11 = w * w + x * x - y * y - z * z;
    const r21 = 2 * (x * y + w * z);
    const cosPitch = Math.hypot(r11, r21);
    const pitch = Math.atan2(2 * (w * y - x * z), cosPitch);
    const singular = cosPitch <= 1e-7 * (w * w + x * x + y * y + z * z);
    const roll = singular ? 0 : Math.atan2(2 * (w * x + y * z), w * w - x * x - y * y + z * z);
    const yaw = singular ? Math.atan2(2 * (w * z - x * y), w * w - x * x + y * y - z * z) : Math.atan2(r21, r11);
    return [roll, pitch, yaw].map(rad => rad * 180 / Math.PI);
  }

  function setQuaternionComponent() {
    const c = charts.quaternion;
    const component = Number(el("component").value);
    const reference = [], estimate = [];
    let sign = 1;
    c.truth.forEach((q, i) => {
      const dot = (other) => q.reduce((total, value, j) => total + value * other[j], 0);
      if (i && dot(c.truth[i - 1]) < 0) sign *= -1;
      reference.push(q[component] * sign);
      estimate.push(c.estimate[i][component] === null ? null : c.estimate[i][component] * sign * (dot(c.estimate[i]) < 0 ? -1 : 1));
    });
    c.data.reference = reference;
    c.data.estimate = estimate;
    el("canvas").setAttribute("aria-label", "자세 쿼터니언 " + el("component").selectedOptions[0].text + " 성분 추정값과 참값");
  }

  function setSensorAxis() {
    const c = charts[el("chart").value];
    const axis = Number(el("axis").value);
    if (c.delta) {
      c.data.delta = c.sensor.corrected.map((row, i) => row[axis] - c.sensor.raw[i][axis]);
      c.data.ideal = c.sensor.truth.map((row, i) => row[axis] - c.sensor.raw[i][axis]);
    } else {
      for (const { key } of c.lines) c.data[key] = c.sensor[key].map((row) => row[axis]);
    }
    el("canvas").setAttribute("aria-label", c.title + " " + el("axis").selectedOptions[0].text + "축 시계열");
  }

  function selectChart() {
    const c = charts[el("chart").value];
    el("sample").max = c.data.t_s.length - 1;
    if (chartTimes !== c.data.t_s) el("sample").value = el("sample").max;
    chartTimes = c.data.t_s;
    el("canvas").setAttribute("aria-label", c.title + " 시계열 그래프");
    el("component-field").hidden = c !== charts.quaternion;
    el("angle-field").hidden = c !== charts.rpy;
    el("axis-field").hidden = !c.sensor;
    el("truth-field").hidden = !c.lines.some(l => l.truth);
    if (c === charts.rpy) {
      const axis = Number(el("angle").value);
      c.data.reference = c.truth.map(row => row[axis]);
      c.data.estimate = c.estimate.map(row => row[axis]);
      c.lines = c.lines.map(l => ({ ...l, wrap: axis !== 1 }));
      el("canvas").setAttribute("aria-label", selectedText("angle") + " 자세 (°)");
    }
    if (c === charts.quaternion) setQuaternionComponent();
    if (c.sensor) setSensorAxis();
    const passes = windowOverlays?.passes_known === false ? "지상국 통과 기록 없음" :
      windowOverlays?.passes_known ? `지상국 통과 ${windowOverlays.passes.length}개` : "";
    el("chart-note").textContent = [c.note, passes].filter(Boolean).join(" · ");
    drawChart();
  }

  function selectSample(seconds) {
    if (!chartTimes?.length) return;
    let low = 0, high = chartTimes.length - 1;
    while (low < high) {
      const mid = Math.floor((low + high) / 2);
      if (chartTimes[mid] < seconds) low = mid + 1;
      else high = mid;
    }
    const nearest = low && seconds-chartTimes[low-1] < chartTimes[low]-seconds ? low-1 : low;
    el("sample").value = nearest;
    drawChart();
  }

  function drawChart() {
    const c = charts[el("chart").value];
    if (!c || get("filter-workbench").hidden) return;
    const i = el("sample").valueAsNumber;
    const lines = el("truth").checked ? c.lines : c.lines.filter(l => !l.truth);
    chartLayout = drawTrace(el("canvas"), c.data, lines, { sampleIndex:i, reserveRightAxis:internals?.open,
      overlays:windowOverlays, shadeUntil:c.shadeUntil, shadeLabel:"시작 전" });
    internals?.sync([c.data.t_s[0],c.data.t_s.at(-1)],c.data.t_s[i]);
    const time = "창 시작 후 " + number(c.data.t_s[i]) + " s";
    el("time").value = time;
    const values = lines.filter(({ key }) => Number.isFinite(c.data[key][i]));
    const reading = (key) => number(c.data[key][i]) + (c.unit ? " " + c.unit : "");
    el("values").innerHTML = lines.map(({ key, label, color, dashed }) =>
      `<div style="--series-color:var(${color})"><dt${dashed ? ' class="fw-truth-line"' : ""}>${esc(label)}</dt><dd>${Number.isFinite(c.data[key][i]) ? esc(reading(key)) : "—"}</dd></div>`).join("");
    el("sample").setAttribute("aria-valuetext", [time, ...values.map((l) => l.label + " " + reading(l.key))].join(" · "));
  }

  return { open };
})();
