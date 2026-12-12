"use strict";

window.GracefoTestEvaluation = (() => {
  const endpoint = "/api/stage9/test-evaluations";
  function mount(host, sources, refreshInfo) {
    host.hidden = !sources.length;
    host.replaceChildren();
    if (!sources.length) return;
    host.innerHTML = `<h2>TEST 평가</h2><form>
      <label class="field"><span>TEST 자료</span><select name="dataset" required></select></label>
      <label class="field"><span>필터</span><select name="model" aria-label="필터" required disabled></select></label>
      <fieldset data-raw hidden disabled><legend>원시 입력 MEKF</legend>
        <label class="field"><span>프로파일</span><select name="profile"></select></label>
        <label class="field"><span>초기화 방식</span><select name="start" required></select></label>
        ${window.Stage9Training.initialStateFields()}<div data-noise></div>
      </fieldset><div data-openings></div>
      <button type="submit" class="button" disabled>TEST 평가 실행</button>
      <p data-result-status role="status"></p></form>`;
    const form = host.querySelector("form");
    const {dataset, model, profile, start} = form.elements;
    const raw = form.querySelector("[data-raw]"), initial = form.querySelector("[data-initial-fields]");
    const submit = form.querySelector("button[type=submit]"), status = form.querySelector('[data-result-status]');
    const noise = window.EvaluationNoise.mount(form.querySelector("[data-noise]"), {onChange:sync});
    dataset.add(new Option("자료 선택", ""));
    for (const source of sources) dataset.add(new Option(source.gracefo?.name || source.label || source.id,
      JSON.stringify([source.kind === "collection" ? "collection" : "dataset", source.id])));
    let revision = 0, ready, source, kind, busy = false, hintKey = "";
    function history(records) {
      form.querySelector("[data-openings]").replaceChildren(...records.map(record => {
        const item = document.createElement("p"), link = document.createElement("a");
        item.textContent = `이 묶음의 TEST는 이미 열렸습니다 (${record.opened_at}, ${record.run_id}). `;
        link.href = record.collection_id && record.window_id != null
          ? "#experiments/run/" + encodeURIComponent(record.run_id) : endpoint + "/" + encodeURIComponent(record.id);
        link.textContent = "TEST 결과 열기"; link.target = "_blank"; link.rel = "noopener";
        item.append(window.ModelEvaluation.evaluator(record), " · ", link);
        if (record.arrays) item.append(" · ", window.ModelEvaluation.arraysControl(record));
        return item;
      }));
    }
    async function sync() {
      const baseline = model.value === "raw_mekf";
      raw.hidden = !baseline; raw.disabled = !baseline || busy;
      const startError = window.Stage9Training.updateInitialFields(initial, baseline ? [start.value] : [], ready, false);
      submit.disabled = busy || !ready || !model.value || (baseline && (!profile.value || !start.value || startError || !noise.valid()));
      const manual = raw.querySelector('option[value="manual"]:checked');
      if (!baseline || !manual || !source || !profile.value) return;
      const key = JSON.stringify([kind,source.id,profile.value]);
      if (hintKey === key) return;
      hintKey = key;
      try {
        const params = new URLSearchParams({source_kind:kind, source_id:source.id,
          gyro_profile:profile.value, mag_profile:profile.value});
        const info = await api("/api/experiments/train-noise-reference?" + params);
        if (hintKey === key) noise.hints(info);
      } catch (error) { if (hintKey === key) { hintKey = ""; status.textContent = error.message; } }
    }
    dataset.onchange = async () => {
      const change = ++revision;
      ready = source = null; hintKey = ""; noise.reset();
      model.replaceChildren(new Option("필터 선택", "")); model.disabled = true;
      history([]); status.textContent = ""; sync();
      if (!dataset.value) return;
      const [sourceKind, key] = JSON.parse(dataset.value);
      kind = sourceKind; source = sources.find(row => row.id === key && (row.kind === "collection") === (kind === "collection"));
      try {
        const data = await api(endpoint + "?" + new URLSearchParams({source_kind:kind, source_id:key}));
        if (change !== revision) return;
        ready = {...data, gracefo:source.gracefo}; history(data.openings);
        model.add(new Option("원시 입력 MEKF", "raw_mekf"));
        for (const item of data.models) model.add(new Option(item.label, item.run_id));
        profile.replaceChildren(...data.profiles.map(p => new Option(p,p)));
        start.replaceChildren(new Option("초기화 방식 선택", ""), ...["raw60","direct", ...(data.recorded_starts || [])]
          .map(key => new Option(window.Stage9Training.startChoices[key], key)));
        model.disabled = false; sync();
      } catch (error) { if (change === revision) status.textContent = error.message; }
    };
    form.oninput = sync;
    form.onsubmit = async event => {
      event.preventDefault();
      if (submit.disabled) return;
      const body = {source_kind:kind, source_id:source.id, manifest_sha256:ready.manifest_sha256};
      if (model.value === "raw_mekf") {
        Object.assign(body,{method:model.value, profile:profile.value, start:start.value, raw_noise:noise.read()});
        if (window.Stage9Training.recordedStart(start.value)) body.initial_state = window.Stage9Training.initialStateValues(initial);
      } else {
        const run = ready.models.find(m => m.run_id === model.value);
        Object.assign(body,{run_id:run.run_id, checkpoint_sha256:run.checkpoint_sha256});
      }
      const key = source.id;
      busy = true; dataset.disabled = model.disabled = true; sync();
      status.textContent = "TEST 전체를 평가하고 있습니다.";
      try {
        const result = await api(endpoint, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
        status.textContent = `TEST 평가 완료 · ${result.windows}창 · 자세 오차 RMS ${result.rms_deg.toFixed(4)}°`;
        status.append(" · ", window.ModelEvaluation.evaluator(result), " · ", window.ModelEvaluation.arraysControl(result));
      } catch (error) { status.textContent = error.message; }
      try {
        const data = await api(endpoint + "?" + new URLSearchParams({source_kind:kind, source_id:key}));
        history(data.openings);
        if (source.gracefo) source.gracefo.test_openings = data.openings;
        refreshInfo();
      } catch (error) { status.append(" · " + error.message); }
      finally { busy = false; dataset.disabled = model.disabled = false; sync(); }
    };
  }
  return {mount};
})();
