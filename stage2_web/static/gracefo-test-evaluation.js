"use strict";

window.GracefoTestEvaluation = (() => {
  const endpoint = "/api/stage9/test-evaluations";
  function mount(host, sources, refreshInfo) {
    host.hidden = !sources.length;
    host.replaceChildren();
    if (!sources.length) return;
    host.innerHTML = `<h2>TEST 평가</h2><form>
      <label class="field"><span>TEST 묶음</span><select name="dataset" required></select></label>
      <label class="field"><span>학습한 모델</span><select name="model" required disabled></select></label>
      <div data-openings></div>
      <label><input type="checkbox" name="confirm" disabled> TEST 창을 엽니다</label>
      <button type="submit" class="button" disabled>TEST 평가 실행</button>
      <p role="status"></p></form>`;
    const form = host.querySelector("form");
    const dataset = form.elements.dataset, model = form.elements.model, confirm = form.elements.confirm;
    const submit = form.querySelector("button"), status = form.querySelector('[role="status"]');
    dataset.add(new Option("묶음 선택", ""));
    for (const source of sources) dataset.add(new Option(source.gracefo.name || source.label, source.id));
    let revision = 0, ready, busy = false;
    function history(records) {
      const items = records.map(record => {
        const item = document.createElement("p");
        item.textContent = `이 묶음의 TEST는 이미 열렸습니다 (${record.opened_at}, ${record.run_id}). 결과 파일: ${record.result_path}`;
        const link = document.createElement("a");
        link.href = endpoint + "/" + encodeURIComponent(record.id);
        link.textContent = "TEST 결과 열기";
        link.target = "_blank"; link.rel = "noopener";
        item.append(" ", link);
        return item;
      });
      form.querySelector("[data-openings]").replaceChildren(...items);
    }
    function sync() {
      confirm.disabled = busy || !ready || !model.value;
      submit.disabled = confirm.disabled || !confirm.checked;
    }
    dataset.onchange = async () => {
      const change = ++revision;
      ready = null; confirm.checked = false;
      model.replaceChildren(new Option("모델 선택", "")); model.disabled = true;
      history([]); status.textContent = ""; sync();
      if (!dataset.value) return;
      try {
        const data = await api(endpoint + "?" + new URLSearchParams({dataset_id:dataset.value}));
        if (change !== revision) return;
        ready = data;
        history(data.openings);
        for (const item of data.models) model.add(new Option(item.label, item.run_id));
        model.disabled = !data.models.length;
        if (model.disabled) status.textContent = "이 묶음의 자이로 주기에 맞는 학습을 마친 모델이 없습니다.";
        sync();
      } catch (error) { if (change === revision) status.textContent = error.message; }
    };
    model.onchange = () => { confirm.checked = false; sync(); };
    confirm.onchange = sync;
    form.onsubmit = async event => {
      event.preventDefault();
      if (submit.disabled) return;
      const source = sources.find(s => s.id === dataset.value);
      const run = ready.models.find(m => m.run_id === model.value);
      busy = true; dataset.disabled = model.disabled = true; sync();
      status.textContent = "확인한 모델로 TEST 창을 평가하고 있습니다.";
      try {
        const result = await api(endpoint, {method:"POST", headers:{"Content-Type":"application/json"},
          body:JSON.stringify({confirm_test:true, dataset_id:dataset.value, manifest_sha256:ready.manifest_sha256,
            run_id:run.run_id, checkpoint_sha256:run.checkpoint_sha256})});
        status.textContent = `TEST 평가 완료 · ${result.windows}창 · 결과 파일: ${result.result_path}`;
      } catch (error) { status.textContent = error.message; }
      try {
        const data = await api(endpoint + "?" + new URLSearchParams({dataset_id:dataset.value}));
        history(data.openings);
        source.gracefo.test_openings = data.openings;
        refreshInfo();
      } catch (error) { status.append(" · " + error.message); }
      finally { busy = false; dataset.disabled = model.disabled = false; confirm.checked = false; sync(); }
    };
  }
  return {mount};
})();
