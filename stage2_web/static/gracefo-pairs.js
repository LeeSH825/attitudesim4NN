"use strict";

window.GracefoPairs = (() => {
  const endpoint = "/api/experiments/gracefo-pairs";
  const number = new Intl.NumberFormat("ko-KR", {maximumSignificantDigits: 9});
  function mount(host) {
    host.innerHTML = '<h2>실측·합성 짝 비교</h2><button class="button secondary" type="button" data-open>VALID 결과 선택</button><div data-body></div>';
    const open = host.querySelector("[data-open]"), body = host.querySelector("[data-body]");
    open.onclick = async () => {
      open.disabled = true;
      body.textContent = "저장된 VALID 결과를 읽는 중…";
      try {
        const data = await api(endpoint);
        if (!host.isConnected) return;
        body.replaceChildren();
        const form = document.createElement("form");
        form.className = "exp-fields";
        function choice(name, label, items) {
          const field = document.createElement("label"), title = document.createElement("span");
          field.className = "field"; title.textContent = label; title.id = "gracefo-pair-" + name;
          const select = document.createElement("select");
          select.setAttribute("aria-labelledby", title.id);
          select.name = name; select.required = true;
          select.add(new Option(label + " 선택", ""));
          for (const [key, text] of items) select.add(new Option(text, key));
          field.append(title, select); form.append(field);
        }
        for (const [key, kind] of [["measured","실측"], ["synthetic","합성"]]) {
          choice(key, kind + (key === "synthetic" ? " 실현과 실행 조건" : " 실행 조건"),
            data.choices.filter(c => c.kind === kind).map(c => [c.id, c.label]));
        }
        choice("metric", "창별 지표 (°)", Object.entries(data.metrics));
        form.elements.metric.value = "window_rmse_deg";
        const submit = document.createElement("button");
        submit.textContent = "짝 비교"; submit.className = "button"; submit.type = "submit";
        const result = document.createElement("div");
        result.setAttribute("aria-live", "polite");
        form.append(submit); body.append(form, result);
        if (!data.choices.some(c => c.kind === "실측") || !data.choices.some(c => c.kind === "합성")) {
          result.textContent = "실측과 같은 구간 합성의 저장된 VALID 결과가 각각 필요합니다.";
        }
        open.hidden = true;
        let revision = 0;
        form.onchange = () => { revision++; result.replaceChildren(); };
        form.onsubmit = async event => {
          event.preventDefault();
          const ticket = ++revision;
          const query = new URLSearchParams(new FormData(form));
          result.textContent = "같은 창 번호의 결과를 확인하는 중…";
          try {
            const comparison = await api(endpoint + "?" + query);
            if (revision === ticket) render(result, comparison, query);
          } catch (error) { if (revision === ticket) result.textContent = error.message; }
        };
      } catch (error) { body.textContent = error.message; open.disabled = false; }
    };
  }
  function render(host, result, query) {
    const table = document.createElement("table");
    table.className = "dc-counts exp-table";
    table.createCaption().textContent = result.metric_label + " (°) · VALID " + result.rows.length + "창";
    const header = table.createTHead().insertRow();
    for (const name of ["창 번호", "이름", "실측 (°)", "합성 (°)", "실측 − 합성 (°)", "짝 차이 평균의 95 % 구간 (°)"]) {
      const cell = document.createElement("th"); cell.scope = "col"; cell.textContent = name; header.append(cell);
    }
    const body = table.createTBody(), foot = table.createTFoot();
    function addRow(section, id, name, values, ci) {
      const row = section.insertRow();
      const entries = [id, name, ...["measured", "synthetic", "difference"].map(k => number.format(values[k])), ci];
      for (const value of entries) row.insertCell().textContent = value;
    }
    for (const item of result.rows) addRow(body, item.window_id, item.name, item, "");
    addRow(foot, "", "평균", result.mean, result.ci95.map(v => number.format(v)).join(" ~ "));
    addRow(foot, "", "중앙값", result.median, "");
    const scroll = document.createElement("div"); scroll.className = "exp-table-scroll"; scroll.append(table);
    const link = document.createElement("a");
    link.textContent = "CSV 내려받기"; link.href = endpoint + ".csv?" + query; link.download = "gracefo-valid-pairs.csv";
    host.replaceChildren(link, scroll);
  }
  return {mount};
})();
